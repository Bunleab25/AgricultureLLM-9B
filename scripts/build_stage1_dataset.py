#!/usr/bin/env python3
"""Build Stage 1 (AgriLLM-Stage1-EN) balanced ChatML JSONL dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from stage1.dedup_and_balance import (
    deduplicate_records,
    sample_dataset_records,
    split_train_val_eval,
    summarize_splits,
)
from stage1.normalizers import POSITIVE_DATASETS, normalize_dataset_rows
from stage1.refusals import (
    generate_dolly_refusals,
    generate_recipe_refusals,
    generate_safety_boundary_records,
)
from stage1.schema import ChatMLRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_preview_rows(dataset_id: str, previews_dir: Path) -> list[dict[str, Any]]:
    fname = dataset_id.replace("/", "__") + ".json"
    path = previews_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Preview file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("sample_rows", []))


def _load_hf_rows(dataset_id: str) -> list[dict[str, Any]]:
    from datasets import DatasetDict, load_dataset

    loaded = load_dataset(dataset_id)
    if isinstance(loaded, DatasetDict):
        split_name = "train" if "train" in loaded else next(iter(loaded.keys()))
        ds = loaded[split_name]
    else:
        ds = loaded
    return [dict(row) for row in ds]


def _write_jsonl(path: Path, records: list[ChatMLRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def build_stage1(
    *,
    config_path: Path,
    profile: str,
    output_dir: Path,
    dry_run_previews: bool = False,
    previews_dir: Path | None = None,
    push_to_hub: str | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if profile not in cfg["profiles"]:
        raise ValueError(f"Unknown profile {profile!r}; choose from {list(cfg['profiles'].keys())}")

    seed = int(cfg.get("seed", 42))
    val_ratio = float(cfg.get("val_ratio", 0.05))
    eval_gate_size = int(cfg.get("eval_gate_size", 400))
    dedup_cfg = cfg.get("dedup", {})
    caps: dict[str, dict[str, Any]] = cfg["profiles"][profile]["caps"]

    p_dir = previews_dir or (REPO_ROOT / "data" / "previews" / "stage1")
    all_sampled: list[ChatMLRecord] = []
    per_source_cleaned: dict[str, int] = {}

    # 1. Load, clean, and sample all 21 positive agriculture datasets
    for ds_id in tqdm(POSITIVE_DATASETS, desc="Positive datasets", unit="ds"):
        ds_cap = caps.get(ds_id)
        if not ds_cap:
            continue
        raw_rows = _load_preview_rows(ds_id, p_dir) if dry_run_previews else _load_hf_rows(ds_id)
        cleaned = normalize_dataset_rows(ds_id, raw_rows)
        per_source_cleaned[ds_id] = len(cleaned)
        sampled = sample_dataset_records(
            cleaned,
            max_rows=int(ds_cap["max_rows"]),
            seed=seed,
            stratify_by=ds_cap.get("stratify_by"),
            prioritize_livestock=bool(ds_cap.get("prioritize_livestock", False)),
        )
        all_sampled.extend(sampled)

    # 2. Build offline refusal records (dolly-15k + cooking recipes + safety boundaries)
    dolly_id = "databricks/databricks-dolly-15k"
    if dolly_id in caps:
        dolly_raw = _load_preview_rows(dolly_id, p_dir) if dry_run_previews else _load_hf_rows(dolly_id)
        dolly_clean = generate_dolly_refusals(dolly_raw)
        per_source_cleaned[dolly_id] = len(dolly_clean)
        all_sampled.extend(
            sample_dataset_records(dolly_clean, max_rows=int(caps[dolly_id]["max_rows"]), seed=seed)
        )

    recipe_id = "rodriguescarson/adaption-cooking-free-seed"
    if recipe_id in caps:
        recipe_raw = _load_preview_rows(recipe_id, p_dir) if dry_run_previews else _load_hf_rows(recipe_id)
        recipe_clean = generate_recipe_refusals(recipe_raw)
        per_source_cleaned[recipe_id] = len(recipe_clean)
        all_sampled.extend(
            sample_dataset_records(recipe_clean, max_rows=int(caps[recipe_id]["max_rows"]), seed=seed)
        )

    safety_id = "stage1/safety_boundary_templates"
    if safety_id in caps:
        safety_recs = generate_safety_boundary_records()
        per_source_cleaned[safety_id] = len(safety_recs)
        all_sampled.extend(safety_recs[: int(caps[safety_id]["max_rows"])])

    # 3. Cross-dataset exact + MinHash LSH deduplication
    deduped, dedup_stats = deduplicate_records(
        all_sampled,
        minhash_threshold=float(dedup_cfg.get("minhash_threshold", 0.85)),
        num_perm=int(dedup_cfg.get("num_perm", 128)),
        shingle_k=int(dedup_cfg.get("shingle_k", 5)),
    )

    # 4. Leakage-free 3-way split
    train, val, eval_gate = split_train_val_eval(
        deduped,
        val_ratio=val_ratio,
        eval_gate_size=eval_gate_size,
        seed=seed,
    )

    # 5. Write JSONL outputs & stats
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "stage1_train.jsonl", train)
    _write_jsonl(output_dir / "stage1_val.jsonl", val)
    _write_jsonl(output_dir / "stage1_eval_gate.jsonl", eval_gate)

    stats = summarize_splits(train, val, eval_gate, dedup_stats, per_source_cleaned)
    stats["profile"] = profile
    stats["dry_run_previews"] = dry_run_previews
    (output_dir / "stage1_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=push_to_hub, repo_type="dataset", exist_ok=True)
        for fname in ("stage1_train.jsonl", "stage1_val.jsonl", "stage1_eval_gate.jsonl", "stage1_stats.json"):
            api.upload_file(
                path_or_fileobj=str(output_dir / fname),
                path_in_repo=fname,
                repo_id=push_to_hub,
                repo_type="dataset",
            )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1 (AgriLLM-Stage1-EN) dataset.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "stage1_mix.yaml")
    parser.add_argument("--profile", choices=("full", "fast"), default="full")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--dry-run-previews", action="store_true", help="Run offline on data/previews/stage1/*.json")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF dataset repo id to upload outputs")
    args = parser.parse_args()

    stats = build_stage1(
        config_path=args.config,
        profile=args.profile,
        output_dir=args.output_dir,
        dry_run_previews=args.dry_run_previews,
        push_to_hub=args.push_to_hub,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
