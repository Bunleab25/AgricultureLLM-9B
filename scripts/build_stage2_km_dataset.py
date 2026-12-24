#!/usr/bin/env python3
"""Build Stage 2 Khmer (AgriLLM-Stage2-KM) balanced ChatML JSONL dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from stage1.dedup_and_balance import normalize_prompt_key
from stage2_km.dedup_and_balance import (
    deduplicate_records_km,
    sample_records_km,
    split_stage2_km,
    stratified_sample_records_km,
    summarize_stage2_splits,
)
from stage2_km.refusals import (
    generate_khmer_food_refusals,
    generate_khmer_general_refusals,
    generate_khmer_safety_boundary_records,
)
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM, ChatMLRecordKM

REPO_ROOT = Path(__file__).resolve().parents[1]

HUB_UPLOAD_FILES: tuple[str, ...] = (
    "stage2_km_train.jsonl",
    "stage2_km_val.jsonl",
    "stage2_km_eval_gate.jsonl",
    "stage2_en_regression.jsonl",
    "stage2_km_stats.json",
)


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (REPO_ROOT / path)

_DRY_RUN_POSITIVE_KM: tuple[tuple[str, str, str], ...] = (
    ("តើត្រូវរៀបចំដីដាំស្រូវផ្ការំដួលដូចម្តេច?", "ភ្ជួររាស់ដី ២ ដង ពង្រាបដីឱ្យស្មើ និងដាក់ជីកំប៉ុសមុនស្ទូង។", "crops_agronomy"),
    ("តើត្រូវការពារដំឡូងមីពីជំងឺម៉ូសាអ៊ីកដោយរបៀបណា?", "ជ្រើសរើសដើមពូជគ្មានជំងឺ ដកដើមឈឺដុតចោល និងកម្ចាត់រុយស។", "soil_irrigation_disease"),
    ("តើត្រូវពិនិត្យទឹកស្រះត្រីអណ្ដែងលើកត្តាអ្វីខ្លះ?", "ពិនិត្យអុកស៊ីសែនរលាយ pH 6.5-8.5 និងផ្លាស់ប្តូរទឹកពេលទឹកស្អុយ។", "aquaculture"),
    ("តើត្រូវចិញ្ចឹមមាន់ស្រែយ៉ាងណាដើម្បីការពារជំងឺ?", "ចាក់វ៉ាក់សាំងតាមកាលវិភាគ រក្សាទ្រុងស្ងួតស្អាត និងផ្តល់ទឹកស្អាត។", "livestock_vet"),
    ("តើត្រូវសម្ងួតគ្រាប់ស្រូវក្រោយប្រមូលផលដូចម្តេច?", "ហាលសម្ងួតឱ្យសំណើមក្រោម 14% មុនច្រកបាវរក្សាទុកក្នុងឃ្លាំងស្ងួត។", "agroforestry_postharvest_tech"),
    ("តើជីអ៊ុយរ៉េគួរដាក់ប៉ុន្មានគីឡូក្រាមក្នុងមួយហិកតាសម្រាប់ស្រូវ?", "ជាទូទៅប្រើតាមដំណាក់កាលលូតលាស់ និងលទ្ធផលពិនិត្យដី ឬស្លឹក។", "crops_agronomy"),
)


def _load_preview_rows(dataset_id: str, previews_dir: Path) -> list[dict[str, Any]]:
    path = previews_dir / (dataset_id.replace("/", "__") + ".json")
    if not path.exists():
        raise FileNotFoundError(f"Preview file not found: {path}")
    return list(json.loads(path.read_text(encoding="utf-8")).get("sample_rows", []))


def _load_hf_rows(dataset_id: str) -> list[dict[str, Any]]:
    from datasets import DatasetDict, load_dataset

    loaded = load_dataset(dataset_id)
    if isinstance(loaded, DatasetDict):
        split_name = "train" if "train" in loaded else next(iter(loaded.keys()))
        ds = loaded[split_name]
    else:
        ds = loaded
    return [dict(r) for r in ds]


def _load_chatml_jsonl(path: Path, *, default_lang: str = "km") -> list[ChatMLRecordKM]:
    if not path.exists():
        return []
    out: list[ChatMLRecordKM] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            lang = obj.get("lang", default_lang)
            meta = dict(obj.get("meta") or {})
            if lang == "en" and "source_en_hash" not in meta:
                user_txt = next((m["content"] for m in obj["messages"] if m["role"] == "user"), "")
                meta["source_en_hash"] = hashlib.sha256(
                    normalize_prompt_key(user_txt).encode("utf-8")
                ).hexdigest()
            out.append(
                ChatMLRecordKM(
                    messages=obj["messages"],
                    source=obj["source"],
                    domain_bucket=obj["domain_bucket"],
                    role_bucket=obj["role_bucket"],
                    lang=lang,
                    meta=meta,
                )
            )
    return out


def _write_jsonl(path: Path, records: list[ChatMLRecordKM]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def build_stage2_km(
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
        raise ValueError(f"Unknown profile {profile!r}")

    seed = int(cfg.get("seed", 42))
    val_ratio = float(cfg.get("val_ratio", 0.05))
    eval_km_pos = int(cfg.get("eval_km_positive", 400))
    eval_km_ref = int(cfg.get("eval_km_refusal", 200))
    dedup_cfg = cfg.get("dedup", {})
    caps = cfg["profiles"][profile]["caps"]
    paths_cfg = cfg.get("paths", {})
    p_dir = previews_dir or (REPO_ROOT / "data" / "previews" / "khmer")

    if not dry_run_previews:
        loc_path = _resolve_path(paths_cfg.get("localized_km_jsonl", "data/stage2_km_localized.jsonl"))
        if not loc_path.exists():
            raise FileNotFoundError(
                f"Required localized Khmer dataset not found: {loc_path}. "
                "Run scripts/translate_stage1_to_km.py first or pass --dry-run-previews."
            )

    loader = (lambda ds_id: _load_preview_rows(ds_id, p_dir)) if dry_run_previews else _load_hf_rows

    all_records: list[ChatMLRecordKM] = []

    # 1. Positive localized KM & extension KM
    if dry_run_previews:
        all_records.extend(
            ChatMLRecordKM(
                messages=[
                    {"role": "system", "content": AGRI_SYSTEM_PROMPT_KM},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
                source="stage2_km/dry_run_seed",
                domain_bucket=bucket,
                role_bucket=bucket,
                lang="km",
            )
            for q, a, bucket in _DRY_RUN_POSITIVE_KM
        )
    else:
        loc_path = _resolve_path(paths_cfg.get("localized_km_jsonl", "data/stage2_km_localized.jsonl"))
        ext_path = _resolve_path(paths_cfg.get("extension_km_jsonl", "data/stage2_km_extension.jsonl"))
        ext_cap = int(caps.get("extension_km", 0))
        ext_selected = (
            sample_records_km(_load_chatml_jsonl(ext_path, default_lang="km"), ext_cap, seed=seed + 1)
            if ext_cap > 0
            else []
        )
        ext_shortfall = max(0, ext_cap - len(ext_selected))
        loc_target = int(caps["localized_km"]) + ext_shortfall
        all_records.extend(
            sample_records_km(_load_chatml_jsonl(loc_path, default_lang="km"), loc_target, seed=seed)
        )
        all_records.extend(ext_selected)

    # 2. Native Khmer refusals (food, general, medical, safety boundaries)
    food_conv = generate_khmer_food_refusals(
        loader("SeyhaLite/Q-A-M-khmer-Food-Conversations"),
        source="SeyhaLite/Q-A-M-khmer-Food-Conversations",
    )
    food_ds = generate_khmer_food_refusals(
        loader("seyhachhorn/khmer-food-dataset"),
        source="seyhachhorn/khmer-food-dataset",
    )
    gen_alpaca = generate_khmer_general_refusals(
        loader("saillab/alpaca-khmer-cleaned"),
        source="saillab/alpaca-khmer-cleaned",
        category="general",
    )
    gen_qa = generate_khmer_general_refusals(
        loader("kimleang123/khmer_question_answer"),
        source="kimleang123/khmer_question_answer",
        category="general",
    )
    med_qa = generate_khmer_general_refusals(
        loader("khopilot/khmer-medical-qa"),
        source="khopilot/khmer-medical-qa",
        category="medical",
    )
    safety_recs = generate_khmer_safety_boundary_records(
        ardb_preview_path=p_dir / "Soxavin__ardb-sft-v5.json"
    )

    all_records.extend(sample_records_km(food_conv, int(caps["refusal_food_conversations"]), seed=seed + 2))
    all_records.extend(sample_records_km(food_ds, int(caps["refusal_food_dataset"]), seed=seed + 3))
    all_records.extend(sample_records_km(gen_alpaca, int(caps["refusal_general_alpaca"]), seed=seed + 4))
    all_records.extend(sample_records_km(gen_qa, int(caps["refusal_general_qa"]), seed=seed + 5))
    all_records.extend(sample_records_km(med_qa, int(caps["refusal_medical"]), seed=seed + 6))
    all_records.extend(sample_records_km(safety_recs, int(caps["refusal_safety_boundary"]), seed=seed + 7))

    # 3. 15% Stage 1 English Replay (if available)
    en_train_path = _resolve_path(paths_cfg.get("stage1_en_train_jsonl", "data/stage1_train.jsonl"))
    if not dry_run_previews and en_train_path.exists():
        en_recs = _load_chatml_jsonl(en_train_path, default_lang="en")
        all_records.extend(sample_records_km(en_recs, int(caps["en_replay"]), seed=seed + 8))

    deduped, dedup_stats = deduplicate_records_km(
        all_records,
        minhash_threshold=float(dedup_cfg.get("minhash_threshold", 0.85)),
        num_perm=int(dedup_cfg.get("num_perm", 128)),
        char_k=int(dedup_cfg.get("char_k", 5)),
    )

    train, val, eval_gate = split_stage2_km(
        deduped,
        val_ratio=val_ratio,
        eval_km_positive=eval_km_pos,
        eval_km_refusal=eval_km_ref,
        seed=seed,
    )

    _write_jsonl(output_dir / "stage2_km_train.jsonl", train)
    _write_jsonl(output_dir / "stage2_km_val.jsonl", val)
    _write_jsonl(output_dir / "stage2_km_eval_gate.jsonl", eval_gate)

    en_eval_path = _resolve_path(paths_cfg.get("stage1_en_eval_jsonl", "data/stage1_eval_gate.jsonl"))
    en_reg_size = int(cfg.get("en_regression_size", 100))
    if not dry_run_previews and en_eval_path.exists():
        en_eval_recs = stratified_sample_records_km(
            _load_chatml_jsonl(en_eval_path, default_lang="en"), en_reg_size, seed=seed + 9
        )
        _write_jsonl(output_dir / "stage2_en_regression.jsonl", en_eval_recs)

    stats = summarize_stage2_splits(train, val, eval_gate, dedup_stats)
    (output_dir / "stage2_km_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=push_to_hub, repo_type="dataset", exist_ok=True)
        for fname in HUB_UPLOAD_FILES:
            fpath = output_dir / fname
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=fname,
                    repo_id=push_to_hub,
                    repo_type="dataset",
                )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 Khmer ChatML dataset.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "stage2_km_mix.yaml")
    parser.add_argument("--profile", type=str, default="medium", choices=["medium", "compact"])
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--dry-run-previews", action="store_true")
    parser.add_argument("--push-to-hub", type=str, default=None)
    args = parser.parse_args()

    stats = build_stage2_km(
        config_path=args.config,
        profile=args.profile,
        output_dir=args.output_dir,
        dry_run_previews=args.dry_run_previews,
        push_to_hub=args.push_to_hub,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
