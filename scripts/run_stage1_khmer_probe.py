#!/usr/bin/env python3
"""CLI runner for the 20-prompt Stage 1 Khmer probe (Base vs Stage 1 EN)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage2_km.cleaners import is_clean_khmer
from stage2_km.khmer_probe import (
    BASE_MODEL_ID,
    STAGE1_MODEL_ID,
    build_probe_messages,
    compare_probe_models,
    format_comparison_markdown,
    get_stage1_khmer_probe_prompts,
)
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_predictions_by_id(path: Path, prompts: Sequence[dict[str, Any]]) -> list[str]:
    by_id: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_id[str(row["id"])] = str(row.get("prediction", ""))

    missing = [p["id"] for p in prompts if p["id"] not in by_id]
    if missing:
        raise ValueError(f"Predictions file {path} missing prompt IDs: {missing}")
    return [by_id[p["id"]] for p in prompts]


def _run_greedy_inference(
    model_id: str,
    prompts: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int = 384,
    load_in_4bit: bool = True,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": compute_dtype,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = None
    tokenizer = None
    rows: list[dict[str, Any]] = []
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_token_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )
        eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        eos_ids = [
            tid for tid in (tokenizer.eos_token_id, eot_id) if isinstance(tid, int) and tid >= 0
        ]
        eos_token_id = list(dict.fromkeys(eos_ids)) or tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        model.eval()
        for item in prompts:
            conv = build_probe_messages(item)
            prompt_text = tokenizer.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                )
            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            pred_text = tokenizer.decode(
                new_tokens,
                skip_special_tokens=True,
            ).strip()
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "role_bucket": item["role_bucket"],
                    "model_id": model_id,
                    "prediction": pred_text,
                }
            )
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows


def _run_dry_run(prompts: Sequence[dict[str, Any]], output_dir: Path | None) -> int:
    clean_flags = [is_clean_khmer(p["prompt_km"], allow_thai=False) for p in prompts]
    folded_ok = []
    for p in prompts:
        conv = build_probe_messages(p)
        ok = (
            len(conv) == 1
            and conv[0]["role"] == "user"
            and all(m["role"] != "system" for m in conv)
            and conv[0]["content"].startswith(AGRI_SYSTEM_PROMPT_KM)
            and p["prompt_km"] in conv[0]["content"]
        )
        folded_ok.append(ok)

    category_counts: dict[str, int] = {}
    for p in prompts:
        cat = str(p["category"])
        category_counts[cat] = category_counts.get(cat, 0) + 1

    prompts_path: str | None = None
    if output_dir is not None:
        out_file = output_dir / "probe_prompts.jsonl"
        _write_jsonl(out_file, prompts)
        prompts_path = str(out_file)

    summary = {
        "mode": "dry_run",
        "num_prompts": len(prompts),
        "positive_count": sum(1 for p in prompts if p["role_bucket"] == "positive"),
        "refusal_count": sum(1 for p in prompts if p["role_bucket"] == "refusal"),
        "category_counts": category_counts,
        "all_clean_khmer": all(clean_flags),
        "all_folded_no_system_role": all(folded_ok),
        "prompts_jsonl": prompts_path,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if (summary["all_clean_khmer"] and summary["all_folded_no_system_role"]) else 1


def _write_comparison_outputs(
    report: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "probe_comparison.json"
    md_path = output_dir / "probe_comparison.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_comparison_markdown(report), encoding="utf-8")
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or score the 20-prompt Stage 1 Khmer probe (Base vs Stage 1 EN)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline validation of all 20 Khmer prompts and Gemma-2 folded formatting.",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Offline scoring & comparison from existing --base-preds and --stage1-preds JSONL files.",
    )
    parser.add_argument("--base-preds", type=Path, default=None, help="Base model predictions JSONL.")
    parser.add_argument("--stage1-preds", type=Path, default=None, help="Stage 1 EN predictions JSONL.")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_ID, help="Base model HF repo ID.")
    parser.add_argument(
        "--stage1-model", type=str, default=STAGE1_MODEL_ID, help="Stage 1 EN model HF repo ID."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage1_khmer_probe"),
        help="Directory to save prompt/prediction/comparison artifacts.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=384,
        help="Maximum generated tokens per prompt in GPU mode.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load models in 4-bit NF4 quantization (default: True for T4/L4 VRAM safety).",
    )
    args = parser.parse_args(argv)

    prompts = get_stage1_khmer_probe_prompts()

    if args.dry_run:
        return _run_dry_run(prompts, args.output_dir)

    if args.score_only:
        if not args.base_preds or not args.stage1_preds:
            parser.error("--score-only requires both --base-preds and --stage1-preds")
        base_texts = _load_predictions_by_id(args.base_preds, prompts)
        stage1_texts = _load_predictions_by_id(args.stage1_preds, prompts)
        report = compare_probe_models(
            prompts,
            base_texts,
            stage1_texts,
            base_model_id=args.base_model,
            stage1_model_id=args.stage1_model,
        )
        json_path, md_path = _write_comparison_outputs(report, args.output_dir)
        print(
            json.dumps(
                {
                    "mode": "score_only",
                    "comparison_json": str(json_path),
                    "comparison_md": str(md_path),
                    "deltas": report["deltas"],
                    "recommendation": report["recommendation"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    # Default GPU sequential inference mode (T4 15 GB safe)
    _write_jsonl(args.output_dir / "probe_prompts.jsonl", prompts)

    base_rows = _run_greedy_inference(
        args.base_model,
        prompts,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit,
    )
    _write_jsonl(args.output_dir / "base_preds.jsonl", base_rows)

    stage1_rows = _run_greedy_inference(
        args.stage1_model,
        prompts,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit,
    )
    _write_jsonl(args.output_dir / "stage1_preds.jsonl", stage1_rows)

    report = compare_probe_models(
        prompts,
        [r["prediction"] for r in base_rows],
        [r["prediction"] for r in stage1_rows],
        base_model_id=args.base_model,
        stage1_model_id=args.stage1_model,
    )
    json_path, md_path = _write_comparison_outputs(report, args.output_dir)
    print(format_comparison_markdown(report))
    print(f"Saved: {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
