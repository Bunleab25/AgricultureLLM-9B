#!/usr/bin/env python3
"""Stage 2 Khmer evaluation gate CLI runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from stage2_km.eval_metrics import evaluate_stage2_km_gate


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 Khmer predictions against release gates.")
    parser.add_argument("--predictions", type=Path, required=True, help="Khmer predictions JSONL.")
    parser.add_argument(
        "--en-regression",
        type=Path,
        default=None,
        help="EN regression predictions JSONL (required unless --skip-en-regression is passed).",
    )
    parser.add_argument(
        "--stage1-en-baseline",
        type=Path,
        default=None,
        help="Optional live Stage 1 EN predictions JSONL on the same EN regression slice for apples-to-apples comparison.",
    )
    parser.add_argument(
        "--min-numeric-accuracy",
        type=float,
        default=0.50,
        help="Minimum Khmer numeric agronomy accuracy threshold when numeric eval items exist.",
    )
    parser.add_argument(
        "--skip-en-regression",
        action="store_true",
        help="Explicitly waive the required EN regression gate (e.g., for dry runs).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args()

    km_preds = _read_jsonl(args.predictions)
    en_preds = _read_jsonl(args.en_regression) if args.en_regression else None
    stage1_base = _read_jsonl(args.stage1_en_baseline) if args.stage1_en_baseline else None
    report = evaluate_stage2_km_gate(
        km_preds,
        en_preds,
        stage1_baseline_predictions=stage1_base,
        min_numeric_accuracy=args.min_numeric_accuracy,
        require_en_regression=not args.skip_en_regression,
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    verdict = "PASS" if report["gates"]["all_passed"] else "FAIL"
    print(f"\nSTAGE 2 KHMER GATE VERDICT: {verdict}")
    raise SystemExit(0 if report["gates"]["all_passed"] else 1)


if __name__ == "__main__":
    main()
