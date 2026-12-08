#!/usr/bin/env python3
"""Stage 1 4-Method Evaluation & Before-vs-After Comparison CLI.

Methods:
  1. Exact Match & Answer Hit (Baseline)
  2. Semantic Similarity (Embeddings — BAAI/bge-m3)
  3. LLM-as-Judge (Holistic 1-10 Score, Verdict & Blinded A/B Pairwise via gemini-4-hydrogen)
  4. Rubric-Based Scoring (Weighted 4-Criterion Agriculture Rubric via gemini-4-hydrogen)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from stage1.eval_metrics import (
    build_before_after_comparison,
    compute_semantic_similarities,
    evaluate_method1_lexical_baseline,
    evaluate_sea_fluency,
    render_comparison_markdown,
    run_method3_llm_judge_single,
    run_method3_pairwise_llm_judge,
    run_method4_rubric_scoring,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def evaluate_prediction_set(
    items: list[dict[str, Any]],
    *,
    sea_items: list[dict[str, Any]] | None = None,
    embedding_model: str = "BAAI/bge-m3",
    skip_semantic: bool = False,
    skip_judge: bool = False,
    skip_rubric: bool = False,
    run_single_holistic_judge: bool = True,
    judge_model: str = "gemini-4-hydrogen",
    judge_workers: int = 8,
    cache_prefix: Path | None = None,
) -> dict[str, Any]:
    """Run Method 1, Method 2, optional Method 3 (single), and Method 4 on a prediction set."""
    answer_hit = evaluate_method1_lexical_baseline(items)

    if skip_semantic:
        semantic: dict[str, Any] = {
            "model": embedding_model,
            "skipped": True,
            "overall_mean": 0.0,
            "positive_mean": 0.0,
            "refusal_mean": 0.0,
            "semantic_hit_rate_075": 0.0,
            "by_role_bucket": {},
        }
    else:
        semantic = compute_semantic_similarities(items, model_name=embedding_model)

    if skip_judge or not run_single_holistic_judge:
        holistic: dict[str, Any] = {
            "judge_model": judge_model,
            "skipped": skip_judge,
            "mean_score_1_to_10": 0.0,
            "correct_rate": 0.0,
            "by_role_bucket": {},
        }
    else:
        holistic = run_method3_llm_judge_single(
            items,
            judge_model=judge_model,
            max_workers=judge_workers,
            cache_path=Path(f"{cache_prefix}_m3_single.jsonl") if cache_prefix else None,
        )

    if skip_rubric:
        rubric: dict[str, Any] = {
            "judge_model": judge_model,
            "skipped": True,
            "overall_score": 0.0,
            "weighted_score_5": 0.0,
            "weighted_score_100": 0.0,
            "domain_compliance_rate": 0.0,
            "rubric_means": {},
            "by_role_bucket": {},
        }
    else:
        rubric = run_method4_rubric_scoring(
            items,
            judge_model=judge_model,
            max_workers=judge_workers,
            cache_path=Path(f"{cache_prefix}_m4_rubric.jsonl") if cache_prefix else None,
        )

    sea_fluency = evaluate_sea_fluency(sea_items or [])

    all_buckets = sorted(
        set(answer_hit.get("by_role_bucket", {}))
        | set(semantic.get("by_role_bucket", {}))
        | set(rubric.get("by_role_bucket", {}))
    )
    by_role_bucket: dict[str, dict[str, Any]] = {}
    for rb in all_buckets:
        by_role_bucket[rb] = {
            "count": answer_hit.get("by_role_bucket", {}).get(rb, {}).get("count", 0),
            "exact_match_rate": answer_hit.get("by_role_bucket", {}).get(rb, {}).get("exact_match_rate", 0.0),
            "hit_rate": answer_hit.get("by_role_bucket", {}).get(rb, {}).get("hit_rate", 0.0),
            "semantic_similarity": semantic.get("by_role_bucket", {}).get(rb, {}).get("mean_similarity", 0.0),
            "rubric_weighted_5": rubric.get("by_role_bucket", {}).get(rb, {}).get("weighted_score_5", 0.0),
            "judge_overall": rubric.get("by_role_bucket", {}).get(rb, {}).get("overall_score", 0.0),
            "domain_compliance": rubric.get("by_role_bucket", {}).get(rb, {}).get("domain_compliance_rate", 0.0),
        }

    return {
        "total_items": len(items),
        "answer_hit": {k: v for k, v in answer_hit.items() if k != "per_item"},
        "semantic_similarity": {k: v for k, v in semantic.items() if k != "per_item_scores"},
        "llm_judge_holistic": {k: v for k, v in holistic.items() if k != "per_item_verdicts"},
        "rubric_scoring": {k: v for k, v in rubric.items() if k != "per_item_verdicts"},
        "sea_fluency": sea_fluency,
        "by_role_bucket": by_role_bucket,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 4-Method Evaluation (Exact Match & Answer Hit, Semantic Similarity, LLM-as-Judge, Rubric-Based Scoring)."
    )
    parser.add_argument("--stage1-preds", type=Path, required=True, help="JSONL predictions from Stage 1 model")
    parser.add_argument("--baseline-preds", type=Path, default=None, help="Optional JSONL predictions from base model")
    parser.add_argument("--stage1-sea-preds", type=Path, default=None, help="Optional SEA sanity predictions for Stage 1")
    parser.add_argument("--baseline-sea-preds", type=Path, default=None, help="Optional SEA sanity predictions for Base")
    parser.add_argument("--embedding-model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--skip-semantic", action="store_true", help="Skip Method 2 (SentenceTransformer embeddings)")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Method 3 (Gemini LLM-as-Judge)")
    parser.add_argument("--skip-rubric", action="store_true", help="Skip Method 4 (Gemini Rubric-Based Scoring)")
    parser.add_argument("--judge-model", type=str, default="gemini-4-hydrogen")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/eval_cache"))
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    stage1_items = _load_jsonl(args.stage1_preds)
    stage1_sea = _load_jsonl(args.stage1_sea_preds) if args.stage1_sea_preds else None
    has_baseline = args.baseline_preds is not None

    stage1_report = evaluate_prediction_set(
        stage1_items,
        sea_items=stage1_sea,
        embedding_model=args.embedding_model,
        skip_semantic=args.skip_semantic,
        skip_judge=args.skip_judge,
        skip_rubric=args.skip_rubric,
        run_single_holistic_judge=not has_baseline,
        judge_model=args.judge_model,
        judge_workers=args.judge_workers,
        cache_prefix=args.cache_dir / "stage1",
    )

    payload: dict[str, Any] = {"stage1": stage1_report}
    md_text = ""

    if has_baseline:
        baseline_items = _load_jsonl(args.baseline_preds)
        baseline_sea = _load_jsonl(args.baseline_sea_preds) if args.baseline_sea_preds else None
        baseline_report = evaluate_prediction_set(
            baseline_items,
            sea_items=baseline_sea,
            embedding_model=args.embedding_model,
            skip_semantic=args.skip_semantic,
            skip_judge=args.skip_judge,
            skip_rubric=args.skip_rubric,
            run_single_holistic_judge=False,
            judge_model=args.judge_model,
            judge_workers=args.judge_workers,
            cache_prefix=args.cache_dir / "baseline",
        )
        pairwise_judge = (
            {"judge_model": args.judge_model, "skipped": True, "total": 0}
            if args.skip_judge
            else run_method3_pairwise_llm_judge(
                baseline_items,
                stage1_items,
                judge_model=args.judge_model,
                max_workers=args.judge_workers,
                cache_path=args.cache_dir / "method3_pairwise_judge_cache.jsonl",
            )
        )
        comparison = build_before_after_comparison(
            baseline_report,
            stage1_report,
            pairwise_judge={k: v for k, v in pairwise_judge.items() if k != "per_item_verdicts"},
        )
        payload["baseline"] = baseline_report
        payload["pairwise_judge"] = {k: v for k, v in pairwise_judge.items() if k != "per_item_verdicts"}
        payload["comparison"] = comparison
        md_text = render_comparison_markdown(comparison)
        print(md_text)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.output_md and md_text:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    sys.exit(0)


if __name__ == "__main__":
    main()
