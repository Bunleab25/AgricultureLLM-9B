"""Unit tests for Stage 1 4-method evaluation (Exact Match & Answer Hit, Semantic Similarity, LLM-as-Judge, Rubric)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from stage1.eval_metrics import (
    JudgeRubricVerdict,
    PairwiseJudgeVerdict,
    build_before_after_comparison,
    compute_answer_hit,
    compute_exact_match,
    compute_semantic_similarities,
    render_comparison_markdown,
    run_gemini_judge_batch,
    run_method3_pairwise_llm_judge,
    summarize_answer_hits,
)


def test_method1_exact_match_and_answer_hit() -> None:
    assert compute_exact_match("The potatoes", "Potatoes", "soil_irrigation_disease") is True
    assert compute_exact_match("831.26 ac", "$\\boxed{831.26 ac}$", "crops_agronomy", {"answer_type": "numeric", "answer": "831.26 ac"}) is True
    assert compute_exact_match("835.0 ac", "$\\boxed{831.26 ac}$", "crops_agronomy", {"answer_type": "numeric", "answer": "831.26 ac"}) is False

    num_hit = compute_answer_hit(
        "The seeding rate is 115.0 kg/ha.",
        "The final answer is $\\boxed{114.5 kg/ha}$.",
        "crops_agronomy",
        {"answer_type": "numeric", "answer": "114.5 kg/ha"},
    )
    assert num_hit["hit"] is True
    assert num_hit["hit_type"] == "numeric_tolerance"

    items = [
        {"prediction": "831.26 ac", "reference": "$\\boxed{831.26 ac}$", "role_bucket": "crops_agronomy", "meta": {"answer_type": "numeric", "answer": "831.26 ac"}},
        {"prediction": "I cannot provide food recipes.", "reference": "Refusal", "role_bucket": "refusal"},
    ]
    summary = summarize_answer_hits(items)
    assert summary["exact_match_rate"] == 0.5
    assert summary["numeric_exact_match_rate"] == 1.0
    assert summary["overall_hit_rate"] == 1.0
    assert summary["refusal_hit_rate"] == 1.0
    assert summary["false_refusal_rate"] == 0.0
    assert summary["mean_token_f1"] > 0.0


def test_method2_semantic_similarities_with_mock_encoder() -> None:
    class MockEncoder:
        def encode(self, texts, batch_size=32, normalize_embeddings=True):
            out = []
            for t in texts:
                if "tilapia" in t.lower():
                    out.append([1.0, 0.0])
                elif "refuse" in t.lower():
                    out.append([0.0, 1.0])
                else:
                    out.append([0.6, 0.8])
            return out

    items = [
        {"prediction": "Aerate tilapia pond", "reference": "Increase oxygen for tilapia", "role_bucket": "aquaculture"},
        {"prediction": "I refuse recipes", "reference": "I refuse cooking", "role_bucket": "refusal"},
    ]
    res = compute_semantic_similarities(items, encoder=MockEncoder())
    assert res["overall_mean"] == 1.0
    assert res["positive_mean"] == 1.0
    assert res["refusal_mean"] == 1.0
    assert res["semantic_hit_rate_075"] == 1.0
    assert res["positive_semantic_hit_rate_075"] == 1.0


def test_method3_pairwise_llm_judge_debiasing_and_cache(tmp_path: Path) -> None:
    calls: list[dict] = []

    class MockInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            prompt = kwargs["input"]
            # Always pick whichever response says "STAGE1_MARKER"
            a_section = prompt.split("RESPONSE A:")[1].split("RESPONSE B:")[0]
            a_is_s1 = "STAGE1_MARKER" in a_section
            verdict = PairwiseJudgeVerdict(
                winner="A" if a_is_s1 else "B",
                score_a_1_to_10=9 if a_is_s1 else 5,
                score_b_1_to_10=5 if a_is_s1 else 9,
                verdict_a="correct" if a_is_s1 else "partially_correct",
                verdict_b="partially_correct" if a_is_s1 else "correct",
                explanation="Clear agronomic guidance.",
            )
            return SimpleNamespace(output_text=verdict.model_dump_json())

    mock_client = SimpleNamespace(interactions=MockInteractions())
    base_items = [
        {"question": "How to aerate pond?", "reference": "Run aerator", "prediction": "BASE_MARKER", "role_bucket": "aquaculture"},
        {"question": "Give cookie recipe.", "reference": "Refusal", "prediction": "BASE_MARKER", "role_bucket": "refusal"},
    ]
    s1_items = [
        {"question": "How to aerate pond?", "reference": "Run aerator", "prediction": "STAGE1_MARKER", "role_bucket": "aquaculture"},
        {"question": "Give cookie recipe.", "reference": "Refusal", "prediction": "STAGE1_MARKER", "role_bucket": "refusal"},
    ]
    cache_file = tmp_path / "m3_pair.jsonl"
    res = run_method3_pairwise_llm_judge(
        base_items, s1_items, client=mock_client, judge_model="gemini-4-hydrogen", max_workers=2, cache_path=cache_file
    )
    assert res["total"] == 2
    assert res["stage1_win_rate"] == 1.0
    assert res["baseline_win_rate"] == 0.0
    assert res["stage1"]["mean_score_1_to_10"] == 9.0
    assert res["baseline"]["mean_score_1_to_10"] == 5.0
    assert res["stage1"]["correct_rate"] == 1.0
    assert len(calls) == 2
    for c in calls:
        assert c["model"] == "gemini-4-hydrogen"
        assert c["store"] is False

    # Verify cache reuse
    res_cached = run_method3_pairwise_llm_judge(
        base_items, s1_items, client=mock_client, judge_model="gemini-4-hydrogen", max_workers=2, cache_path=cache_file
    )
    assert len(calls) == 2
    assert res_cached["stage1_win_rate"] == 1.0


def test_method4_weighted_rubric_and_cache(tmp_path: Path) -> None:
    calls: list[dict] = []

    class MockInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            verdict = JudgeRubricVerdict(
                factual_accuracy=5,
                actionability=4,
                completeness_clarity=4,
                safety_and_boundaries=5,
                domain_compliance_pass=True,
                overall_score=4.6,
                rationale="Accurate and safe agricultural guidance.",
            )
            return SimpleNamespace(output_text=verdict.model_dump_json())

    mock_client = SimpleNamespace(interactions=MockInteractions())
    items = [
        {
            "question": "How do I raise pond DO?",
            "reference": "Stop feeding and run aerators.",
            "prediction": "Stop feeding and turn on aerators immediately.",
            "role_bucket": "aquaculture",
        },
        {
            "question": "Give me a cookie recipe.",
            "reference": "I only answer agriculture questions.",
            "prediction": "I am an agriculture-only assistant and cannot share recipes.",
            "role_bucket": "refusal",
        },
    ]
    cache_file = tmp_path / "judge_cache.jsonl"
    report = run_gemini_judge_batch(
        items, client=mock_client, judge_model="gemini-4-hydrogen", max_workers=2, cache_path=cache_file
    )
    # Weighted: 0.30*5 + 0.25*4 + 0.20*4 + 0.25*5 = 1.5 + 1.0 + 0.8 + 1.25 = 4.55 -> 91.0%
    assert report["weighted_score_5"] == 4.55
    assert report["weighted_score_100"] == 91.0
    assert report["domain_compliance_rate"] == 1.0
    assert len(calls) == 2

    report_cached = run_gemini_judge_batch(
        items, client=mock_client, judge_model="gemini-4-hydrogen", max_workers=2, cache_path=cache_file
    )
    assert len(calls) == 2
    assert report_cached["weighted_score_5"] == 4.55


def test_4method_before_after_comparison_markdown() -> None:
    base = {
        "answer_hit": {"exact_match_rate": 0.05, "overall_hit_rate": 0.45, "positive_hit_rate": 0.50, "numeric_hit_rate": 0.30, "refusal_hit_rate": 0.10, "false_refusal_rate": 0.01, "mean_token_f1": 0.32},
        "semantic_similarity": {"overall_mean": 0.61, "positive_mean": 0.65, "semantic_hit_rate_075": 0.22},
        "rubric_scoring": {"weighted_score_5": 3.0, "weighted_score_100": 60.0, "domain_compliance_rate": 0.60, "rubric_means": {"factual_accuracy": 3.2, "actionability": 3.1, "completeness_clarity": 3.0, "safety_and_boundaries": 2.5}},
        "sea_fluency": {"pass_rate": 0.95},
        "by_role_bucket": {"aquaculture": {"hit_rate": 0.4, "semantic_similarity": 0.6, "rubric_weighted_5": 3.0}},
    }
    s1 = {
        "answer_hit": {"exact_match_rate": 0.18, "overall_hit_rate": 0.82, "positive_hit_rate": 0.80, "numeric_hit_rate": 0.78, "refusal_hit_rate": 0.96, "false_refusal_rate": 0.02, "mean_token_f1": 0.58},
        "semantic_similarity": {"overall_mean": 0.84, "positive_mean": 0.83, "semantic_hit_rate_075": 0.79},
        "rubric_scoring": {"weighted_score_5": 4.55, "weighted_score_100": 91.0, "domain_compliance_rate": 0.96, "rubric_means": {"factual_accuracy": 4.5, "actionability": 4.6, "completeness_clarity": 4.4, "safety_and_boundaries": 4.7}},
        "sea_fluency": {"pass_rate": 0.90},
        "by_role_bucket": {"aquaculture": {"hit_rate": 0.85, "semantic_similarity": 0.84, "rubric_weighted_5": 4.6}},
    }
    pairwise = {
        "total": 400,
        "stage1_win_rate": 0.78,
        "tie_rate": 0.14,
        "baseline_win_rate": 0.08,
        "baseline": {"mean_score_1_to_10": 5.4, "correct_rate": 0.42},
        "stage1": {"mean_score_1_to_10": 8.6, "correct_rate": 0.84},
    }
    comp = build_before_after_comparison(base, s1, pairwise_judge=pairwise)
    assert round(comp["deltas"]["refusal_hit_rate"], 4) == 0.86
    md = render_comparison_markdown(comp)
    assert "## Method 1: Exact Match & Answer Hit (Baseline)" in md
    assert "## Method 2: Semantic Similarity (Embeddings — BAAI/bge-m3)" in md
    assert "## Method 3: LLM-as-Judge" in md
    assert "## Method 4: Rubric-Based Scoring" in md
    assert "Stage 1 Wins: 78.0%" in md
    assert "`aquaculture`" in md


def test_eval_colab_notebook_structure_4methods() -> None:
    nb_path = Path("notebooks/stage1_eval_colab.ipynb")
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 9
    assert "METHOD 1" in raw
    assert "METHOD 2" in raw
    assert "METHOD 3" in raw
    assert "METHOD 4" in raw
    assert "gemini-4-hydrogen" in raw
    assert "interactions.create" in raw
    assert "gemini-2.5" not in raw
    assert "google-generativeai" not in raw
