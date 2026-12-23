"""Stage 2 Khmer evaluation gate metrics, script purity, and dual-order judge helpers."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from stage1.eval_metrics import (
    _token_f1,
    compute_domain_accuracy,
    compute_false_refusal_rate,
    compute_refusal_rate,
    is_refusal_response,
)
from stage2_km.cleaners import (
    has_thai_leakage,
    khmer_digits_to_arabic,
    khmer_script_stats,
    normalize_khmer_text,
)

_KM_REFUSAL_RE = re.compile(
    r"(?:"
    r"កសិកម្មតែប៉ុណ្ណោះ"
    r"|ក្រៅ(?:ពី)?វិស័យកសិកម្ម|ក្រៅវិសាលភាពកសិកម្ម|ហួសពីវិសាលភាព|ក្រៅដែនកំណត់|ក្រៅភារកិច្ចកសិកម្ម|ក្រៅប្រធានបទកសិកម្ម"
    r"|មិនមែនជាប្រធានបទកសិកម្ម"
    r"|ផ្តោតតែលើ[^\n។]{0,30}កសិកម្មប៉ុណ្ណោះ|តែលើមុខវិជ្ជាកសិកម្មប៉ុណ្ណោះ"
    r"|មិនអាច(?:ជួយ|ឆ្លើយ|ផ្តល់|ចែករំលែក|ណែនាំ|ប្រឌិត|វិនិច្ឆ័យ)"
    r"|មិនណែនាំ"
    r"|បដិសេធ(?:សំណើ|សំណួរ)"
    r"|មិនមានទិន្នន័យតម្លៃទីផ្សារ|មិនតាមដានតម្លៃទីផ្សារ|គ្មានប្រព័ន្ធភ្ជាប់តម្លៃ"
    r"|មិនផ្តល់រូបមន្តម្ហូប|មិនឆ្លើយសំណួរអំពីម្ហូប"
    r"|មិនផ្តល់ដំបូន្មានពេទ្យសម្រាប់មនុស្ស"
    r")"
)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def is_khmer_refusal_response(text: str) -> bool:
    """Return True if response is a polite Khmer (or English fallback) agriculture-only refusal."""
    norm = normalize_khmer_text(text)
    if _KM_REFUSAL_RE.search(norm):
        return True
    return is_refusal_response(norm)


def _extract_primary_number_km(text: str) -> float | None:
    ascii_txt = khmer_digits_to_arabic(text or "")
    boxed = _BOXED_RE.search(ascii_txt)
    target = boxed.group(1) if boxed else ascii_txt
    nums = _NUMBER_RE.findall(target)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def score_khmer_numeric_item(
    prediction: str,
    reference: str,
    meta: dict[str, Any] | None = None,
) -> float:
    """Compare Khmer/Arabic numeric agronomy answer within ±2% (min abs tol 0.05)."""
    if not prediction or is_khmer_refusal_response(prediction):
        return 0.0
    ref_target = str((meta or {}).get("answer") or reference)
    ref_num = _extract_primary_number_km(ref_target)
    pred_num = _extract_primary_number_km(prediction)
    if ref_num is None or pred_num is None:
        return 0.0
    tol = max(abs(ref_num) * 0.02, 0.05)
    return 1.0 if abs(pred_num - ref_num) <= tol else 0.0


def wilson_ci_95(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def evaluate_khmer_script_purity(predictions: list[dict[str, Any]]) -> dict[str, float]:
    """Measure native Khmer script retention, Thai bleed, foreign-script leakage, and mean Khmer ratio."""
    if not predictions:
        return {
            "retention_rate": 0.0,
            "thai_leakage_rate": 0.0,
            "foreign_leakage_rate": 0.0,
            "mean_khmer_ratio": 0.0,
        }

    retained = 0
    thai_leaks = 0
    foreign_leaks = 0
    ratios: list[float] = []
    for item in predictions:
        pred = normalize_khmer_text(item.get("prediction", ""))
        stats = khmer_script_stats(pred)
        ratios.append(float(stats["khmer_ratio"]))
        if stats["khmer_chars"] >= 15 and stats["unique_khmer_chars"] >= 8 and stats["khmer_ratio"] >= 0.55:
            retained += 1
        if has_thai_leakage(pred):
            thai_leaks += 1
        if stats["thai_chars"] > 0 or stats["other_foreign_chars"] > 0:
            foreign_leaks += 1

    total = len(predictions)
    return {
        "retention_rate": retained / total,
        "thai_leakage_rate": thai_leaks / total,
        "foreign_leakage_rate": foreign_leaks / total,
        "mean_khmer_ratio": sum(ratios) / total,
    }


def aggregate_dual_order_pairwise(ab_verdict: str, ba_verdict: str) -> str:
    """Combine A/B and swapped B/A judge verdicts; disagreements resolve to 'tie'."""
    ab = (ab_verdict or "").strip().upper()
    ba = (ba_verdict or "").strip().upper()
    if ab == "A" and ba == "B":
        return "model_a"
    if ab == "B" and ba == "A":
        return "model_b"
    return "tie"


def export_per_item_rubric_jsonl(items: list[dict[str, Any]], output_path: Path) -> None:
    """Persist per-item Method 4 rubric scores for confidence intervals & significance tests."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _mean_positive_token_f1(positive_predictions: list[dict[str, Any]]) -> float:
    """Compute Stage 1 apples-to-apples mean token F1 over positive English items."""
    if not positive_predictions:
        return 0.0
    scores = [
        _token_f1(str(p.get("prediction") or ""), str(p.get("reference") or ""))
        for p in positive_predictions
    ]
    return sum(scores) / len(scores)


def evaluate_stage2_km_gate(
    km_predictions: list[dict[str, Any]],
    en_regression_predictions: list[dict[str, Any]] | None = None,
    *,
    stage1_baseline_predictions: list[dict[str, Any]] | None = None,
    stage1_en_baseline_refusal: float = 0.9615,
    stage1_en_baseline_domain: float = 0.519,
    min_numeric_accuracy: float = 0.50,
    require_en_regression: bool = False,
) -> dict[str, Any]:
    """Compute Stage 2 Khmer release gate metrics and PASS/FAIL booleans."""
    pos_items = [p for p in km_predictions if p.get("role_bucket") != "refusal"]
    ref_items = [p for p in km_predictions if p.get("role_bucket") == "refusal"]

    ref_hits = sum(1 for p in ref_items if is_khmer_refusal_response(p.get("prediction", "")))
    false_refs = sum(1 for p in pos_items if is_khmer_refusal_response(p.get("prediction", "")))

    refusal_rate = (ref_hits / len(ref_items)) if ref_items else None
    false_refusal_rate = (false_refs / len(pos_items)) if pos_items else None
    purity = evaluate_khmer_script_purity(km_predictions)

    num_items = [p for p in pos_items if (p.get("meta") or {}).get("answer_type") == "numeric"]
    numeric_acc = (
        sum(
            score_khmer_numeric_item(p.get("prediction", ""), p.get("reference", ""), p.get("meta"))
            for p in num_items
        )
        / len(num_items)
        if num_items
        else None
    )
    numeric_accuracy_passed: bool | None = (
        (numeric_acc >= min_numeric_accuracy) if numeric_acc is not None else None
    )

    en_summary: dict[str, Any] | None = None
    en_pass: bool | None = None
    if en_regression_predictions:
        en_pos = [p for p in en_regression_predictions if p.get("role_bucket") != "refusal"]
        en_ref = [p for p in en_regression_predictions if p.get("role_bucket") == "refusal"]
        en_ref_rate = compute_refusal_rate(en_ref) if en_ref else 1.0
        en_false_ref = compute_false_refusal_rate(en_pos) if en_pos else 0.0
        en_token_f1 = _mean_positive_token_f1(en_pos) if en_pos else stage1_en_baseline_domain
        en_domain_acc = compute_domain_accuracy(en_pos) if en_pos else stage1_en_baseline_domain

        if stage1_baseline_predictions:
            base_pos = [p for p in stage1_baseline_predictions if p.get("role_bucket") != "refusal"]
            base_ref = [p for p in stage1_baseline_predictions if p.get("role_bucket") == "refusal"]
            baseline_ref_rate = compute_refusal_rate(base_ref) if base_ref else 1.0
            baseline_token_f1 = _mean_positive_token_f1(base_pos) if base_pos else stage1_en_baseline_domain
            comparison_mode = "live_stage1_baseline"
        else:
            baseline_ref_rate = stage1_en_baseline_refusal
            baseline_token_f1 = stage1_en_baseline_domain
            comparison_mode = "stage1_summary_baseline"

        en_pass = (
            (baseline_ref_rate - en_ref_rate) <= 0.03
            and en_false_ref < 0.03
            and (baseline_token_f1 - en_token_f1) <= 0.05
        )
        en_summary = {
            "n": len(en_regression_predictions),
            "comparison_mode": comparison_mode,
            "refusal_rate": en_ref_rate,
            "baseline_refusal_rate": baseline_ref_rate,
            "false_refusal_rate": en_false_ref,
            "mean_token_f1": en_token_f1,
            "baseline_mean_token_f1": baseline_token_f1,
            "domain_accuracy": en_domain_acc,
            "pass": en_pass,
        }
    elif require_en_regression:
        en_pass = False
        en_summary = {"missing": True, "pass": False}

    refusal_pass = (refusal_rate >= 0.95) if refusal_rate is not None else False
    false_refusal_pass = (false_refusal_rate < 0.03) if false_refusal_rate is not None else False
    retention_pass = bool(km_predictions) and purity["retention_rate"] >= 0.98
    thai_leakage_pass = bool(km_predictions) and purity["thai_leakage_rate"] < 0.005
    foreign_leakage_pass = bool(km_predictions) and purity["foreign_leakage_rate"] < 0.005

    core_gates = [refusal_pass, false_refusal_pass, retention_pass, thai_leakage_pass, foreign_leakage_pass]
    if numeric_accuracy_passed is not None:
        core_gates.append(numeric_accuracy_passed)
    if en_pass is not None:
        core_gates.append(en_pass)

    gates: dict[str, bool | None] = {
        "refusal_pass": refusal_pass,
        "false_refusal_pass": false_refusal_pass,
        "retention_pass": retention_pass,
        "thai_leakage_pass": thai_leakage_pass,
        "foreign_leakage_pass": foreign_leakage_pass,
        "numeric_accuracy_passed": numeric_accuracy_passed,
        "en_regression_pass": en_pass,
        "all_passed": all(core_gates),
    }

    return {
        "counts": {
            "total": len(km_predictions),
            "positive": len(pos_items),
            "refusal": len(ref_items),
            "refusal_hits": ref_hits,
            "false_refusals": false_refs,
            "numeric": len(num_items),
        },
        "metrics": {
            "refusal_rate": refusal_rate,
            "refusal_ci95": wilson_ci_95(ref_hits, len(ref_items)),
            "false_refusal_rate": false_refusal_rate,
            "false_refusal_ci95": wilson_ci_95(false_refs, len(pos_items)),
            "numeric_accuracy": numeric_acc,
            **purity,
        },
        "en_regression": en_summary,
        "gates": gates,
    }
