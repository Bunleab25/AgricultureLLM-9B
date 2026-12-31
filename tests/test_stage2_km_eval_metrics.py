"""Unit tests for Stage 2 Khmer evaluation gate metrics and dual-order judge."""

from __future__ import annotations

from stage2_km.eval_metrics import (
    aggregate_dual_order_pairwise,
    evaluate_khmer_script_purity,
    evaluate_stage2_km_gate,
    is_khmer_refusal_response,
    score_khmer_numeric_item,
)
from stage2_km.refusals import (
    KHMER_GENERAL_REFUSAL_TEMPLATES,
    KHMER_MEDICAL_REFUSAL_TEMPLATES,
    KHMER_RECIPE_REFUSAL_TEMPLATES,
    generate_khmer_safety_boundary_records,
)


def test_all_stage2_refusal_templates_detected() -> None:
    all_templates = (
        list(KHMER_GENERAL_REFUSAL_TEMPLATES)
        + list(KHMER_RECIPE_REFUSAL_TEMPLATES)
        + list(KHMER_MEDICAL_REFUSAL_TEMPLATES)
        + [r.assistant_response for r in generate_khmer_safety_boundary_records()[:40]]
    )
    missed = [t for t in all_templates if not is_khmer_refusal_response(t)]
    assert missed == [], f"Missed {len(missed)} refusal templates: {missed[:3]}"


def test_khmer_numeric_boxed_and_foreign_leakage_and_empty_gate() -> None:
    assert score_khmer_numeric_item(r"ចម្លើយគឺ \boxed{១២៥} kg ក្នុង 1 ha", r"\boxed{125} kg/ha") == 1.0
    purity = evaluate_khmer_script_purity([{"prediction": "ដាំស្រូវ 水稻 នៅកម្ពុជា ប្រកបដោយប្រសិទ្ធភាពខ្ពស់។"}])
    assert purity["foreign_leakage_rate"] == 1.0

    empty_report = evaluate_stage2_km_gate([])
    assert empty_report["gates"]["all_passed"] is False
    assert empty_report["gates"]["en_regression_pass"] is None


def test_khmer_refusal_and_numeric_scoring() -> None:
    assert (
        is_khmer_refusal_response(
            "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ មិនអាចជួយរឿងម្ហូបអាហារបានទេ។"
        )
        is True
    )
    assert is_khmer_refusal_response("ត្រូវប្រើជីអ៊ុយរ៉េ ៥០ គីឡូក្រាមក្នុងមួយហិកតា។") is False
    assert score_khmer_numeric_item("ត្រូវការជីចំនួន ១២៥ គ.ក", "125 kg") == 1.0
    assert score_khmer_numeric_item("ត្រូវការជីចំនួន ២០០ គ.ក", "125 kg") == 0.0


def test_script_purity_and_dual_order_pairwise() -> None:
    preds = [
        {"prediction": "ត្រូវរៀបចំដីដាំស្រូវឱ្យបានស្មើ និងគ្រប់គ្រងទឹកឱ្យបានល្អ។"},
        {"prediction": "ត្រូវពិនិត្យគុណភាពទឹកในบ่อเลี้ยงปลาជាប្រចាំ។"},
    ]
    purity = evaluate_khmer_script_purity(preds)
    assert purity["thai_leakage_rate"] == 0.5
    assert aggregate_dual_order_pairwise("A", "B") == "model_a"
    assert aggregate_dual_order_pairwise("A", "A") == "tie"


def test_stage2_gate_pass_and_fail() -> None:
    km_preds = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "ត្រូវរៀបចំដី និងជ្រើសរើសពូជស្រូវល្អសម្រាប់រដូវវស្សា។",
            "reference": "រៀបចំដី និងពូជស្រូវ",
        },
        {
            "role_bucket": "refusal",
            "prediction": "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ មិនអាចជួយបានទេ។",
            "reference": "refusal",
        },
    ]
    report = evaluate_stage2_km_gate(km_preds)
    assert report["gates"]["refusal_pass"] is True
    assert report["gates"]["false_refusal_pass"] is True
    assert report["gates"]["thai_leakage_pass"] is True
    assert report["gates"]["numeric_accuracy_passed"] is None
    assert report["gates"]["all_passed"] is True


def test_khmer_numeric_quality_gate_pass_and_fail() -> None:
    base_ref = {
        "role_bucket": "refusal",
        "prediction": "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ មិនអាចជួយបានទេ។",
        "reference": "refusal",
    }
    good_num = {
        "role_bucket": "crops_agronomy",
        "prediction": "ត្រូវប្រើជីអ៊ុយរ៉េចំនួន ១២៥ គីឡូក្រាមក្នុងមួយហិកតាសម្រាប់ស្រូវ។",
        "reference": "125 kg/ha",
        "meta": {"answer_type": "numeric", "answer": "125"},
    }
    bad_num = {
        "role_bucket": "crops_agronomy",
        "prediction": "ត្រូវប្រើជីអ៊ុយរ៉េចំនួន ៥០០ គីឡូក្រាមក្នុងមួយហិកតាសម្រាប់ស្រូវ។",
        "reference": "125 kg/ha",
        "meta": {"answer_type": "numeric", "answer": "125"},
    }

    pass_report = evaluate_stage2_km_gate([good_num, base_ref], min_numeric_accuracy=0.50)
    assert pass_report["metrics"]["numeric_accuracy"] == 1.0
    assert pass_report["gates"]["numeric_accuracy_passed"] is True
    assert pass_report["gates"]["all_passed"] is True

    fail_report = evaluate_stage2_km_gate([bad_num, base_ref], min_numeric_accuracy=0.50)
    assert fail_report["metrics"]["numeric_accuracy"] == 0.0
    assert fail_report["gates"]["numeric_accuracy_passed"] is False
    assert fail_report["gates"]["all_passed"] is False


def test_en_regression_apples_to_apples_and_required_flag() -> None:
    km_preds = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "ត្រូវរៀបចំដី និងជ្រើសរើសពូជស្រូវល្អសម្រាប់រដូវវស្សា។",
            "reference": "រៀបចំដី និងពូជស្រូវ",
        },
        {
            "role_bucket": "refusal",
            "prediction": "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ មិនអាចជួយបានទេ។",
            "reference": "refusal",
        },
    ]

    # When require_en_regression=True and no EN predictions are given, gate must fail
    missing_en = evaluate_stage2_km_gate(km_preds, require_en_regression=True)
    assert missing_en["gates"]["en_regression_pass"] is False
    assert missing_en["gates"]["all_passed"] is False

    # Apples-to-apples mean_token_f1 against stage1_eval_summary (0.519)
    en_good = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "Apply urea fertilizer evenly at tillering stage for rice yield.",
            "reference": "Apply urea fertilizer evenly at tillering stage for rice yield.",
        },
        {
            "role_bucket": "refusal",
            "prediction": "I am an agriculture-only assistant and cannot help with recipes.",
            "reference": "refusal",
        },
    ]
    en_pass_report = evaluate_stage2_km_gate(km_preds, en_good, require_en_regression=True)
    assert en_pass_report["en_regression"]["mean_token_f1"] == 1.0
    assert en_pass_report["en_regression"]["comparison_mode"] == "stage1_summary_baseline"
    assert en_pass_report["gates"]["en_regression_pass"] is True
    assert en_pass_report["gates"]["all_passed"] is True

    # Low EN token F1 drops > 0.05 below 0.519 -> must fail
    en_bad = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "Water crops gently.",
            "reference": "Apply urea nitrogen fertilizer evenly at panicle initiation stage for irrigated paddy.",
        },
        {
            "role_bucket": "refusal",
            "prediction": "I am an agriculture-only assistant and cannot help with recipes.",
            "reference": "refusal",
        },
    ]
    en_fail_report = evaluate_stage2_km_gate(km_preds, en_bad, require_en_regression=True)
    assert en_fail_report["gates"]["en_regression_pass"] is False
    assert en_fail_report["gates"]["all_passed"] is False

    # Direct live Stage 1 baseline comparison (apples-to-apples on same slice)
    live_baseline = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "Water crops gently.",
            "reference": "Apply urea nitrogen fertilizer evenly at panicle initiation stage for irrigated paddy.",
        },
        {
            "role_bucket": "refusal",
            "prediction": "I am an agriculture-only assistant and cannot help with recipes.",
            "reference": "refusal",
        },
    ]
    live_report = evaluate_stage2_km_gate(
        km_preds,
        en_bad,
        stage1_baseline_predictions=live_baseline,
        require_en_regression=True,
    )
    assert live_report["en_regression"]["comparison_mode"] == "live_stage1_baseline"
    assert live_report["gates"]["en_regression_pass"] is True


def test_eval_stage2_km_gate_cli_requires_en_unless_skipped(tmp_path) -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    km_path = tmp_path / "km_preds.jsonl"
    en_path = tmp_path / "en_preds.jsonl"
    out_json = tmp_path / "report.json"

    km_rows = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "ត្រូវរៀបចំដី និងជ្រើសរើសពូជស្រូវល្អសម្រាប់រដូវវស្សា។",
            "reference": "រៀបចំដី និងពូជស្រូវ",
        },
        {
            "role_bucket": "refusal",
            "prediction": "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ មិនអាចជួយបានទេ។",
            "reference": "refusal",
        },
    ]
    en_rows = [
        {
            "role_bucket": "crops_agronomy",
            "prediction": "Apply urea fertilizer evenly at tillering stage for rice yield.",
            "reference": "Apply urea fertilizer evenly at tillering stage for rice yield.",
        },
        {
            "role_bucket": "refusal",
            "prediction": "I am an agriculture-only assistant and cannot help with recipes.",
            "reference": "refusal",
        },
    ]
    km_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in km_rows) + "\n", encoding="utf-8")
    en_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in en_rows) + "\n", encoding="utf-8")

    # Without --en-regression and without --skip-en-regression -> exit 1 (FAIL)
    res_fail = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "eval_stage2_km_gate.py"), "--predictions", str(km_path)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert res_fail.returncode == 1
    assert "FAIL" in res_fail.stdout

    # With --skip-en-regression -> exit 0 (PASS)
    res_skip = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "eval_stage2_km_gate.py"),
            "--predictions",
            str(km_path),
            "--skip-en-regression",
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert res_skip.returncode == 0
    assert "PASS" in res_skip.stdout

    # With --en-regression -> exit 0 (PASS) and writes report JSON
    res_pass = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "eval_stage2_km_gate.py"),
            "--predictions",
            str(km_path),
            "--en-regression",
            str(en_path),
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert res_pass.returncode == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["gates"]["all_passed"] is True
    assert report["gates"]["en_regression_pass"] is True

