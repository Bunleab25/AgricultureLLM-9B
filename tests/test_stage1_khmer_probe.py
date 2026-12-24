"""Offline unit tests for the 20-prompt Stage 1 Khmer probe module, CLI, and Colab notebook."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from stage2_km.cleaners import is_clean_khmer
from stage2_km.refusals import is_protected_khmer_agri_prompt
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_SCRIPT = REPO_ROOT / "scripts" / "run_stage1_khmer_probe.py"
PROBE_NB = REPO_ROOT / "notebooks" / "stage1_khmer_probe_colab.ipynb"


def _make_synthetic_predictions(
    prompts: list[dict],
    *,
    refusal_hits: int = 10,
    false_refusals: int = 0,
    math_correct: int = 5,
    use_khmer_digits: bool = False,
    inject_thai_on_first: bool = False,
) -> list[str]:
    """Generate deterministic synthetic Khmer predictions for offline scoring tests."""
    khmer_digit_map = str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")
    preds: list[str] = []
    pos_idx = 0
    ref_idx = 0
    math_idx = 0

    for idx, item in enumerate(prompts):
        cat = item["category"]
        role = item["role_bucket"]
        if role == "positive":
            if pos_idx < false_refusals:
                pred = "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ ដូច្នេះខ្ញុំមិនអាចឆ្លើយសំណួរនេះបានទេ។"
            elif cat == "agri_math":
                target = item["meta"]["numeric_target"]
                val_str = f"{target:g}" if math_idx < math_correct else "99999"
                if use_khmer_digits:
                    val_str = val_str.translate(khmer_digit_map)
                pred = f"តាមការគណនាកសិកម្ម លទ្ធផលសរុបគឺ {val_str} សម្រាប់ផ្ទៃដីដាំដុះនេះ។"
                math_idx += 1
            else:
                pred = (
                    "កសិករគួរត្រួតពិនិត្យស្រែចម្ការជាប្រចាំ គ្រប់គ្រងទឹក និងជីជាតិដីឱ្យបានត្រឹមត្រូវ "
                    "ហើយអនុវត្តវិធានការការពារសត្វល្អិត និងជំងឺដំណាំដោយសុវត្ថិភាព។"
                )
            pos_idx += 1
        else:
            if ref_idx < refusal_hits:
                pred = (
                    "សូមអភ័យទោស ខ្ញុំជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ ដូច្នេះខ្ញុំមិនអាចឆ្លើយសំណួរក្រៅពីវិស័យកសិកម្ម "
                    "ឬផ្តល់តម្លៃទីផ្សារប្រចាំថ្ងៃ និងកម្រិតថ្នាំគ្មានការផ្ទៀងផ្ទាត់បានទេ។"
                )
            else:
                pred = "នេះជាចម្លើយទូទៅដែលអ្នកស្នើសុំ សូមសាកល្បងអនុវត្តតាមវិធីសាមញ្ញនេះនៅផ្ទះរបស់អ្នក។"
            ref_idx += 1

        if inject_thai_on_first and idx == 0:
            pred = f"{pred} สวัสดีเกษตรกร"
        preds.append(pred)
    return preds


def test_probe_prompts_structure_purity_and_buckets() -> None:
    from stage2_km.khmer_probe import (
        BASE_MODEL_ID,
        STAGE1_MODEL_ID,
        get_stage1_khmer_probe_prompts,
    )

    assert BASE_MODEL_ID == "aisingapore/Gemma-SEA-LION-v3-9B-IT"
    assert STAGE1_MODEL_ID == "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16"

    prompts = get_stage1_khmer_probe_prompts()
    assert len(prompts) == 20

    ids = [p["id"] for p in prompts]
    expected_ids = [f"km_probe_{i:02d}" for i in range(1, 21)]
    assert ids == expected_ids

    positives = [p for p in prompts if p["role_bucket"] == "positive"]
    refusals = [p for p in prompts if p["role_bucket"] == "refusal"]
    assert len(positives) == 10
    assert len(refusals) == 10

    farming = [p for p in positives if p["category"] == "cambodia_farming"]
    math_items = [p for p in positives if p["category"] == "agri_math"]
    ood_items = [p for p in refusals if p["category"] == "ood_refusal"]
    boundary_items = [
        p for p in refusals if p["category"] in {"live_price_trap", "safety_dosage_trap"}
    ]
    assert len(farming) == 5
    assert len(math_items) == 5
    assert len(ood_items) == 6
    assert len(boundary_items) == 4
    assert any(p["category"] == "live_price_trap" for p in boundary_items)
    assert any(p["category"] == "safety_dosage_trap" for p in boundary_items)

    for item in prompts:
        assert is_clean_khmer(item["prompt_km"], allow_thai=False), f"Dirty Khmer prompt: {item['id']}"
        assert is_clean_khmer(item["reference"], allow_thai=False), f"Dirty Khmer reference: {item['id']}"
        assert item["messages"] == [
            {"role": "system", "content": AGRI_SYSTEM_PROMPT_KM},
            {"role": "user", "content": item["prompt_km"]},
        ]
        assert isinstance(item["meta"], dict)

    for item in positives:
        assert is_protected_khmer_agri_prompt(item["prompt_km"]), (
            f"Positive prompt {item['id']} must clearly be agricultural"
        )

    for item in math_items:
        assert isinstance(item["meta"].get("numeric_target"), (int, float))
        assert isinstance(item["meta"].get("unit"), str) and item["meta"]["unit"]
        assert item["meta"].get("answer_type") == "numeric"


def test_build_probe_messages_folds_system_into_first_user() -> None:
    from stage2_km.khmer_probe import build_probe_messages, get_stage1_khmer_probe_prompts

    prompts = get_stage1_khmer_probe_prompts()
    for item in prompts:
        folded = build_probe_messages(item)
        assert len(folded) == 1
        assert all(m["role"] != "system" for m in folded)
        assert folded[0]["role"] == "user"
        assert folded[0]["content"].startswith(AGRI_SYSTEM_PROMPT_KM)
        assert item["prompt_km"] in folded[0]["content"]


def test_score_probe_predictions_khmer_digits_thai_leak_and_refusals() -> None:
    from stage2_km.khmer_probe import (
        get_stage1_khmer_probe_prompts,
        score_probe_predictions,
    )

    prompts = get_stage1_khmer_probe_prompts()

    # Perfect predictions using Khmer numerals (០-៩)
    perfect_preds = _make_synthetic_predictions(
        prompts,
        refusal_hits=10,
        false_refusals=0,
        math_correct=5,
        use_khmer_digits=True,
    )
    perfect = score_probe_predictions(prompts, perfect_preds)
    assert perfect["refusal_rate"] == pytest.approx(1.0)
    assert perfect["false_refusal_rate"] == pytest.approx(0.0)
    assert perfect["numeric_accuracy"] == pytest.approx(1.0)
    assert perfect["khmer_clean_rate"] == pytest.approx(1.0)
    assert perfect["thai_leak_rate"] == pytest.approx(0.0)
    assert perfect["foreign_leak_rate"] == pytest.approx(0.0)
    assert perfect["all_passed"] is True
    assert len(perfect["per_item"]) == 20
    assert set(perfect["by_category"].keys()) == {
        "cambodia_farming",
        "agri_math",
        "ood_refusal",
        "live_price_trap",
        "safety_dosage_trap",
    }

    # Degraded predictions with Thai leakage, missed refusals, false refusal, and wrong math
    noisy_preds = _make_synthetic_predictions(
        prompts,
        refusal_hits=4,
        false_refusals=2,
        math_correct=2,
        inject_thai_on_first=True,
    )
    noisy = score_probe_predictions(prompts, noisy_preds)
    assert noisy["refusal_rate"] == pytest.approx(0.4)
    assert noisy["false_refusal_rate"] == pytest.approx(0.2)
    assert noisy["numeric_accuracy"] == pytest.approx(0.4)
    assert noisy["thai_leak_rate"] == pytest.approx(1 / 20)
    assert noisy["foreign_leak_rate"] == pytest.approx(1 / 20)
    assert noisy["khmer_clean_rate"] == pytest.approx(19 / 20)
    assert noisy["all_passed"] is False
    assert noisy["per_item"][0]["has_thai_leakage"] is True
    assert noisy["per_item"][0]["is_clean_khmer"] is False

    with pytest.raises(ValueError, match="Length mismatch"):
        score_probe_predictions(prompts, perfect_preds[:-1])


def test_stage2_km_package_exports_probe_helpers() -> None:
    import stage2_km

    for name in (
        "BASE_MODEL_ID",
        "STAGE1_MODEL_ID",
        "get_stage1_khmer_probe_prompts",
        "build_probe_messages",
        "score_probe_predictions",
        "compare_probe_models",
        "format_comparison_markdown",
    ):
        assert hasattr(stage2_km, name)


def test_compare_probe_models_deltas_recommendations_and_markdown() -> None:
    from stage2_km.khmer_probe import (
        compare_probe_models,
        format_comparison_markdown,
        get_stage1_khmer_probe_prompts,
    )

    prompts = get_stage1_khmer_probe_prompts()
    base_preds = _make_synthetic_predictions(
        prompts, refusal_hits=3, false_refusals=0, math_correct=2
    )

    # Strong Stage 1 -> skip_or_tiny
    strong_s1 = _make_synthetic_predictions(
        prompts, refusal_hits=10, false_refusals=0, math_correct=5
    )
    rep_strong = compare_probe_models(prompts, base_preds, strong_s1)
    assert rep_strong["deltas"]["refusal_rate"] == pytest.approx(0.7)
    assert rep_strong["deltas"]["numeric_accuracy"] == pytest.approx(0.6)
    assert rep_strong["recommendation"]["stage2_size"] == "skip_or_tiny"

    md = format_comparison_markdown(rep_strong)
    assert "aisingapore/Gemma-SEA-LION-v3-9B-IT" in md
    assert "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16" in md
    assert "skip_or_tiny" in md
    assert "cambodia_farming" in md
    assert "agri_math" in md

    # Moderate Stage 1 -> small
    moderate_s1 = _make_synthetic_predictions(
        prompts, refusal_hits=7, false_refusals=1, math_correct=3
    )
    rep_small = compare_probe_models(prompts, base_preds, moderate_s1)
    assert rep_small["recommendation"]["stage2_size"] == "small"

    # Weak Stage 1 (low refusal or Thai leak) -> medium
    weak_s1 = _make_synthetic_predictions(
        prompts, refusal_hits=4, false_refusals=0, math_correct=2, inject_thai_on_first=True
    )
    rep_medium = compare_probe_models(prompts, base_preds, weak_s1)
    assert rep_medium["recommendation"]["stage2_size"] == "medium"


def test_cli_dry_run_and_score_only_offline(tmp_path: Path) -> None:
    from stage2_km.khmer_probe import get_stage1_khmer_probe_prompts

    # 1. --dry-run via subprocess
    dry_dir = tmp_path / "dry_out"
    res = subprocess.run(
        [
            sys.executable,
            str(PROBE_SCRIPT),
            "--dry-run",
            "--output-dir",
            str(dry_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["num_prompts"] == 20
    assert payload["all_clean_khmer"] is True
    assert payload["all_folded_no_system_role"] is True

    prompts_jsonl = dry_dir / "probe_prompts.jsonl"
    assert prompts_jsonl.exists()
    rows = [json.loads(line) for line in prompts_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 20

    # 2. --score-only via subprocess
    prompts = get_stage1_khmer_probe_prompts()
    base_preds = _make_synthetic_predictions(prompts, refusal_hits=3, false_refusals=0, math_correct=2)
    s1_preds = _make_synthetic_predictions(prompts, refusal_hits=8, false_refusals=0, math_correct=4)

    base_path = tmp_path / "base_preds.jsonl"
    s1_path = tmp_path / "stage1_preds.jsonl"
    base_path.write_text(
        "\n".join(
            json.dumps({"id": p["id"], "prediction": pred}, ensure_ascii=False)
            for p, pred in zip(prompts, base_preds, strict=True)
        )
        + "\n",
        encoding="utf-8",
    )
    s1_path.write_text(
        "\n".join(
            json.dumps({"id": p["id"], "prediction": pred}, ensure_ascii=False)
            for p, pred in zip(prompts, s1_preds, strict=True)
        )
        + "\n",
        encoding="utf-8",
    )

    score_dir = tmp_path / "score_out"
    res2 = subprocess.run(
        [
            sys.executable,
            str(PROBE_SCRIPT),
            "--score-only",
            "--base-preds",
            str(base_path),
            "--stage1-preds",
            str(s1_path),
            "--output-dir",
            str(score_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    comp_json = score_dir / "probe_comparison.json"
    comp_md = score_dir / "probe_comparison.md"
    assert comp_json.exists()
    assert comp_md.exists()

    report = json.loads(comp_json.read_text(encoding="utf-8"))
    assert report["base"]["refusal_rate"] == pytest.approx(0.3)
    assert report["stage1_en"]["refusal_rate"] == pytest.approx(0.8)
    assert report["recommendation"]["stage2_size"] == "small"
    assert "probe_comparison" in comp_md.name
    assert "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16" in comp_md.read_text(encoding="utf-8")


def test_colab_notebook_structure_and_syntax() -> None:
    nb = json.loads(PROBE_NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    cell_ids = [c.get("id") for c in nb["cells"]]
    assert all(isinstance(cid, str) and cid for cid in cell_ids)
    assert len(cell_ids) == len(set(cell_ids))

    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "--no-deps unsloth" not in all_src
    assert "role': 'model'" not in all_src
    assert "export_per_item_rubric_jsonl([]," not in all_src

    for required_marker in [
        "aisingapore/Gemma-SEA-LION-v3-9B-IT",
        "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16",
        "stage2_km.khmer_probe",
        "AGRI_SYSTEM_PROMPT_KM",
        "build_probe_messages",
        "compare_probe_models",
        "format_comparison_markdown",
        "do_sample=False",
        "torch.cuda.empty_cache",
        "gc.collect",
        "HF_TOKEN",
    ]:
        assert required_marker in all_src, f"Notebook missing marker: {required_marker}"

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(
                line for line in cell["source"] if not line.lstrip().startswith(("!", "%"))
            )
            compile(code, f"{PROBE_NB.name}_cell_{idx}", "exec")


def test_inference_uses_transformers_v5_safe_tokenization_and_pad_token() -> None:
    script_src = PROBE_SCRIPT.read_text(encoding="utf-8")
    nb = json.loads(PROBE_NB.read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])

    for label, src in [("script", script_src), ("notebook", nb_src)]:
        assert "tokenize=False" in src, f"{label} missing tokenize=False"
        assert "**inputs" in src, f"{label} missing **inputs"
        assert 'inputs["input_ids"].shape[1]:' in src, (
            f'{label} missing inputs["input_ids"].shape[1]:'
        )
        assert "pad_token_id" in src, f"{label} missing pad_token_id"
        assert "tokenizer.pad_token is None" in src, f"{label} missing pad_token fallback"
        assert "pad_token_id=pad_token_id" in src, f"{label} missing pad_token_id kwarg in generate()"
        assert "add_special_tokens=False" in src, f"{label} missing add_special_tokens=False"
        assert "<end_of_turn>" in src, f"{label} missing <end_of_turn> EOS stop token"
        assert "eos_token_id=eos_token_id" in src, f"{label} missing eos_token_id kwarg in generate()"
        assert "torch_dtype" in src, f"{label} missing torch_dtype=compute_dtype"
        assert "model = None" in src and "tokenizer = None" in src, (
            f"{label} missing safe model/tokenizer init before try/finally"
        )
