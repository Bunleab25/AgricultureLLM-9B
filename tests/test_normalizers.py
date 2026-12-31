"""Offline unit tests for Stage 1 cleaners and all 21 positive dataset normalizers."""

import json
from pathlib import Path

from stage1.cleaners import (
    format_negotiation_prose,
    is_clean_english,
    is_yuvraj_frontmatter,
    parse_twiza_conversations,
    strip_thinking_tags,
    strip_yezir4_wrappers,
)
from stage1.normalizers import (
    NORMALIZER_REGISTRY,
    POSITIVE_DATASETS,
    normalize_dataset_rows,
    normalize_row,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEWS_DIR = REPO_ROOT / "data" / "previews" / "stage1"


def test_all_21_positive_datasets_registered() -> None:
    catalog = json.loads((REPO_ROOT / "data" / "catalogs" / "stage1_catalog.json").read_text(encoding="utf-8"))
    pos_ids = [d["id"] for d in catalog["datasets"] if d["role"] == "positive_sft"]
    assert len(pos_ids) == 21
    assert set(pos_ids) == set(NORMALIZER_REGISTRY.keys())
    assert set(pos_ids) == set(POSITIVE_DATASETS)


def test_offline_all_21_previews_normalize_cleanly() -> None:
    catalog = json.loads((REPO_ROOT / "data" / "catalogs" / "stage1_catalog.json").read_text(encoding="utf-8"))
    pos_entries = [d for d in catalog["datasets"] if d["role"] == "positive_sft"]

    for entry in pos_entries:
        ds_id = entry["id"]
        preview = json.loads((REPO_ROOT / entry["preview_file"]).read_text(encoding="utf-8"))
        rows = preview["sample_rows"]
        records = normalize_dataset_rows(ds_id, rows)

        # Yuvraj Irrigation first 5 preview rows are all front-matter metadata, so 0 is expected
        if ds_id == "YuvrajSingh9886/Agriculture-Irrigation-QA-Pairs-Dataset":
            assert len(records) == 0
            continue

        assert len(records) >= 1, f"{ds_id} produced 0 records from previews"
        for rec in records:
            assert rec.source == ds_id
            assert rec.messages[0]["role"] == "system"
            assert rec.messages[1]["role"] == "user"
            assert rec.messages[2]["role"] == "assistant"
            assert is_clean_english(rec.user_prompt)
            assert is_clean_english(rec.assistant_response)
            assert "<thinking>" not in rec.assistant_response.lower()
            assert "<think>" not in rec.assistant_response.lower()
            assert "<|begin_of_text|>" not in rec.user_prompt


def test_trap1_mahesh_uses_input_and_response() -> None:
    recs = normalize_row(
        "Mahesh2841/Agriculture",
        {
            "instruction": "Answer the following question",
            "input": "How can I prevent erosion on my farmland?",
            "response": "Use contour plowing, terracing, and cover crops.",
        },
    )
    assert len(recs) == 1
    assert recs[0].user_prompt == "How can I prevent erosion on my farmland?"
    assert "contour plowing" in recs[0].assistant_response


def test_trap2_ghana_max_one_per_clip() -> None:
    rows = [
        {
            "question": "Why space cocoa trees 10x10 feet?",
            "answer": "Proper spacing gives sunlight and airflow.",
            "category": "Field Setup",
            "file_name": "clip_001.wav",
            "source_text": "Same clip transcript.",
        },
        {
            "question": "What is pegging?",
            "answer": "Marking planting spots with sticks.",
            "category": "Field Setup",
            "file_name": "clip_001.wav",
            "source_text": "Same clip transcript.",
        },
        {
            "question": "Why plant plantains next to cocoa?",
            "answer": "They provide shade for young cocoa seedlings.",
            "category": "Shade",
            "file_name": "clip_002.wav",
            "source_text": "Second clip transcript.",
        },
    ]
    recs = normalize_dataset_rows("ghananlpcommunity/ghana-farmer-qa", rows)
    assert len(recs) == 2
    assert recs[0].meta["clip_dedup_key"] == "clip_001.wav"
    assert recs[1].meta["clip_dedup_key"] == "clip_002.wav"


def test_trap4_negotiation_dict_to_prose() -> None:
    res = format_negotiation_prose(
        "Crop: Peas (Matar), State: Jharkhand, Mandi Price: ₹56.4/kg, Trader Offer: ₹53.5/kg, Quantity: 11300 kg, Trend: rising, Urgency: medium",
        {"recommended_price": "₹55.5–57.8/kg", "reason": "Prices are rising so hold firm."},
    )
    assert res is not None
    q, a = res
    assert "Peas (Matar)" in q
    assert "{" not in a and "}" not in a
    assert "₹55.5–57.8/kg" in a


def test_trap5_yuvraj_frontmatter_filtered() -> None:
    assert is_yuvraj_frontmatter("What is the title of the document?", "Water Management Technologies")
    assert is_yuvraj_frontmatter("Who is the first author listed for the document?", "R.S. Chhillar")
    assert not is_yuvraj_frontmatter(
        "What is the root feed recommendation for managing tree diseases?",
        "Root feed with tridomorph 75% EC 2ml in 100ml water.",
    )


def test_trap6_wrappers_thinking_twiza_kisanvaani_and_english() -> None:
    # yeziR4 KisanVaani excluded
    assert (
        normalize_row(
            "yeziR4/adaption-agri-qa-with-evidence-boundaries",
            {
                "prompt": "Answer this agricultural question directly, then state the evidence boundary. Question: What maize variety is drought resistant?",
                "completion": "Answer: DroughtGard.",
                "source": "KisanVaani/agriculture-qa-english-only",
            },
        )
        == []
    )
    # yeziR4 wrapper stripped
    p, a = strip_yezir4_wrappers(
        "Give the best evidence-based next step, then state the evidence boundary. Scenario: Cassava wilts in the afternoon.",
        "Answer: Check root-zone soil moisture first.",
    )
    assert p == "Cassava wilts in the afternoon."
    assert a == "Check root-zone soil moisture first."

    # Solshine thinking tag stripped
    assert strip_thinking_tags("<thinking>internal chain</thinking>\nUse swales on contour.") == "Use swales on contour."

    # Twiza stringified conversations parsed
    pairs = parse_twiza_conversations(
        "[{'from': 'user', 'value': 'Best layer breed?'}, {'from': 'assistant', 'value': 'Leghorn and ISA Brown.'}]"
    )
    assert pairs == [("Best layer breed?", "Leghorn and ISA Brown.")]

    # Strict English script filter
    assert is_clean_english("Apply compost before sowing wheat.")
    assert not is_clean_english("गेहूं की बुवाई से पहले खाद डालें।")
    assert not is_clean_english("مين اللي صنعك؟")
    assert not is_clean_english("សួស្តី កសិករ")


def test_regression_yezir4_task_type_and_literal_none_fallback() -> None:
    # task_type=None (IFEval contamination) must be dropped
    assert (
        normalize_row(
            "yeziR4/adaption-agri-qa-with-evidence-boundaries",
            {
                "prompt": "Write a poem about space.",
                "completion": "Stars shine bright.",
                "task_type": None,
                "source": "IFEval",
            },
        )
        == []
    )
    # concise_agronomy_qa must be dropped
    assert (
        normalize_row(
            "yeziR4/adaption-agri-qa-with-evidence-boundaries",
            {
                "prompt": "What maize variety is drought resistant?",
                "completion": "DroughtGard.",
                "task_type": "concise_agronomy_qa",
                "source": "other",
            },
        )
        == []
    )
    # Allowed task_type with literal string "None" in enhanced_* falls back to prompt/completion
    recs = normalize_row(
        "yeziR4/adaption-agri-qa-with-evidence-boundaries",
        {
            "prompt": "Give the best evidence-based next step, then state the evidence boundary. Scenario: Rice paddy shows standing water.",
            "completion": "Answer: Hold irrigation and inspect root-zone drainage.",
            "enhanced_prompt": "None",
            "enhanced_completion": "None",
            "task_type": "evidence_grounded_irrigation_qa",
            "source": "Original",
        },
    )
    assert len(recs) == 1
    assert recs[0].user_prompt == "Rice paddy shows standing water."
    assert recs[0].assistant_response == "Hold irrigation and inspect root-zone drainage."


def test_regression_case_insensitive_redacted_and_reflection_output_tags() -> None:
    assert (
        normalize_row(
            "45acp/agronomy",
            {"question": "Best hay in [redacted]?", "answer": "Use alfalfa hay."},
        )
        == []
    )
    assert (
        normalize_row(
            "45acp/agronomy",
            {"question": "Best hay for goats?", "answer": "In [Redacted], use alfalfa hay."},
        )
        == []
    )
    cleaned = strip_thinking_tags(
        "**<thinking>**internal step**</thinking>**\n"
        "<reflection>double check</reflection>\n"
        "**<output>**Apply mulch around young trees.**</output>**"
    )
    assert cleaned == "Apply mulch around young trees."
