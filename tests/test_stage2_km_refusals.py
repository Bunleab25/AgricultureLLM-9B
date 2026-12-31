"""Unit tests for Stage 2 Khmer offline refusal and safety-boundary generator."""

from __future__ import annotations

import json
from pathlib import Path

from stage2_km.cleaners import is_clean_khmer
from stage2_km.refusals import (
    KHMER_GENERAL_REFUSAL_TEMPLATES,
    KHMER_RECIPE_REFUSAL_TEMPLATES,
    generate_khmer_food_refusals,
    generate_khmer_general_refusals,
    generate_khmer_safety_boundary_records,
    is_protected_khmer_agri_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_khmer_agri_keyword_guard_protects_farming_prompts() -> None:
    assert is_protected_khmer_agri_prompt("តើត្រូវដាំស្រូវ និងដាក់ជីធម្មជាតិដូចម្តេច?") is True
    assert is_protected_khmer_agri_prompt("តើត្រូវចិញ្ចឹមត្រីអណ្ដែងក្នុងស្រះយ៉ាងណា?") is True
    assert is_protected_khmer_agri_prompt("តើដាំប៉េងប៉ោះលើដីខ្សាច់ត្រូវដាក់ជីអ្វី?") is True
    assert is_protected_khmer_agri_prompt("តើត្រូវសរសេរកូដ Python យ៉ាងដូចម្តេច?") is False
    assert is_protected_khmer_agri_prompt("តើរាជធានីនៃប្រទេសបារាំងឈ្មោះអ្វី?") is False


def test_alpaca_nan_input_stripped_and_en_medical_guard() -> None:
    alpaca_rows = [
        {"instruction": "តើរាជធានីនៃប្រទេសជប៉ុនឈ្មោះអ្វី?", "input": "nan"},
        {"instruction": "តើសរសេរអ៊ីមែលផ្លូវការយ៉ាងណា?", "input": "None"},
    ]
    recs = generate_khmer_general_refusals(alpaca_rows, source="saillab/alpaca-khmer-cleaned")
    assert len(recs) == 2
    assert all("nan" not in r.user_prompt.lower() and "none" not in r.user_prompt.lower() for r in recs)

    med_agri_row = [{"question_km": "តើជំងឺនេះព្យាបាលយ៉ាងណា?", "question_en": "How to treat Newcastle disease in chickens?"}]
    assert generate_khmer_general_refusals(med_agri_row, source="khopilot/khmer-medical-qa", category="medical") == []


def test_food_and_general_refusals_from_previews() -> None:
    assert len(KHMER_GENERAL_REFUSAL_TEMPLATES) >= 20
    assert len(KHMER_RECIPE_REFUSAL_TEMPLATES) >= 10
    food_rows = json.loads(
        (REPO_ROOT / "data" / "previews" / "khmer" / "seyhachhorn__khmer-food-dataset.json").read_text(
            encoding="utf-8"
        )
    )["sample_rows"]
    recs = generate_khmer_food_refusals(food_rows, source="seyhachhorn/khmer-food-dataset")
    assert len(recs) >= 3
    for r in recs:
        assert r.role_bucket == "refusal"
        assert r.lang == "km"
        assert is_clean_khmer(r.assistant_response)

    mixed = [
        {"instruction": "តើត្រូវដាំដំឡូងមីដូចម្តេច?"},
        {"instruction": "តើសរសេរប្រវត្តិរូបសង្ខេបយ៉ាងណា?"},
    ]
    gen = generate_khmer_general_refusals(mixed, source="saillab/alpaca-khmer-cleaned")
    assert len(gen) == 1
    assert "ប្រវត្តិរូប" in gen[0].user_prompt


def test_khmer_safety_boundary_records_count_and_purity() -> None:
    recs = generate_khmer_safety_boundary_records()
    assert len(recs) >= 300
    assert all(
        r.role_bucket == "refusal" and r.lang == "km" and is_clean_khmer(r.assistant_response)
        for r in recs
    )


def test_food_refusals_protect_agricultural_and_postharvest_prompts() -> None:
    rows = [
        {"instruction": "តើត្រូវដាំប៉េងប៉ោះ និងដាក់ជីធម្មជាតិដូចម្តេច?"},
        {"instruction": "តើត្រូវប្រមូលផល និងសម្ងួតគ្រាប់ស្រូវក្រោយប្រមូលផលដូចម្តេច?"},
        {"instruction": "តើត្រូវរក្សាទុកបន្លែស្រស់ក្នុងឃ្លាំងយ៉ាងណា?"},
        {"instruction": "តើត្រូវចិញ្ចឹមមាន់ស្រែ និងចាក់វ៉ាក់សាំងសត្វដូចម្តេច?"},
        {"instruction": "សូមប្រាប់រូបមន្តធ្វើសម្លម្ជូរគ្រឿងសាច់គោឱ្យឆ្ងាញ់។"},
        {"instruction": "ឆាក្តៅសាច់គោធ្វើពីអ្វីខ្លះ?"},
    ]
    recs = generate_khmer_food_refusals(rows, source="seyhachhorn/khmer-food-dataset")
    prompts = [r.user_prompt for r in recs]
    assert len(recs) == 2
    assert any("សម្លម្ជូរគ្រឿង" in p for p in prompts)
    assert any("ឆាក្តៅសាច់គោ" in p for p in prompts)
    assert not any("ដាំប៉េងប៉ោះ" in p or "ប្រមូលផល" in p or "ឃ្លាំង" in p or "ចិញ្ចឹមមាន់" in p for p in prompts)

