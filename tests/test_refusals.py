"""Unit tests for Stage 1 offline agriculture-only refusal generator."""

import json
from pathlib import Path

from stage1.refusals import (
    GENERAL_REFUSAL_TEMPLATES,
    RECIPE_REFUSAL_TEMPLATES,
    generate_dolly_refusals,
    generate_recipe_refusals,
    generate_safety_boundary_records,
    is_dolly_safe_to_refuse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_template_variety() -> None:
    assert len(GENERAL_REFUSAL_TEMPLATES) >= 25
    assert len(set(GENERAL_REFUSAL_TEMPLATES)) == len(GENERAL_REFUSAL_TEMPLATES)
    assert len(RECIPE_REFUSAL_TEMPLATES) >= 10


def test_dolly_filter_protects_agri_animal_fish_and_drops_closed_qa() -> None:
    # closed_qa dropped
    assert not is_dolly_safe_to_refuse(
        {"instruction": "When did Virgin Australia start operating?", "context": "Some text", "category": "closed_qa"}
    )
    # fish & camel prompts MUST NOT be refused
    assert not is_dolly_safe_to_refuse(
        {"instruction": "Which is a species of fish? Tope or Rope", "context": "", "category": "classification"}
    )
    assert not is_dolly_safe_to_refuse(
        {"instruction": "Why can camels survive for long without water?", "context": "", "category": "open_qa"}
    )
    assert not is_dolly_safe_to_refuse(
        {"instruction": "How does drought affect soil moisture?", "context": "", "category": "open_qa"}
    )
    # pure non-agri open_qa is safe to refuse
    assert is_dolly_safe_to_refuse(
        {
            "instruction": "Alice's parents have three daughters: Amy, Jessy, and what’s the name of the third daughter?",
            "context": "",
            "category": "open_qa",
        }
    )


def test_offline_dolly_and_recipe_previews() -> None:
    dolly_prev = json.loads(
        (REPO_ROOT / "data/previews/stage1/databricks__databricks-dolly-15k.json").read_text(encoding="utf-8")
    )
    dolly_recs = generate_dolly_refusals(dolly_prev["sample_rows"])
    # In the 5 preview rows: 2 are closed_qa, 1 mentions fish, 1 mentions camels -> only Alice riddle survives
    assert len(dolly_recs) == 1
    assert "Alice" in dolly_recs[0].user_prompt
    assert dolly_recs[0].role_bucket == "refusal"

    recipe_prev = json.loads(
        (REPO_ROOT / "data/previews/stage1/rodriguescarson__adaption-cooking-free-seed.json").read_text(encoding="utf-8")
    )
    recipe_recs = generate_recipe_refusals(recipe_prev["sample_rows"])
    assert len(recipe_recs) == 5
    for rec in recipe_recs:
        assert rec.role_bucket == "refusal"
        assert rec.assistant_response in RECIPE_REFUSAL_TEMPLATES


def test_safety_boundary_records() -> None:
    import yaml

    recs = generate_safety_boundary_records()
    assert len(recs) == 240
    assert len({r.user_prompt for r in recs}) == 240
    btypes = {r.meta["refusal_type"] for r in recs}
    assert btypes == {"live_price_boundary", "chemical_safety_boundary"}
    for r in recs:
        assert r.role_bucket == "refusal"

    mix = yaml.safe_load((REPO_ROOT / "configs/stage1_mix.yaml").read_text(encoding="utf-8"))
    assert mix["profiles"]["full"]["caps"]["stage1/safety_boundary_templates"]["max_rows"] == 240
    assert mix["profiles"]["fast"]["caps"]["stage1/safety_boundary_templates"]["max_rows"] == 120
