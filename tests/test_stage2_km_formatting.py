"""Unit tests for shared Stage 2 Khmer Gemma-2 system-prompt folding."""

from __future__ import annotations

import pytest

from stage1.schema import AGRI_SYSTEM_PROMPT
from stage2_km.formatting import fold_system_into_first_user, prepare_conv_for_template
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM


def test_fold_km_and_en_replay_system_prompts_identically() -> None:
    km_msgs = [
        {"role": "system", "content": AGRI_SYSTEM_PROMPT_KM},
        {"role": "user", "content": "តើត្រូវដាំស្រូវដូចម្តេច?"},
        {"role": "assistant", "content": "ភ្ជួររាស់ដីឱ្យស្មើ។"},
    ]
    en_msgs = [
        {"role": "system", "content": AGRI_SYSTEM_PROMPT},
        {"role": "user", "content": "How should I prepare rice paddy soil?"},
        {"role": "assistant", "content": "Plow and level the field before transplanting."},
    ]

    km_folded = fold_system_into_first_user(km_msgs)
    en_folded = fold_system_into_first_user(en_msgs)

    assert [m["role"] for m in km_folded] == ["user", "assistant"]
    assert km_folded[0]["content"] == f"{AGRI_SYSTEM_PROMPT_KM}\n\nតើត្រូវដាំស្រូវដូចម្តេច?"
    assert km_folded[1]["content"] == "ភ្ជួររាស់ដីឱ្យស្មើ។"

    assert [m["role"] for m in en_folded] == ["user", "assistant"]
    assert en_folded[0]["content"] == f"{AGRI_SYSTEM_PROMPT}\n\nHow should I prepare rice paddy soil?"
    assert en_folded[1]["content"] == "Plow and level the field before transplanting."


def test_fold_preserves_multi_turn_and_folds_system_only_once() -> None:
    msgs = [
        {"role": "system", "content": "System instruction"},
        {"role": "user", "content": "Turn 1 user"},
        {"role": "assistant", "content": "Turn 1 assistant"},
        {"role": "user", "content": "Turn 2 user"},
        {"role": "assistant", "content": "Turn 2 assistant"},
    ]
    folded = prepare_conv_for_template(msgs)
    assert [m["role"] for m in folded] == ["user", "assistant", "user", "assistant"]
    assert folded[0]["content"] == "System instruction\n\nTurn 1 user"
    assert folded[2]["content"] == "Turn 2 user"


def test_prepare_conv_for_generation_strips_trailing_assistant() -> None:
    msgs = [
        {"role": "system", "content": AGRI_SYSTEM_PROMPT_KM},
        {"role": "user", "content": "សំណួរទី១"},
        {"role": "assistant", "content": "ចម្លើយទី១"},
        {"role": "user", "content": "សំណួរទី២"},
        {"role": "assistant", "content": "ចម្លើយទី២"},
    ]
    gen_conv = prepare_conv_for_template(msgs, for_generation=True)
    assert [m["role"] for m in gen_conv] == ["user", "assistant", "user"]
    assert gen_conv[0]["content"] == f"{AGRI_SYSTEM_PROMPT_KM}\n\nសំណួរទី១"
    assert gen_conv[-1]["content"] == "សំណួរទី២"


def test_empty_or_missing_system_prompt_and_default_fallback() -> None:
    no_sys = [
        {"role": "user", "content": "តើត្រូវដាក់ជីអ្វី?"},
        {"role": "assistant", "content": "ដាក់ជីកំប៉ុស។"},
    ]
    assert fold_system_into_first_user(no_sys) == no_sys

    empty_sys = [
        {"role": "system", "content": "   "},
        {"role": "user", "content": "តើត្រូវដាក់ជីអ្វី?"},
    ]
    assert fold_system_into_first_user(empty_sys) == [
        {"role": "user", "content": "តើត្រូវដាក់ជីអ្វី?"}
    ]

    with_default = prepare_conv_for_template(
        empty_sys,
        for_generation=True,
        default_system_prompt=AGRI_SYSTEM_PROMPT_KM,
    )
    assert with_default == [
        {"role": "user", "content": f"{AGRI_SYSTEM_PROMPT_KM}\n\nតើត្រូវដាក់ជីអ្វី?"}
    ]


def test_unsupported_role_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported role"):
        fold_system_into_first_user([{"role": "tool", "content": "bad"}])
