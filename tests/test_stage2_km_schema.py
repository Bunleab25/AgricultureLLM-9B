"""Unit tests for Stage 2 Khmer ChatML schema and system prompt."""

from __future__ import annotations

import pytest

from stage1.schema import AGRI_SYSTEM_PROMPT
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM, ChatMLRecordKM, to_stage2_chatml_dict


def test_khmer_system_prompt_contains_core_boundaries() -> None:
    assert any("\u1780" <= ch <= "\u17ff" for ch in AGRI_SYSTEM_PROMPT_KM)
    assert "កសិកម្ម" in AGRI_SYSTEM_PROMPT_KM
    assert "តម្លៃ" in AGRI_SYSTEM_PROMPT_KM


def test_to_stage2_chatml_dict_selects_prompt_by_lang() -> None:
    km_rec = to_stage2_chatml_dict(
        "តើត្រូវដាំស្រូវដូចម្តេច?",
        "ត្រូវរៀបចំដី និងជ្រើសរើសពូជល្អ។",
        source="stage2/localized",
        domain_bucket="crops_agronomy",
        role_bucket="crops_agronomy",
        lang="km",
    )
    assert km_rec["lang"] == "km"
    assert km_rec["messages"][0]["content"] == AGRI_SYSTEM_PROMPT_KM

    en_rec = to_stage2_chatml_dict(
        "How do I calibrate a knapsack sprayer?",
        "Measure nozzle output over a known area.",
        source="stage1/replay",
        domain_bucket="crops_agronomy",
        role_bucket="crops_agronomy",
        lang="en",
    )
    assert en_rec["lang"] == "en"
    assert en_rec["messages"][0]["content"] == AGRI_SYSTEM_PROMPT


def test_invalid_lang_or_empty_turn_raises() -> None:
    with pytest.raises(ValueError, match="lang"):
        ChatMLRecordKM(
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
            source="test",
            domain_bucket="crops_agronomy",
            role_bucket="crops_agronomy",
            lang="th",
        )
