"""Unit tests for Khmer Unicode normalization and script-purity validators."""

from __future__ import annotations

from stage2_km.cleaners import (
    has_thai_leakage,
    is_clean_khmer,
    khmer_digits_to_arabic,
    khmer_script_stats,
    normalize_khmer_text,
)


def test_normalize_khmer_collapses_zwsp_and_bom() -> None:
    raw = "\ufeffដាំ\u200b\u200b\u200bស្រូវ   ៥០ គ.ក/ហិកតា"
    cleaned = normalize_khmer_text(raw)
    assert "\ufeff" not in cleaned
    assert "\u200b\u200b" not in cleaned
    assert "  " not in cleaned


def test_khmer_digits_to_arabic() -> None:
    assert (
        khmer_digits_to_arabic("ទិន្នផល ៤.៥ តោន និង ១២០ គ.ក")
        == "ទិន្នផល 4.5 តោន និង 120 គ.ក"
    )


def test_is_clean_khmer_allows_agronomy_units_and_rejects_thai_bleed() -> None:
    good = "ប្រើជី NPK 15-15-15 ចំនួន 50 kg/ha និងពិនិត្យ pH ដី។"
    assert is_clean_khmer(good) is True
    assert has_thai_leakage(good) is False

    thai_bleed = "ប្រើជីធម្មជាតិសម្រាប់ដាំស្រូវในนาข้าว"
    assert has_thai_leakage(thai_bleed) is True
    assert is_clean_khmer(thai_bleed) is False

    stats = khmer_script_stats(thai_bleed)
    assert stats["thai_chars"] == 8
    assert stats["khmer_chars"] > 10


def test_is_clean_khmer_rejects_english_or_cjk() -> None:
    assert is_clean_khmer("Apply 50 kg/ha of urea fertilizer.") is False
    assert is_clean_khmer("ដាំស្រូវ 水稻 នៅកម្ពុជា") is False
