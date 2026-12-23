"""Khmer Unicode normalization and script-purity validators for Stage 2."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from stage1.cleaners import clean_whitespace, strip_thinking_tags

_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")
_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_OTHER_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u052F"  # Cyrillic
    r"\u0590-\u06FF"  # Hebrew & Arabic
    r"\u0750-\u077F"  # Arabic Supplement
    r"\u0900-\u0D7F"  # Indic scripts
    r"\u0E80-\u0EFF"  # Lao
    r"\u1000-\u109F"  # Myanmar
    r"\u3040-\u30FF"  # Hiragana & Katakana
    r"\u3400-\u4DBF"  # CJK Extension A
    r"\u4E00-\u9FFF"  # CJK Unified Ideographs
    r"\uAC00-\uD7AF]"  # Hangul
)
_MULTI_ZWSP_RE = re.compile(r"\u200b{2,}")
_KHMER_DIGIT_TRANS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def normalize_khmer_text(text: Any) -> str:
    """Normalize Khmer text: strip thinking tags, NFC, collapse ZWSP/BOM, clean whitespace."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    cleaned = strip_thinking_tags(text)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = cleaned.replace("\ufeff", "")
    cleaned = _MULTI_ZWSP_RE.sub("\u200b", cleaned)
    # Remove stray ZWNJ/ZWJ not adjacent to Khmer coeng (\u17d2)
    cleaned = re.sub(r"(?<!\u17d2)[\u200c\u200d](?!\u17d2)", "", cleaned)
    return clean_whitespace(cleaned)


def khmer_digits_to_arabic(text: str) -> str:
    """Convert Khmer numerals (០-៩) to ASCII digits (0-9)."""
    return (text or "").translate(_KHMER_DIGIT_TRANS)


def has_thai_leakage(text: str) -> bool:
    """Return True if text contains any Thai script characters."""
    return bool(_THAI_CHAR_RE.search(text or ""))


def khmer_script_stats(text: str) -> dict[str, Any]:
    """Compute character-level script distribution stats for Khmer purity checks."""
    norm = normalize_khmer_text(text)
    khmer_matches = _KHMER_CHAR_RE.findall(norm)
    thai_matches = _THAI_CHAR_RE.findall(norm)
    foreign_matches = _OTHER_FOREIGN_SCRIPT_RE.findall(norm)
    latin_matches = _LATIN_CHAR_RE.findall(norm)

    khmer_chars = len(khmer_matches)
    thai_chars = len(thai_matches)
    other_foreign_chars = len(foreign_matches)
    latin_chars = len(latin_matches)
    denom = max(1, khmer_chars + latin_chars + thai_chars + other_foreign_chars)

    return {
        "khmer_chars": khmer_chars,
        "thai_chars": thai_chars,
        "other_foreign_chars": other_foreign_chars,
        "latin_chars": latin_chars,
        "khmer_ratio": khmer_chars / denom,
        "unique_khmer_chars": len(set(khmer_matches)),
    }


def is_clean_khmer(
    text: str,
    *,
    min_khmer_chars: int = 8,
    min_khmer_ratio: float = 0.55,
    allow_thai: bool = False,
) -> bool:
    """Return True if text is clean Khmer without Thai or other foreign-script leakage."""
    stats = khmer_script_stats(text)
    if stats["khmer_chars"] < min_khmer_chars:
        return False
    if stats["khmer_ratio"] < min_khmer_ratio:
        return False
    if not allow_thai and stats["thai_chars"] > 0:
        return False
    if stats["other_foreign_chars"] > 0:
        return False
    return True
