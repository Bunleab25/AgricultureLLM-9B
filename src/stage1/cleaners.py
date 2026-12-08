"""Text cleaning, script filtering, and 6-trap dataset sanitizers for Stage 1."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

# Non-Latin Unicode blocks that indicate non-English leakage (Devanagari, Arabic,
# CJK, Hangul, Cyrillic, Khmer, Thai, Lao, Myanmar, Bengali, Tamil, Telugu, etc.)
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u052F"  # Cyrillic
    r"\u0590-\u06FF"  # Hebrew & Arabic
    r"\u0750-\u077F"  # Arabic Supplement
    r"\u0900-\u0D7F"  # Indic scripts (Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam)
    r"\u0E00-\u0EFF"  # Thai & Lao
    r"\u1000-\u109F"  # Myanmar
    r"\u1780-\u17FF"  # Khmer
    r"\u3040-\u30FF"  # Hiragana & Katakana
    r"\u3400-\u4DBF"  # CJK Extension A
    r"\u4E00-\u9FFF"  # CJK Unified Ideographs
    r"\uAC00-\uD7AF]"  # Hangul
)

_THINKING_BLOCK_RE = re.compile(
    r"(?:\*{1,2})?<(?:thinking|think|reflection)>(?:\*{1,2})?.*?(?:\*{1,2})?</(?:thinking|think|reflection)>(?:\*{1,2})?",
    flags=re.IGNORECASE | re.DOTALL,
)
_OUTPUT_TAG_RE = re.compile(
    r"(?:\*{1,2})?</?output>(?:\*{1,2})?",
    flags=re.IGNORECASE,
)
_LLAMA3_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# YuvrajSingh9886 PDF front-matter / metadata question patterns
_YUVRAJ_FRONTMATTER_RE = re.compile(
    r"(?:"
    r"\btitle of (?:the|this) document\b"
    r"|\bfirst author\b"
    r"|\bwho (?:is|are) the authors?\b"
    r"|\bwhich (?:institution|organization|university) published\b"
    r"|\bwhich program is mentioned in the document\b"
    r"|\bwhere is the indian agricultural research institute located\b"
    r"|\btable of contents\b"
    r"|\bpage number\b"
    r"|\bchapter (?:number|title)\b"
    r"|\bisbn\b"
    r"|\bcopyright\b"
    r"|\bpublished (?:in|by) (?:the )?(?:document|book|manual)\b"
    r"|\baddress of (?:the )?(?:publisher|institute|centre|center)\b"
    r"|\bpin ?code\b"
    r")",
    flags=re.IGNORECASE,
)

# yeziR4 synthetic prompt wrapper prefixes
_YEZIR4_PROMPT_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"Give the best evidence-based next step,\s*then state the evidence boundary\.\s*(?:Scenario:|Question:)?\s*"
    r"|Answer this agricultural question directly,\s*then state the evidence boundary\.\s*(?:Question:|Scenario:)?\s*"
    r"|Answer this question directly,\s*then state the evidence boundary\.\s*(?:Question:|Scenario:)?\s*"
    r")",
    flags=re.IGNORECASE,
)
_LEADING_ANSWER_LABEL_RE = re.compile(r"^\s*Answer:\s*", flags=re.IGNORECASE)

# Livestock keywords for prioritizing livestock/vet rows in mixed datasets
_LIVESTOCK_RE = re.compile(
    r"\b(?:"
    r"livestock|cattle|cow|cows|bull|calf|calves|heifer|dairy|milking|udder|mastitis|lactat\w*"
    r"|goat|goats|kid|kids|buck|doe|sheep|lamb|ewe|ram|wool|mutton|ruminant|rumen"
    r"|pig|pigs|piglet|sow|boar|swine|hog|pork|farrow\w*"
    r"|poultry|chicken|chickens|chick|chicks|hen|hens|rooster|broiler|layer|layers|coop|egg\s+production|duck|ducks|turkey|quail|geese"
    r"|rabbit|rabbits|hutch|buffalo|oxen|donkey|camel|pasture|forage|silage|hay|roughage|fodder"
    r"|veterinar\w*|vet\b|vaccin\w*|deworm\w*|anthrax|brucellosis|foot[- ]and[- ]mouth|newcastle|coccidiosis|trypanosom\w*|tick|ticks|mange|bloat|hoof"
    r"|beekeep\w*|apiculture|honeybee|beehive|hive"
    r")\b",
    flags=re.IGNORECASE,
)


def clean_whitespace(text: Any) -> str:
    """Normalize line endings and whitespace; return empty string for None/non-str."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def strip_thinking_tags(text: str) -> str:
    """Remove <thinking>/<think>/<reflection> blocks and unwrap <output> tags."""
    cleaned = _THINKING_BLOCK_RE.sub("", text)
    cleaned = _OUTPUT_TAG_RE.sub("", cleaned)
    return clean_whitespace(cleaned)


def strip_llama3_tokens(text: str) -> str:
    """Remove stray Llama-3 chat template special tokens."""
    return clean_whitespace(_LLAMA3_TOKEN_RE.sub("", text))


def is_clean_english(text: str, min_chars: int = 3) -> bool:
    """Return True if text is non-empty fluent Latin-script English without foreign scripts."""
    text = clean_whitespace(text)
    if len(text) < min_chars:
        return False
    if _NON_LATIN_SCRIPT_RE.search(text):
        return False

    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return False
    latin_ascii = sum(1 for ch in alpha_chars if ("a" <= ch.lower() <= "z") or ord(ch) < 256)
    if (latin_ascii / len(alpha_chars)) < 0.90:
        return False
    return True


def is_yuvraj_frontmatter(question: str, answer: str) -> bool:
    """Detect PDF front-matter, document-title, author, and publisher metadata Q&A."""
    q = clean_whitespace(question)
    a = clean_whitespace(answer)
    if _YUVRAJ_FRONTMATTER_RE.search(q):
        return True
    # Short bare postal codes or institutional addresses as answers
    if re.fullmatch(r"[A-Za-z\s]+-\d{6}\.?", a):
        return True
    return False


def strip_yezir4_wrappers(prompt: str, answer: str) -> tuple[str, str]:
    """Strip synthetic instruction wrapper prefixes from yeziR4 prompts and answers."""
    clean_p = clean_whitespace(_YEZIR4_PROMPT_PREFIX_RE.sub("", clean_whitespace(prompt)))
    clean_a = clean_whitespace(_LEADING_ANSWER_LABEL_RE.sub("", clean_whitespace(answer)))
    return clean_p, clean_a


def parse_twiza_conversations(raw_conv: Any) -> list[tuple[str, str]]:
    """Parse Twiza/chickenfarming conversations (list of dicts or stringified list)."""
    conv = raw_conv
    if isinstance(conv, str):
        s = conv.strip()
        try:
            conv = json.loads(s)
        except Exception:
            try:
                conv = ast.literal_eval(s)
            except Exception:
                return []
    if not isinstance(conv, list):
        return []

    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for turn in conv:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or "").strip().lower()
        val = clean_whitespace(turn.get("value") or turn.get("content") or "")
        if role in {"user", "human"}:
            pending_user = val
        elif role in {"assistant", "gpt", "bot"} and pending_user:
            pairs.append((pending_user, val))
            pending_user = None
    return pairs


def format_negotiation_prose(input_text: str, output_obj: Any) -> tuple[str, str] | None:
    """Convert StackOverflowed512 negotiation record (dict output) into natural English prose."""
    raw_in = clean_whitespace(input_text)
    if not raw_in:
        return None

    out_dict: dict[str, Any] | None = None
    if isinstance(output_obj, dict):
        out_dict = output_obj
    elif isinstance(output_obj, str):
        s = output_obj.strip()
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                out_dict = parsed
        except Exception:
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, dict):
                    out_dict = parsed
            except Exception:
                out_dict = None

    if not out_dict:
        return None

    rec_price = clean_whitespace(out_dict.get("recommended_price") or out_dict.get("counter_offer") or "")
    reason = clean_whitespace(out_dict.get("reason") or out_dict.get("reasoning") or "")
    if not rec_price and not reason:
        return None

    # Parse key-value fields from input for a natural farmer question
    fields: dict[str, str] = {}
    for part in raw_in.split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            fields[k.strip().lower()] = v.strip()

    if {"crop", "mandi price", "trader offer"}.issubset(fields):
        crop = fields["crop"]
        state = fields.get("state", "my region")
        mandi = fields["mandi price"]
        offer = fields["trader offer"]
        qty = fields.get("quantity", "my harvest lot")
        trend = fields.get("trend", "stable")
        urgency = fields.get("urgency", "medium")
        user_q = (
            f"I am selling {qty} of {crop} in {state}. The benchmark mandi price is {mandi}, "
            f"and a trader has offered {offer}. The local market trend is {trend} and my selling "
            f"urgency is {urgency}. How should I negotiate this offer?"
        )
    else:
        user_q = (
            f"Based on the following farm-gate sale details, what counter-offer strategy should I use?\n"
            f"{raw_in}"
        )

    prose_parts: list[str] = []
    if rec_price:
        prose_parts.append(f"Based on the market figures you shared, a reasonable target counter-offer range is {rec_price}.")
    if reason:
        prose_parts.append(reason)
    prose_parts.append(
        "Always verify current local market rates and buyer quality deductions before finalizing the sale."
    )
    return user_q, " ".join(prose_parts)


def is_livestock_related(text: str) -> bool:
    """Return True if text mentions livestock, poultry, dairy, veterinary, or beekeeping terms."""
    return bool(_LIVESTOCK_RE.search(text or ""))
