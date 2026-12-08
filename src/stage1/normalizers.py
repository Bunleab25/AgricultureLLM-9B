"""Per-dataset normalizers for all 21 positive Stage 1 agriculture datasets."""

from __future__ import annotations

import hashlib
from typing import Any, Callable

from stage1.cleaners import (
    clean_whitespace,
    format_negotiation_prose,
    is_clean_english,
    is_livestock_related,
    is_yuvraj_frontmatter,
    parse_twiza_conversations,
    strip_llama3_tokens,
    strip_thinking_tags,
    strip_yezir4_wrappers,
)
from stage1.schema import AGRI_SYSTEM_PROMPT, ChatMLRecord

DATASET_ROLE_BUCKET: dict[str, str] = {
    # 1. Crops, Agronomy & Quantitative Math
    "manifesta/verified-agronomy-17k": "crops_agronomy",
    "45acp/agronomy": "crops_agronomy",
    "flamiinngo/agronomy-qa-agriculture": "crops_agronomy",
    "Mahesh2841/Agriculture": "crops_agronomy",
    "DigiGreen/human_curated_qa_dataset": "crops_agronomy",
    # 2. Soil, Irrigation, Plant Diseases & Field Diagnostics
    "YuvrajSingh9886/Agriculture-Soil-QA-Pairs-Dataset": "soil_irrigation_disease",
    "YuvrajSingh9886/Agriculture-Irrigation-QA-Pairs-Dataset": "soil_irrigation_disease",
    "YuvrajSingh9886/Agriculture-Plan-Diseases-QA-Pairs-Dataset": "soil_irrigation_disease",
    "yeziR4/adaption-agri-qa-with-evidence-boundaries": "soil_irrigation_disease",
    # 3. Livestock, Poultry, Beekeeping & Vet Basics
    "morningstarxcdcode/adaption-agriculture-qa-farmerchat-ag-qa": "livestock_vet",
    "argilla/farming": "livestock_vet",
    "TheAIchemist13/beekeeping-llama3-hf": "livestock_vet",
    "Fatika01/nigeria-livestock-llm-benchmark": "livestock_vet",
    "Twiza/chickenfarming": "livestock_vet",
    # 4. Aquaculture & Fish Farming
    "KurmaAI/AQUA-Test-Dataset": "aquaculture",
    # 5. Agroforestry, Post-Harvest, Farm Tech & Agribusiness
    "ghananlpcommunity/ghana-farmer-qa": "agroforestry_postharvest_tech",
    "prathmeshadsod/postharvest": "agroforestry_postharvest_tech",
    "prathmeshadsod/HarvestOps": "agroforestry_postharvest_tech",
    "darthludious/adaption-precision-agriculture-qa-augmented": "agroforestry_postharvest_tech",
    "Solshine/Reflection-Tuning-Natural-Farming_Agricultural-Dataset": "agroforestry_postharvest_tech",
    "StackOverflowed512/indian-farmer-negotiation-data": "agroforestry_postharvest_tech",
}

DATASET_DOMAIN_SLUG: dict[str, str] = {
    "manifesta/verified-agronomy-17k": "agronomy_calculations",
    "45acp/agronomy": "general_agronomy",
    "flamiinngo/agronomy-qa-agriculture": "general_agronomy",
    "Mahesh2841/Agriculture": "general_agronomy",
    "DigiGreen/human_curated_qa_dataset": "general_agronomy",
    "YuvrajSingh9886/Agriculture-Soil-QA-Pairs-Dataset": "soil_science",
    "YuvrajSingh9886/Agriculture-Irrigation-QA-Pairs-Dataset": "irrigation_water",
    "YuvrajSingh9886/Agriculture-Plan-Diseases-QA-Pairs-Dataset": "plant_diseases_pests",
    "yeziR4/adaption-agri-qa-with-evidence-boundaries": "field_diagnostics",
    "morningstarxcdcode/adaption-agriculture-qa-farmerchat-ag-qa": "livestock_and_mixed_advisory",
    "argilla/farming": "general_farming_livestock",
    "TheAIchemist13/beekeeping-llama3-hf": "beekeeping_apiculture",
    "Fatika01/nigeria-livestock-llm-benchmark": "livestock_veterinary",
    "Twiza/chickenfarming": "poultry",
    "KurmaAI/AQUA-Test-Dataset": "aquaculture_fish_farming",
    "ghananlpcommunity/ghana-farmer-qa": "agroforestry_and_tree_crops",
    "prathmeshadsod/postharvest": "post_harvest_storage",
    "prathmeshadsod/HarvestOps": "post_harvest_storage",
    "darthludious/adaption-precision-agriculture-qa-augmented": "precision_ag_farm_tech",
    "Solshine/Reflection-Tuning-Natural-Farming_Agricultural-Dataset": "agroforestry_natural_farming",
    "StackOverflowed512/indian-farmer-negotiation-data": "agribusiness_markets",
}

POSITIVE_DATASETS = tuple(DATASET_ROLE_BUCKET.keys())


def _make_record(
    dataset_id: str,
    user_text: str,
    assistant_text: str,
    meta: dict[str, Any] | None = None,
) -> ChatMLRecord | None:
    u = clean_whitespace(user_text)
    a = clean_whitespace(assistant_text)
    if not is_clean_english(u) or not is_clean_english(a):
        return None
    if "[redacted]" in u.lower() or "[redacted]" in a.lower():
        return None
    return ChatMLRecord(
        messages=[
            {"role": "system", "content": AGRI_SYSTEM_PROMPT},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ],
        source=dataset_id,
        domain_bucket=DATASET_DOMAIN_SLUG[dataset_id],
        role_bucket=DATASET_ROLE_BUCKET[dataset_id],
        meta=meta or {},
    )


def _norm_manifesta(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    q = clean_whitespace(row.get("question"))
    sol = clean_whitespace(row.get("worked_solution") or row.get("answer"))
    ans = clean_whitespace(row.get("answer"))
    if not q or not sol:
        return []
    rec = _make_record(
        ds,
        q,
        sol,
        meta={
            "family": row.get("family") or "",
            "subtask": row.get("subtask") or "",
            "answer": ans,
            "answer_type": row.get("answer_type") or "",
        },
    )
    return [rec] if rec else []


def _norm_qa_pair(q_key: str, a_key: str) -> Callable[[dict[str, Any], str], list[ChatMLRecord]]:
    def _fn(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
        rec = _make_record(ds, row.get(q_key, ""), row.get(a_key, ""))
        return [rec] if rec else []

    return _fn


def _norm_mahesh(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    instr = clean_whitespace(row.get("instruction"))
    inp = clean_whitespace(row.get("input"))
    resp = clean_whitespace(row.get("response") or row.get("output"))
    if not resp:
        return []
    if inp and instr.lower() in {"answer the following question", "answer the question", ""}:
        q = inp
    elif inp and instr:
        q = f"{instr}\n{inp}"
    else:
        q = instr or inp
    rec = _make_record(ds, q, resp)
    return [rec] if rec else []


def _norm_yuvraj(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    q = clean_whitespace(row.get("QUESTION.question") or row.get("question"))
    a = clean_whitespace(row.get("ANSWER") or row.get("answer"))
    if not q or not a:
        return []
    if is_yuvraj_frontmatter(q, a):
        return []
    rec = _make_record(ds, q, a)
    return [rec] if rec else []


_YEZIR4_ALLOWED_TASK_TYPES = frozenset(
    {"field_diagnostic_reasoning", "evidence_grounded_irrigation_qa"}
)


def _clean_optional_field(value: Any) -> str:
    s = clean_whitespace(value)
    if s.lower() in {"none", "null", "n/a"}:
        return ""
    return s


def _norm_yezir4(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    if row.get("task_type") not in _YEZIR4_ALLOWED_TASK_TYPES:
        return []
    src = str(row.get("source") or "").lower()
    if "kisanvaani" in src:
        return []
    raw_p = _clean_optional_field(row.get("enhanced_prompt")) or _clean_optional_field(row.get("prompt"))
    raw_a = _clean_optional_field(row.get("enhanced_completion")) or _clean_optional_field(row.get("completion"))
    if not raw_p or not raw_a:
        return []
    p, a = strip_yezir4_wrappers(raw_p, raw_a)
    rec = _make_record(ds, p, a, meta={"task_type": row.get("task_type") or ""})
    return [rec] if rec else []


def _norm_morningstar(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    p = clean_whitespace(row.get("enhanced_prompt") or row.get("original_prompt"))
    a = clean_whitespace(row.get("enhanced_completion") or row.get("original_completion"))
    if not p or not a:
        return []
    a = strip_thinking_tags(a)
    orig_p = clean_whitespace(row.get("original_prompt"))
    livestock_flag = is_livestock_related(f"{orig_p} {p}")
    rec = _make_record(ds, p, a, meta={"is_livestock": livestock_flag})
    return [rec] if rec else []


def _norm_beekeeping(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    q = strip_llama3_tokens(clean_whitespace(row.get("instruction")))
    a = strip_llama3_tokens(clean_whitespace(row.get("output")))
    rec = _make_record(ds, q, a)
    return [rec] if rec else []


def _norm_fatika(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    q = clean_whitespace(row.get("Question")).lstrip("★ ").strip()
    a = clean_whitespace(row.get("Answer"))
    rec = _make_record(ds, q, a, meta={"category": row.get("Category") or ""})
    return [rec] if rec else []


def _norm_twiza(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    pairs = parse_twiza_conversations(row.get("conversations"))
    out: list[ChatMLRecord] = []
    for u, a in pairs:
        rec = _make_record(ds, u, a)
        if rec:
            out.append(rec)
    return out


def _norm_ghana(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    q = clean_whitespace(row.get("question"))
    a = clean_whitespace(row.get("answer"))
    file_name = clean_whitespace(row.get("file_name"))
    source_text = clean_whitespace(row.get("source_text"))
    clip_key = file_name or (
        hashlib.sha256(source_text.lower().encode("utf-8")).hexdigest()[:16]
        if source_text
        else ""
    )
    rec = _make_record(
        ds,
        q,
        a,
        meta={
            "category": row.get("category") or "",
            "clip_dedup_key": clip_key,
        },
    )
    return [rec] if rec else []


def _norm_postharvest(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    q = clean_whitespace(row.get("input"))
    a = clean_whitespace(row.get("output"))
    rec = _make_record(ds, q, a)
    return [rec] if rec else []


def _norm_darthludious(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    p = clean_whitespace(row.get("enhanced_prompt"))
    a = strip_thinking_tags(clean_whitespace(row.get("enhanced_completion")))
    if not p or not a or p.upper() == "N/A":
        return []
    rec = _make_record(ds, p, a)
    return [rec] if rec else []


def _norm_solshine(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    p = clean_whitespace(row.get("prompt"))
    a = strip_thinking_tags(clean_whitespace(row.get("response")))
    rec = _make_record(ds, p, a)
    return [rec] if rec else []


def _norm_negotiation(row: dict[str, Any], ds: str) -> list[ChatMLRecord]:
    formatted = format_negotiation_prose(row.get("input", ""), row.get("output"))
    if not formatted:
        return []
    q, a = formatted
    rec = _make_record(ds, q, a)
    return [rec] if rec else []


NORMALIZER_REGISTRY: dict[str, Callable[[dict[str, Any], str], list[ChatMLRecord]]] = {
    "manifesta/verified-agronomy-17k": _norm_manifesta,
    "45acp/agronomy": _norm_qa_pair("question", "answer"),
    "flamiinngo/agronomy-qa-agriculture": _norm_qa_pair("question", "answer"),
    "Mahesh2841/Agriculture": _norm_mahesh,
    "DigiGreen/human_curated_qa_dataset": _norm_qa_pair("question", "answer"),
    "YuvrajSingh9886/Agriculture-Soil-QA-Pairs-Dataset": _norm_yuvraj,
    "YuvrajSingh9886/Agriculture-Irrigation-QA-Pairs-Dataset": _norm_yuvraj,
    "YuvrajSingh9886/Agriculture-Plan-Diseases-QA-Pairs-Dataset": _norm_yuvraj,
    "yeziR4/adaption-agri-qa-with-evidence-boundaries": _norm_yezir4,
    "morningstarxcdcode/adaption-agriculture-qa-farmerchat-ag-qa": _norm_morningstar,
    "argilla/farming": _norm_qa_pair("instruction", "response"),
    "TheAIchemist13/beekeeping-llama3-hf": _norm_beekeeping,
    "Fatika01/nigeria-livestock-llm-benchmark": _norm_fatika,
    "Twiza/chickenfarming": _norm_twiza,
    "KurmaAI/AQUA-Test-Dataset": _norm_qa_pair("question", "response"),
    "ghananlpcommunity/ghana-farmer-qa": _norm_ghana,
    "prathmeshadsod/postharvest": _norm_postharvest,
    "prathmeshadsod/HarvestOps": _norm_postharvest,
    "darthludious/adaption-precision-agriculture-qa-augmented": _norm_darthludious,
    "Solshine/Reflection-Tuning-Natural-Farming_Agricultural-Dataset": _norm_solshine,
    "StackOverflowed512/indian-farmer-negotiation-data": _norm_negotiation,
}


def normalize_row(dataset_id: str, row: dict[str, Any]) -> list[ChatMLRecord]:
    """Normalize a single raw row from any of the 21 positive Stage 1 datasets."""
    if dataset_id not in NORMALIZER_REGISTRY:
        raise KeyError(f"No normalizer registered for dataset {dataset_id!r}")
    return NORMALIZER_REGISTRY[dataset_id](row, dataset_id)


def normalize_dataset_rows(dataset_id: str, rows: list[dict[str, Any]]) -> list[ChatMLRecord]:
    """Normalize an iterable of raw rows, enforcing clip-level dedup for ghana-farmer-qa."""
    out: list[ChatMLRecord] = []
    seen_clips: set[str] = set()
    for row in rows:
        recs = normalize_row(dataset_id, row)
        for rec in recs:
            if dataset_id == "ghananlpcommunity/ghana-farmer-qa":
                clip_key = rec.meta.get("clip_dedup_key")
                if clip_key:
                    if clip_key in seen_clips:
                        continue
                    seen_clips.add(clip_key)
            out.append(rec)
    return out
