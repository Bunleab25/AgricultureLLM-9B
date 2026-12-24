"""Unit tests for Cambodia agri glossary and resumable EN-to-KM localizer."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.translate_stage1_to_km import localize_jsonl
from stage2_km.glossary import (
    CAMBODIA_AGRI_GLOSSARY,
    extract_ardb_commodities,
    format_glossary_hint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ardb_glossary_extraction_and_hint() -> None:
    commodities = extract_ardb_commodities(
        REPO_ROOT / "data" / "previews" / "khmer" / "Soxavin__ardb-sft-v5.json"
    )
    assert len(commodities) >= 20
    assert any("ត្រីរ៉ស់" in c for c in commodities)
    assert len(CAMBODIA_AGRI_GLOSSARY) >= 40
    hint = format_glossary_hint("How to prevent cassava mosaic disease and apply compost?")
    assert "ដំឡូងមី" in hint


def test_localize_jsonl_resumes_and_filters_low_cosine_or_thai_bleed(tmp_path: Path) -> None:
    src = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    rej = tmp_path / "rej.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Q1 rice"},
                {"role": "assistant", "content": "A1 rice"},
            ],
            "source": "s1",
            "domain_bucket": "crops_agronomy",
            "role_bucket": "crops_agronomy",
            "meta": {"source_id": "id1"},
        },
        {
            "messages": [
                {"role": "user", "content": "Q2 fish"},
                {"role": "assistant", "content": "A2 fish"},
            ],
            "source": "s1",
            "domain_bucket": "aquaculture",
            "role_bucket": "aquaculture",
            "meta": {"source_id": "id2"},
        },
        {
            "messages": [
                {"role": "user", "content": "Q3 soil"},
                {"role": "assistant", "content": "A3 soil"},
            ],
            "source": "s1",
            "domain_bucket": "soil_irrigation_disease",
            "role_bucket": "soil_irrigation_disease",
            "meta": {"source_id": "id3"},
        },
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    calls: list[str] = []

    def fake_translate(q: str, a: str, hint: str) -> tuple[str, str]:
        calls.append(q)
        if "Q1" in q:
            return ("តើត្រូវដាំស្រូវដូចម្តេច?", "ត្រូវរៀបចំដី និងជ្រើសរើសពូជស្រូវល្អ។")
        if "Q2" in q:
            return ("តើត្រូវចិញ្ចឹមត្រីដូចម្តេច?", "ពិនិត្យគុណភាពទឹកในบ่อเลี้ยงปลา")
        return ("តើត្រូវថែទាំដីដូចម្តេច?", "ដាក់ជីធម្មជាតិកំប៉ុសដើម្បីបង្កើនជីជាតិដី។")

    def fake_sim(en_txt: str, km_txt: str) -> float:
        return 0.60 if "Q3" in en_txt else 0.88

    stats1 = localize_jsonl(
        src, out, rej, translator_fn=fake_translate, similarity_fn=fake_sim, min_cosine=0.78
    )
    assert stats1["accepted"] == 1
    assert stats1["rejected_script"] == 1
    assert stats1["rejected_cosine"] == 1

    # Second run must resume and make 0 new translator calls
    calls.clear()
    stats2 = localize_jsonl(
        src, out, rej, translator_fn=fake_translate, similarity_fn=fake_sim, min_cosine=0.78
    )
    assert len(calls) == 0
    assert stats2["skipped_existing"] == 3


def test_localize_rejects_nan_cosine_and_retries_translator_errors_on_resume(tmp_path: Path) -> None:
    src = tmp_path / "in2.jsonl"
    out = tmp_path / "out2.jsonl"
    rej = tmp_path / "rej2.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "Q_err"}, {"role": "assistant", "content": "A_err"}], "source": "s1", "domain_bucket": "crops_agronomy", "role_bucket": "crops_agronomy", "meta": {"source_id": "err1"}},
        {"messages": [{"role": "user", "content": "Q_nan"}, {"role": "assistant", "content": "A_nan"}], "source": "s1", "domain_bucket": "crops_agronomy", "role_bucket": "crops_agronomy", "meta": {"source_id": "nan1"}},
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    fail_once = {"flag": True}

    def flaky_translate(q: str, a: str, hint: str) -> tuple[str, str]:
        if "Q_err" in q and fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("429 rate limit")
        return ("តើត្រូវដាំស្រូវដូចម្តេច?", "ត្រូវរៀបចំដី និងជ្រើសរើសពូជស្រូវល្អ។")

    def nan_sim(en_txt: str, km_txt: str) -> float:
        return float("nan") if "Q_nan" in en_txt else 0.90

    s1 = localize_jsonl(src, out, rej, translator_fn=flaky_translate, similarity_fn=nan_sim, min_cosine=0.78)
    assert s1["rejected_error"] == 1
    assert s1["rejected_cosine"] == 1
    assert s1["accepted"] == 0

    # Resume must retry transient translator_error (err1) but keep skipping rejected_cosine (nan1)
    s2 = localize_jsonl(src, out, rej, translator_fn=flaky_translate, similarity_fn=nan_sim, min_cosine=0.78)
    assert s2["accepted"] == 1
    assert s2["skipped_existing"] == 1
    accepted_row = json.loads(out.read_text(encoding="utf-8").strip())
    assert accepted_row["meta"]["bge_m3_verified"] is True


def test_localize_parallel_workers_and_skip_refusals(tmp_path: Path) -> None:
    src = tmp_path / "in3.jsonl"
    out = tmp_path / "out3.jsonl"
    rej = tmp_path / "rej3.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i}"}], "source": "s1", "domain_bucket": "crops_agronomy", "role_bucket": "crops_agronomy", "meta": {"source_id": f"p{i}"}}
        for i in range(6)
    ] + [
        {"messages": [{"role": "user", "content": "Non agri"}, {"role": "assistant", "content": "Refuse"}], "source": "dolly", "domain_bucket": "refusal", "role_bucket": "refusal", "meta": {"source_id": "ref1"}}
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    s = localize_jsonl(
        src,
        out,
        rej,
        translator_fn=lambda q, a, h: ("តើត្រូវដាំស្រូវដូចម្តេច?", "ត្រូវរៀបចំដី និងជ្រើសរើសពូជស្រូវល្អ។"),
        similarity_fn=lambda _a, _b: 0.90,
        workers=4,
        skip_refusals=True,
    )
    assert s["accepted"] == 6
    assert s["skipped_refusal"] == 1
