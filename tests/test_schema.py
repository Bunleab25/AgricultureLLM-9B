"""Unit tests for Stage 1 ChatML schema and catalog contract."""

import json
from pathlib import Path

import pytest

from stage1.schema import AGRI_SYSTEM_PROMPT, ChatMLRecord, to_chatml_dict


def test_to_chatml_dict_valid() -> None:
    rec = to_chatml_dict(
        "How do I calibrate a boom sprayer?",
        "Measure nozzle output in L/min and use the 600-rule with speed and spacing.",
        source="manifesta/verified-agronomy-17k",
        domain_bucket="agronomy_calculations",
        role_bucket="crops_agronomy",
        meta={"subtask": "calibration"},
    )
    assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
    assert rec["messages"][0]["content"] == AGRI_SYSTEM_PROMPT
    assert rec["source"] == "manifesta/verified-agronomy-17k"
    assert rec["role_bucket"] == "crops_agronomy"
    assert rec["meta"]["subtask"] == "calibration"


def test_rejects_empty_message() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        to_chatml_dict(
            "   ",
            "Some answer",
            source="test/ds",
            domain_bucket="general_agronomy",
            role_bucket="crops_agronomy",
        )


def test_rejects_invalid_role() -> None:
    with pytest.raises(ValueError, match="invalid ChatML role"):
        ChatMLRecord(
            messages=[
                {"role": "human", "content": "What is urea?"},
                {"role": "gpt", "content": "A nitrogen fertilizer."},
            ],
            source="test/ds",
            domain_bucket="general_agronomy",
            role_bucket="crops_agronomy",
        )


def test_rejects_bad_role_bucket() -> None:
    with pytest.raises(ValueError, match="role_bucket"):
        to_chatml_dict(
            "What is urea?",
            "A nitrogen fertilizer.",
            source="test/ds",
            domain_bucket="general_agronomy",
            role_bucket="invalid_bucket",
        )


def test_catalog_mahesh_columns_fixed() -> None:
    catalog_path = Path(__file__).resolve().parents[1] / "data" / "catalogs" / "stage1_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    mahesh = next(d for d in catalog["datasets"] if d["id"] == "Mahesh2841/Agriculture")
    assert mahesh["recommended_columns"] == ["instruction", "input", "response"]
