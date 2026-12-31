"""Catalog and offline preview validation tests for Stage 2 Khmer."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "data" / "catalogs" / "stage2_km_catalog.json"

REQUIRED_DATASETS = {
    "SeyhaLite/Q-A-M-khmer-Food-Conversations": "refusal_food",
    "seyhachhorn/khmer-food-dataset": "refusal_food",
    "saillab/alpaca-khmer-cleaned": "refusal_general",
    "kimleang123/khmer_question_answer": "refusal_general",
    "khopilot/khmer-medical-qa": "refusal_medical",
    "Soxavin/ardb-sft-v5": "glossary_only",
}
EXCLUDED_IDS = {
    "SeyhaLite/Translate-Khmer-Agriculture",
    "electricsheepasia/asia-climate-cambodia-rainfall-subnational",
}


def test_stage2_km_catalog_and_previews_exist() -> None:
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in data["datasets"]}
    for ds_id, expected_role in REQUIRED_DATASETS.items():
        assert ds_id in by_id, f"Missing {ds_id}"
        assert by_id[ds_id]["role"] == expected_role
        preview = REPO_ROOT / by_id[ds_id]["preview_file"]
        assert preview.exists(), f"Missing preview {preview}"
        parsed = json.loads(preview.read_text(encoding="utf-8"))
        assert len(parsed.get("sample_rows", [])) >= 3

    excluded = {d["id"] for d in data["excluded_datasets"]}
    assert EXCLUDED_IDS.issubset(excluded)
