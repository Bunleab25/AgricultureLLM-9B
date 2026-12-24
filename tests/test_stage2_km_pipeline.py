"""Unit and dry-run pipeline tests for Stage 2 Khmer deduplication and dataset builder."""

from __future__ import annotations

from pathlib import Path

from scripts.build_stage2_km_dataset import build_stage2_km
from stage2_km.dedup_and_balance import (
    deduplicate_records_km,
    normalize_prompt_key_km,
    split_stage2_km,
)
from stage2_km.schema import ChatMLRecordKM

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_khmer_prompt_key_preserves_khmer_and_dedups_near_matches() -> None:
    k1 = normalize_prompt_key_km("តើត្រូវដាំស្រូវដូចម្តេច?")
    k2 = normalize_prompt_key_km("តើត្រូវចិញ្ចឹមត្រីអណ្ដែងដូចម្តេច?")
    assert k1 != "" and k2 != "" and k1 != k2

    recs = [
        ChatMLRecordKM(
            messages=[
                {"role": "user", "content": "តើត្រូវដាំស្រូវដូចម្តេច?"},
                {"role": "assistant", "content": "រៀបចំដី។"},
            ],
            source="s",
            domain_bucket="crops_agronomy",
            role_bucket="crops_agronomy",
            lang="km",
        ),
        ChatMLRecordKM(
            messages=[
                {"role": "user", "content": "តើត្រូវចិញ្ចឹមត្រីអណ្ដែងដូចម្តេច?"},
                {"role": "assistant", "content": "ពិនិត្យទឹក។"},
            ],
            source="s",
            domain_bucket="aquaculture",
            role_bucket="aquaculture",
            lang="km",
        ),
        ChatMLRecordKM(
            messages=[
                {"role": "user", "content": "តើត្រូវដាំស្រូវដូចម្តេច!"},
                {"role": "assistant", "content": "រៀបចំដី។"},
            ],
            source="s",
            domain_bucket="crops_agronomy",
            role_bucket="crops_agronomy",
            lang="km",
        ),
    ]
    kept, stats = deduplicate_records_km(recs)
    assert len(kept) == 2
    assert stats["exact_dropped"] == 1


def test_cross_lingual_source_en_hash_leakage_prevented() -> None:
    km_eval_candidate = ChatMLRecordKM(
        messages=[
            {"role": "user", "content": "តើត្រូវគណនាជីអ៊ុយរ៉េដូចម្តេច?"},
            {"role": "assistant", "content": "គុណផ្ទៃដី។"},
        ],
        source="stage2/localized",
        domain_bucket="crops_agronomy",
        role_bucket="crops_agronomy",
        lang="km",
        meta={"source_en_hash": "shared_hash_123"},
    )
    en_replay_same = ChatMLRecordKM(
        messages=[
            {"role": "user", "content": "How to calculate urea fertilizer?"},
            {"role": "assistant", "content": "Multiply area."},
        ],
        source="stage1/replay",
        domain_bucket="crops_agronomy",
        role_bucket="crops_agronomy",
        lang="en",
        meta={"source_en_hash": "shared_hash_123"},
    )
    other_km = [
        ChatMLRecordKM(
            messages=[
                {"role": "user", "content": f"សំណួរកសិកម្មទី {i} នៅកម្ពុជា"},
                {"role": "assistant", "content": f"ចម្លើយ {i}"},
            ],
            source="stage2/localized",
            domain_bucket="crops_agronomy",
            role_bucket="crops_agronomy",
            lang="km",
            meta={"source_en_hash": f"h_{i}"},
        )
        for i in range(10)
    ]
    train, val, ev = split_stage2_km(
        [km_eval_candidate, en_replay_same, *other_km],
        eval_km_positive=2,
        eval_km_refusal=0,
        val_ratio=0.1,
    )
    eval_en_hashes = {r.meta.get("source_en_hash") for r in ev if r.meta.get("source_en_hash")}
    train_val_en_hashes = {
        r.meta.get("source_en_hash") for r in (train + val) if r.meta.get("source_en_hash")
    }
    assert eval_en_hashes.isdisjoint(train_val_en_hashes)


def test_build_stage2_km_dry_run_previews(tmp_path: Path) -> None:
    stats = build_stage2_km(
        config_path=REPO_ROOT / "configs" / "stage2_km_mix.yaml",
        profile="compact",
        output_dir=tmp_path,
        dry_run_previews=True,
    )
    assert (tmp_path / "stage2_km_train.jsonl").exists()
    assert (tmp_path / "stage2_km_val.jsonl").exists()
    assert (tmp_path / "stage2_km_eval_gate.jsonl").exists()
    assert (tmp_path / "stage2_km_stats.json").exists()
    assert stats["leakage_overlap_count"] == 0


def test_build_stage2_km_fails_fast_when_localized_missing(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(FileNotFoundError, match="localized"):
        build_stage2_km(
            config_path=REPO_ROOT / "configs" / "stage2_km_mix.yaml",
            profile="compact",
            output_dir=tmp_path,
            dry_run_previews=False,
        )


def test_build_stage2_km_tops_up_extension_shortfall_stratifies_en_and_pushes_hub(
    tmp_path: Path, monkeypatch
) -> None:
    import json
    import sys
    import types
    import yaml

    from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM

    # Create 25 genuinely distinct localized KM rows (extension file absent -> must top up 10 + 5 = 15)
    crops = [
        "ស្រូវផ្ការំដួល", "ដំឡូងមី", "ពោតក្រហម", "ស្វាយចន្ទី", "ម្រេចខ្មៅ",
        "កៅស៊ូ", "សណ្តែកសៀង", "ប៉េងប៉ោះ", "ត្រសក់", "ស្ពៃក្តោប",
        "ម្ទេសហិរ", "ខ្ទឹមស", "ចេកណាំវ៉ា", "ទុរេន", "ល្ហុង",
        "ត្រកួន", "ខាត់ណា", "សណ្តែកគួរ", "ល្ពៅ", "ឪឡឹក",
        "ត្រប់វែង", "ម្នាស់", "ក្រូចពោធិ៍សាត់", "ស្វាយកែវរមៀត", "អំពៅ",
    ]
    topics = [
        "រៀបចំដី", "ដាក់ជីធម្មជាតិ", "ការពារសត្វល្អិត", "ស្រោចស្រពដំណក់ទឹក", "ប្រមូលផល",
    ]
    loc_path = tmp_path / "localized.jsonl"
    loc_rows = [
        {
            "messages": [
                {"role": "system", "content": AGRI_SYSTEM_PROMPT_KM},
                {
                    "role": "user",
                    "content": f"តើវិធីសាស្ត្រ{topics[i % len(topics)]}សម្រាប់ដំណាំ{crop}នៅតំបន់ទី {i + 1} មានជំហានអ្វីខ្លះ?",
                },
                {"role": "assistant", "content": f"ត្រូវអនុវត្តបច្ចេកទេស{topics[i % len(topics)]}លើ{crop}ឱ្យបានត្រឹមត្រូវ។"},
            ],
            "source": "stage2_km/localized/test",
            "domain_bucket": "crops_agronomy",
            "role_bucket": "crops_agronomy",
            "lang": "km",
            "meta": {"source_en_hash": f"loc_hash_{i}"},
        }
        for i, crop in enumerate(crops)
    ]
    loc_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in loc_rows) + "\n", encoding="utf-8")

    # Create 100-row Stage 1 EN eval gate with exact 13% refusals and 3 positive buckets
    en_eval_path = tmp_path / "stage1_eval_gate.jsonl"
    en_eval_rows = []
    bucket_specs = [
        ("crops_agronomy", "agronomy_calculations", 37),
        ("soil_irrigation_disease", "soil_science", 30),
        ("aquaculture", "aquaculture_fish_farming", 20),
        ("refusal", "refusal_source_general", 9),
        ("refusal", "refusal_source_recipes", 4),
    ]
    idx = 0
    for rb, db, count in bucket_specs:
        for _ in range(count):
            en_eval_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": "EN system"},
                        {"role": "user", "content": f"English question {idx} for {rb} {db}"},
                        {"role": "assistant", "content": f"English answer {idx}"},
                    ],
                    "source": "stage1/test",
                    "domain_bucket": db,
                    "role_bucket": rb,
                    "lang": "en",
                    "meta": {},
                }
            )
            idx += 1
    en_eval_path.write_text("\n".join(json.dumps(r) for r in en_eval_rows) + "\n", encoding="utf-8")

    en_train_path = tmp_path / "stage1_train.jsonl"
    en_train_rows = [
        {
            "messages": [
                {"role": "system", "content": "EN system"},
                {"role": "user", "content": f"How to irrigate crop number {i}?"},
                {"role": "assistant", "content": f"Use drip irrigation step {i}."},
            ],
            "source": "stage1/train",
            "domain_bucket": "soil_irrigation_disease",
            "role_bucket": "soil_irrigation_disease",
            "lang": "en",
            "meta": {},
        }
        for i in range(6)
    ]
    en_train_path.write_text("\n".join(json.dumps(r) for r in en_train_rows) + "\n", encoding="utf-8")

    cfg = {
        "seed": 42,
        "val_ratio": 0.1,
        "eval_km_positive": 3,
        "eval_km_refusal": 2,
        "en_regression_size": 20,
        "dedup": {"minhash_threshold": 0.85, "num_perm": 128, "char_k": 5},
        "paths": {
            "localized_km_jsonl": str(loc_path),
            "extension_km_jsonl": str(tmp_path / "missing_extension.jsonl"),
            "stage1_en_train_jsonl": str(en_train_path),
            "stage1_en_eval_jsonl": str(en_eval_path),
        },
        "profiles": {
            "medium": {
                "description": "test",
                "caps": {
                    "localized_km": 10,
                    "extension_km": 5,
                    "refusal_food_conversations": 2,
                    "refusal_food_dataset": 2,
                    "refusal_general_alpaca": 2,
                    "refusal_general_qa": 2,
                    "refusal_medical": 2,
                    "refusal_safety_boundary": 2,
                    "en_replay": 4,
                },
            }
        },
    }
    cfg_path = tmp_path / "mix.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Monkeypatch HF dataset loader to read local previews offline
    import scripts.build_stage2_km_dataset as bmod

    monkeypatch.setattr(
        bmod,
        "_load_hf_rows",
        lambda ds_id: bmod._load_preview_rows(ds_id, REPO_ROOT / "data" / "previews" / "khmer"),
    )

    uploaded_files: list[str] = []

    class FakeHfApi:
        def create_repo(self, **kwargs):
            return None

        def upload_file(self, **kwargs):
            uploaded_files.append(kwargs["path_in_repo"])

    fake_hub = types.SimpleNamespace(HfApi=FakeHfApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    out_dir = tmp_path / "out"
    stats = bmod.build_stage2_km(
        config_path=cfg_path,
        profile="medium",
        output_dir=out_dir,
        dry_run_previews=False,
        push_to_hub="BleabAI-Lab/test-stage2-km",
    )

    # 1. Verify localized_km topped up the 5 missing extension_km rows -> 15 total localized KM rows
    all_km_pos = (
        stats["train"]["by_role_bucket"].get("crops_agronomy", 0)
        + stats["val"]["by_role_bucket"].get("crops_agronomy", 0)
        + stats["eval_gate"]["by_role_bucket"].get("crops_agronomy", 0)
    )
    assert all_km_pos == 15

    # 2. Verify stratified stage2_en_regression.jsonl matches exact positive/refusal ratio (13% of 20 -> 3 or 2..3; exact 2.6 -> 3)
    en_reg_path = out_dir / "stage2_en_regression.jsonl"
    assert en_reg_path.exists()
    en_reg = [json.loads(l) for l in en_reg_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(en_reg) == 20
    role_counts = {}
    for r in en_reg:
        role_counts[r["role_bucket"]] = role_counts.get(r["role_bucket"], 0) + 1
    # Expected proportions out of 20: crops_agronomy=7 (7.4), soil=6 (6.0), aqua=4 (4.0), refusal=3 (2.6)
    assert role_counts == {
        "crops_agronomy": 7,
        "soil_irrigation_disease": 6,
        "aquaculture": 4,
        "refusal": 3,
    }

    # 3. Verify Hub upload includes stage2_en_regression.jsonl
    assert "stage2_en_regression.jsonl" in uploaded_files
    assert set(uploaded_files) == {
        "stage2_km_train.jsonl",
        "stage2_km_val.jsonl",
        "stage2_km_eval_gate.jsonl",
        "stage2_en_regression.jsonl",
        "stage2_km_stats.json",
    }

