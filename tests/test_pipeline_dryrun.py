"""End-to-end dry-run and deduplication/balancing unit tests for Stage 1."""

import json
import subprocess
import sys
from pathlib import Path

from stage1.dedup_and_balance import (
    deduplicate_records,
    prompt_hash,
    sample_dataset_records,
)
from stage1.schema import AGRI_SYSTEM_PROMPT, ChatMLRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rec(prompt: str, answer: str, source: str = "test/ds", bucket: str = "crops_agronomy", meta: dict | None = None) -> ChatMLRecord:
    return ChatMLRecord(
        messages=[
            {"role": "system", "content": AGRI_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        source=source,
        domain_bucket="general_agronomy",
        role_bucket=bucket,
        meta=meta or {},
    )


def test_exact_and_minhash_dedup() -> None:
    recs = [
        _rec("How can I improve soil fertility in sandy loam farmland?", "Add compost and cover crops."),
        # Exact duplicate (case/punctuation)
        _rec("how can i improve soil fertility in sandy loam farmland", "Add organic matter."),
        # Near-duplicate (same 5-word shingles except one word)
        _rec("How can I improve soil fertility in sandy loam farmland today?", "Use compost and mulch."),
        # Distinct prompt
        _rec("What is the ideal stocking density for Nile tilapia fingerlings in earthen ponds?", "Stock 2-3 fish per square meter."),
    ]
    kept, stats = deduplicate_records(recs, minhash_threshold=0.75)
    assert len(kept) == 2
    assert stats["exact_duplicates_dropped"] == 1
    assert stats["near_duplicates_dropped"] == 1


def test_livestock_prioritization() -> None:
    recs = [
        _rec(f"Crop question {i}", "Crop answer", meta={"is_livestock": False}) for i in range(10)
    ] + [
        _rec(f"Goat hay question {i}", "Alfalfa hay", meta={"is_livestock": True}) for i in range(4)
    ]
    sampled = sample_dataset_records(recs, max_rows=6, seed=42, prioritize_livestock=True)
    assert len(sampled) == 6
    assert sum(1 for r in sampled if r.meta["is_livestock"]) == 4


def test_cli_dry_run_previews_end_to_end(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_stage1_dataset.py"),
        "--dry-run-previews",
        "--profile",
        "fast",
        "--output-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert proc.returncode == 0

    for fname in ("stage1_train.jsonl", "stage1_val.jsonl", "stage1_eval_gate.jsonl", "stage1_stats.json"):
        assert (tmp_path / fname).exists(), f"Missing {fname}"

    stats = json.loads((tmp_path / "stage1_stats.json").read_text(encoding="utf-8"))
    assert stats["total_records"] > 50
    assert stats["leakage_check"] == {"train_val_overlap": 0, "train_eval_overlap": 0, "val_eval_overlap": 0}

    def load_hashes(p: Path) -> set[str]:
        out = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            user_msg = next(m["content"] for m in obj["messages"] if m["role"] == "user")
            out.add(prompt_hash(user_msg))
        return out

    ht = load_hashes(tmp_path / "stage1_train.jsonl")
    hv = load_hashes(tmp_path / "stage1_val.jsonl")
    he = load_hashes(tmp_path / "stage1_eval_gate.jsonl")
    assert not (ht & hv)
    assert not (ht & he)
    assert not (hv & he)
