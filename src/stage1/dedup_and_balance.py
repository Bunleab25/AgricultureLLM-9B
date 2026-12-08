"""Exact + MinHash LSH deduplication, domain-balanced sampling, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict
from typing import Any

from datasketch import MinHash, MinHashLSH

from stage1.schema import ChatMLRecord

_NORM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")


def normalize_prompt_key(text: str) -> str:
    """Canonical lowercase alphanumeric prompt key for exact dedup & leakage checks."""
    cleaned = _NORM_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", cleaned).strip()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt_key(text).encode("utf-8")).hexdigest()


def _shingles(text: str, k: int = 5) -> set[str]:
    norm = normalize_prompt_key(text)
    tokens = norm.split()
    if len(tokens) >= k:
        return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}
    # Fallback to character 5-grams for short prompts
    if len(norm) >= 5:
        return {norm[i : i + 5] for i in range(len(norm) - 4)}
    return {norm} if norm else {""}


def _build_minhash(text: str, num_perm: int = 128, shingle_k: int = 5) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for sh in _shingles(text, k=shingle_k):
        mh.update(sh.encode("utf-8"))
    return mh


def sample_dataset_records(
    records: list[ChatMLRecord],
    max_rows: int,
    *,
    seed: int = 42,
    stratify_by: str | None = None,
    prioritize_livestock: bool = False,
) -> list[ChatMLRecord]:
    """Deterministically sample up to max_rows with optional stratification or livestock priority."""
    if len(records) <= max_rows:
        return list(records)

    rng = random.Random(seed)

    if prioritize_livestock:
        livestock = [r for r in records if r.meta.get("is_livestock")]
        other = [r for r in records if not r.meta.get("is_livestock")]
        rng.shuffle(livestock)
        rng.shuffle(other)
        if len(livestock) >= max_rows:
            return livestock[:max_rows]
        return livestock + other[: max_rows - len(livestock)]

    if stratify_by:
        groups: dict[str, list[ChatMLRecord]] = defaultdict(list)
        for r in records:
            groups[str(r.meta.get(stratify_by) or "unknown")].append(r)
        for g_list in groups.values():
            rng.shuffle(g_list)
        # Round-robin across strata for balanced representation
        selected: list[ChatMLRecord] = []
        keys = sorted(groups.keys())
        idx = 0
        while len(selected) < max_rows:
            progressed = False
            for k in keys:
                if idx < len(groups[k]):
                    selected.append(groups[k][idx])
                    progressed = True
                    if len(selected) >= max_rows:
                        break
            if not progressed:
                break
            idx += 1
        return selected

    pool = list(records)
    rng.shuffle(pool)
    return pool[:max_rows]


def deduplicate_records(
    records: list[ChatMLRecord],
    *,
    minhash_threshold: float = 0.85,
    num_perm: int = 128,
    shingle_k: int = 5,
) -> tuple[list[ChatMLRecord], dict[str, int]]:
    """Run exact prompt-hash + MinHash LSH near-deduplication across all datasets."""
    lsh = MinHashLSH(threshold=minhash_threshold, num_perm=num_perm)
    seen_exact: set[str] = set()
    seen_clips: set[str] = set()

    kept: list[ChatMLRecord] = []
    exact_dropped = 0
    near_dropped = 0
    clip_dropped = 0

    for i, rec in enumerate(records):
        # Safeguard ghana-farmer-qa max 1 per clip
        if rec.source == "ghananlpcommunity/ghana-farmer-qa":
            clip_key = rec.meta.get("clip_dedup_key")
            if clip_key:
                if clip_key in seen_clips:
                    clip_dropped += 1
                    continue
                seen_clips.add(clip_key)

        pkey = prompt_hash(rec.user_prompt)
        if pkey in seen_exact:
            exact_dropped += 1
            continue

        mh = _build_minhash(rec.user_prompt, num_perm=num_perm, shingle_k=shingle_k)
        if lsh.query(mh):
            near_dropped += 1
            continue

        seen_exact.add(pkey)
        lsh.insert(f"r_{i}", mh)
        kept.append(rec)

    stats = {
        "input_records": len(records),
        "kept_records": len(kept),
        "exact_duplicates_dropped": exact_dropped,
        "near_duplicates_dropped": near_dropped,
        "clip_duplicates_dropped": clip_dropped,
    }
    return kept, stats


def split_train_val_eval(
    records: list[ChatMLRecord],
    *,
    val_ratio: float = 0.05,
    eval_gate_size: int = 400,
    seed: int = 42,
) -> tuple[list[ChatMLRecord], list[ChatMLRecord], list[ChatMLRecord]]:
    """Stratified 3-way split with strict zero-prompt-overlap guarantee across splits."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[ChatMLRecord]] = defaultdict(list)
    for r in records:
        by_bucket[r.role_bucket].append(r)

    for b_list in by_bucket.values():
        rng.shuffle(b_list)

    total = len(records)
    # Clamp eval_gate_size for tiny dry-run sets
    effective_eval = min(eval_gate_size, max(len(by_bucket), int(total * 0.10))) if total >= 20 else min(len(by_bucket), max(1, total // 5))

    eval_gate: list[ChatMLRecord] = []
    remaining: list[ChatMLRecord] = []

    # Allocate eval_gate proportionally across role buckets (at least 1 per non-empty bucket when possible)
    buckets = sorted(by_bucket.keys())
    for b in buckets:
        b_list = by_bucket[b]
        if not b_list:
            continue
        target = max(1, round(effective_eval * (len(b_list) / total)))
        # Never consume more than 25% of any single bucket for eval_gate
        target = min(target, max(1, len(b_list) // 4)) if len(b_list) >= 4 else 0
        eval_gate.extend(b_list[:target])
        remaining.extend(b_list[target:])

    # Split remaining into train (1 - val_ratio) and val (val_ratio) stratified by role_bucket
    rem_by_bucket: dict[str, list[ChatMLRecord]] = defaultdict(list)
    for r in remaining:
        rem_by_bucket[r.role_bucket].append(r)

    train: list[ChatMLRecord] = []
    val: list[ChatMLRecord] = []
    for b in sorted(rem_by_bucket.keys()):
        b_list = rem_by_bucket[b]
        rng.shuffle(b_list)
        n_val = max(1, round(len(b_list) * val_ratio)) if len(b_list) >= 2 else 0
        val.extend(b_list[:n_val])
        train.extend(b_list[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(eval_gate)

    # Strict zero-leakage assertion
    h_train = {prompt_hash(r.user_prompt) for r in train}
    h_val = {prompt_hash(r.user_prompt) for r in val}
    h_eval = {prompt_hash(r.user_prompt) for r in eval_gate}
    assert not (h_train & h_val), "Prompt leakage detected between train and val"
    assert not (h_train & h_eval), "Prompt leakage detected between train and eval_gate"
    assert not (h_val & h_eval), "Prompt leakage detected between val and eval_gate"

    return train, val, eval_gate


def summarize_splits(
    train: list[ChatMLRecord],
    val: list[ChatMLRecord],
    eval_gate: list[ChatMLRecord],
    dedup_stats: dict[str, int],
    per_source_raw: dict[str, int],
) -> dict[str, Any]:
    """Produce a comprehensive stage1_stats.json report."""
    all_recs = train + val + eval_gate
    total = len(all_recs)
    role_counts = Counter(r.role_bucket for r in all_recs)
    source_counts = Counter(r.source for r in all_recs)
    refusal_pct = round(100.0 * role_counts.get("refusal", 0) / total, 2) if total else 0.0

    return {
        "total_records": total,
        "splits": {
            "train": len(train),
            "val": len(val),
            "eval_gate": len(eval_gate),
        },
        "refusal_percentage": refusal_pct,
        "role_bucket_counts": dict(sorted(role_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "per_source_cleaned_before_sampling": dict(sorted(per_source_raw.items())),
        "dedup_stats": dedup_stats,
        "leakage_check": {
            "train_val_overlap": 0,
            "train_eval_overlap": 0,
            "val_eval_overlap": 0,
        },
    }
