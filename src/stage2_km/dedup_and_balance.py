"""Khmer-safe exact + char-shingle MinHash LSH deduplication and leakage-free splitting."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from typing import Any

from datasketch import MinHash, MinHashLSH

from stage2_km.cleaners import khmer_digits_to_arabic, normalize_khmer_text
from stage2_km.schema import ChatMLRecordKM

_KEEP_KM_LATIN_RE = re.compile(r"[^\u1780-\u17FFa-z0-9\s]+")
_WS_RE = re.compile(r"\s+")


def normalize_prompt_key_km(text: str) -> str:
    """Canonical Khmer+Latin prompt key preserving Khmer Unicode and ASCII alphanumerics."""
    norm = khmer_digits_to_arabic(normalize_khmer_text(text)).lower()
    norm = norm.replace("\u200b", "")
    cleaned = _KEEP_KM_LATIN_RE.sub(" ", norm)
    return _WS_RE.sub(" ", cleaned).strip()


def prompt_hash_km(text: str) -> str:
    return hashlib.sha256(normalize_prompt_key_km(text).encode("utf-8")).hexdigest()


def _char_shingles(text: str, k: int = 5) -> set[str]:
    compact = normalize_prompt_key_km(text).replace(" ", "")
    if len(compact) >= k:
        return {compact[i : i + k] for i in range(len(compact) - k + 1)}
    return {compact} if compact else {""}


def _build_minhash_km(text: str, num_perm: int = 128, char_k: int = 5) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for sh in _char_shingles(text, k=char_k):
        mh.update(sh.encode("utf-8"))
    return mh


def sample_records_km(
    records: list[ChatMLRecordKM],
    max_rows: int,
    *,
    seed: int = 42,
) -> list[ChatMLRecordKM]:
    if len(records) <= max_rows:
        return list(records)
    pool = list(records)
    random.Random(seed).shuffle(pool)
    return pool[:max_rows]


def _apportion_counts(group_sizes: dict[str, int], target: int) -> dict[str, int]:
    """Largest-remainder proportional allocation capped by each group's available size."""
    total = sum(group_sizes.values())
    if target <= 0 or total <= 0:
        return {k: 0 for k in group_sizes}
    if target >= total:
        return dict(group_sizes)

    exact = {k: (size * target) / total for k, size in group_sizes.items()}
    alloc = {k: min(group_sizes[k], int(exact[k])) for k in group_sizes}
    remainder = target - sum(alloc.values())
    if remainder > 0:
        order = sorted(
            group_sizes.keys(),
            key=lambda k: (-(exact[k] - alloc[k]), k),
        )
        for k in order:
            if remainder <= 0:
                break
            if alloc[k] < group_sizes[k]:
                alloc[k] += 1
                remainder -= 1
    return alloc


def stratified_sample_records_km(
    records: list[ChatMLRecordKM],
    target_size: int,
    *,
    seed: int = 42,
) -> list[ChatMLRecordKM]:
    """Deterministically sample records preserving role_bucket and domain_bucket proportions."""
    if target_size <= 0 or not records:
        return []
    if len(records) <= target_size:
        out = list(records)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    by_role: dict[str, list[ChatMLRecordKM]] = {}
    for rec in records:
        by_role.setdefault(rec.role_bucket, []).append(rec)

    role_alloc = _apportion_counts({k: len(v) for k, v in by_role.items()}, target_size)

    selected: list[ChatMLRecordKM] = []
    for role in sorted(by_role.keys()):
        role_quota = role_alloc[role]
        if role_quota <= 0:
            continue
        by_domain: dict[str, list[ChatMLRecordKM]] = {}
        for rec in by_role[role]:
            by_domain.setdefault(rec.domain_bucket, []).append(rec)
        domain_alloc = _apportion_counts({k: len(v) for k, v in by_domain.items()}, role_quota)
        for domain in sorted(by_domain.keys()):
            take = domain_alloc[domain]
            if take <= 0:
                continue
            pool = list(by_domain[domain])
            rng.shuffle(pool)
            selected.extend(pool[:take])

    rng.shuffle(selected)
    return selected


def deduplicate_records_km(
    records: list[ChatMLRecordKM],
    *,
    minhash_threshold: float = 0.85,
    num_perm: int = 128,
    char_k: int = 5,
) -> tuple[list[ChatMLRecordKM], dict[str, int]]:
    """Run exact prompt-hash + character k-gram MinHash LSH deduplication."""
    lsh = MinHashLSH(threshold=minhash_threshold, num_perm=num_perm)
    seen_exact: set[str] = set()
    kept: list[ChatMLRecordKM] = []
    exact_dropped = 0
    near_dropped = 0

    for idx, rec in enumerate(records):
        p_hash = prompt_hash_km(rec.user_prompt)
        if p_hash in seen_exact:
            exact_dropped += 1
            continue
        mh = _build_minhash_km(rec.user_prompt, num_perm=num_perm, char_k=char_k)
        if lsh.query(mh):
            near_dropped += 1
            continue
        seen_exact.add(p_hash)
        lsh.insert(f"km_{idx}", mh)
        kept.append(rec)

    return kept, {
        "input_total": len(records),
        "kept_total": len(kept),
        "exact_dropped": exact_dropped,
        "near_dropped": near_dropped,
    }


def split_stage2_km(
    records: list[ChatMLRecordKM],
    *,
    val_ratio: float = 0.05,
    eval_km_positive: int = 400,
    eval_km_refusal: int = 200,
    seed: int = 42,
) -> tuple[list[ChatMLRecordKM], list[ChatMLRecordKM], list[ChatMLRecordKM]]:
    """Split into train, val, and held-out Khmer eval gate with zero prompt or source_en_hash overlap."""
    rng = random.Random(seed)
    km_pos = [r for r in records if r.lang == "km" and r.role_bucket != "refusal"]
    km_ref = [r for r in records if r.lang == "km" and r.role_bucket == "refusal"]
    rng.shuffle(km_pos)
    rng.shuffle(km_ref)

    n_ev_pos = min(eval_km_positive, max(0, len(km_pos) // 2 if len(km_pos) <= eval_km_positive else eval_km_positive))
    n_ev_ref = min(eval_km_refusal, max(0, len(km_ref) // 2 if len(km_ref) <= eval_km_refusal else eval_km_refusal))

    eval_records = km_pos[:n_ev_pos] + km_ref[:n_ev_ref]
    rng.shuffle(eval_records)

    eval_hashes = {prompt_hash_km(r.user_prompt) for r in eval_records}
    eval_en_hashes = {
        str(r.meta["source_en_hash"])
        for r in eval_records
        if r.meta.get("source_en_hash")
    }

    remaining: list[ChatMLRecordKM] = []
    for rec in records:
        if prompt_hash_km(rec.user_prompt) in eval_hashes:
            continue
        en_h = rec.meta.get("source_en_hash")
        if en_h and str(en_h) in eval_en_hashes:
            continue
        remaining.append(rec)

    rng.shuffle(remaining)
    val_size = max(1, int(round(len(remaining) * val_ratio))) if len(remaining) > 1 else 0
    val_records = remaining[:val_size]
    train_records = remaining[val_size:]

    # Final guard against any train/val source_en_hash leakage
    val_en_hashes = {str(r.meta["source_en_hash"]) for r in val_records if r.meta.get("source_en_hash")}
    train_records = [
        r for r in train_records
        if not (r.meta.get("source_en_hash") and str(r.meta["source_en_hash"]) in val_en_hashes)
    ]
    return train_records, val_records, eval_records


def summarize_stage2_splits(
    train: list[ChatMLRecordKM],
    val: list[ChatMLRecordKM],
    eval_gate: list[ChatMLRecordKM],
    dedup_stats: dict[str, int],
) -> dict[str, Any]:
    train_hashes = {prompt_hash_km(r.user_prompt) for r in train}
    val_hashes = {prompt_hash_km(r.user_prompt) for r in val}
    eval_hashes = {prompt_hash_km(r.user_prompt) for r in eval_gate}
    overlap = len((train_hashes & val_hashes) | (train_hashes & eval_hashes) | (val_hashes & eval_hashes))

    def _counts(items: list[ChatMLRecordKM]) -> dict[str, Any]:
        return {
            "total": len(items),
            "by_lang": dict(Counter(r.lang for r in items)),
            "by_role_bucket": dict(Counter(r.role_bucket for r in items)),
            "by_source": dict(Counter(r.source for r in items)),
        }

    return {
        "dedup": dedup_stats,
        "leakage_overlap_count": overlap,
        "train": _counts(train),
        "val": _counts(val),
        "eval_gate": _counts(eval_gate),
    }
