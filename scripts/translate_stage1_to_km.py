#!/usr/bin/env python3
"""Resumable parallel BGE-M3-verified EN->KM agricultural Q&A localization pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from tqdm import tqdm

from stage1.dedup_and_balance import normalize_prompt_key
from stage2_km.cleaners import is_clean_khmer, normalize_khmer_text
from stage2_km.glossary import format_glossary_hint
from stage2_km.schema import to_stage2_chatml_dict


class LocalizationResult(BaseModel):
    """Structured EN->KM translation output."""

    question_km: str = Field(..., min_length=3)
    answer_km: str = Field(..., min_length=3)


def _extract_user_assistant(row: dict[str, Any]) -> tuple[str, str]:
    msgs = row.get("messages", [])
    user_txt = next((m["content"] for m in msgs if m.get("role") == "user"), "")
    asst_txt = next((m["content"] for m in reversed(msgs) if m.get("role") == "assistant"), "")
    return user_txt, asst_txt


def _source_id_for_row(row: dict[str, Any], idx: int) -> str:
    meta = row.get("meta") or {}
    if meta.get("source_id"):
        return str(meta["source_id"])
    user_txt, _ = _extract_user_assistant(row)
    return hashlib.sha256(f"{idx}:{normalize_prompt_key(user_txt)}".encode("utf-8")).hexdigest()[:16]


def _load_processed_ids(output_path: Path, rejected_path: Path) -> set[str]:
    """Load already-finished source_ids; transient translator_error entries are NOT skipped so resume retries them."""
    done: set[str] = set()
    for p, is_rej in ((output_path, False), (rejected_path, True)):
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if is_rej and str(obj.get("reason", "")).startswith("translator_error"):
                    continue
                sid = (obj.get("meta") or {}).get("source_id") or obj.get("source_id")
                if sid:
                    done.add(str(sid))
    return done


def localize_jsonl(
    input_path: Path,
    output_path: Path,
    rejected_path: Path,
    *,
    translator_fn: Callable[[str, str, str], tuple[str, str]],
    similarity_fn: Callable[[str, str], float],
    min_cosine: float = 0.78,
    limit: int | None = None,
    bge_m3_verified: bool = True,
    workers: int = 1,
    skip_refusals: bool = True,
    show_progress: bool = False,
) -> dict[str, int]:
    """Translate/localize EN ChatML JSONL rows to Khmer with resume, parallelism, script-purity, and BGE-M3 gating."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = _load_processed_ids(output_path, rejected_path)
    stats = {
        "accepted": 0,
        "rejected_script": 0,
        "rejected_cosine": 0,
        "rejected_error": 0,
        "skipped_existing": 0,
        "skipped_refusal": 0,
    }

    pending: list[tuple[str, dict[str, Any], str, str, str, str]] = []
    with input_path.open("r", encoding="utf-8") as fin:
        for idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if skip_refusals and row.get("role_bucket") == "refusal":
                stats["skipped_refusal"] += 1
                continue
            sid = _source_id_for_row(row, idx)
            if sid in done_ids:
                stats["skipped_existing"] += 1
                continue
            en_q, en_a = _extract_user_assistant(row)
            if not en_q or not en_a:
                continue
            en_hash = hashlib.sha256(normalize_prompt_key(en_q).encode("utf-8")).hexdigest()
            hint = format_glossary_hint(f"{en_q}\n{en_a}")
            pending.append((sid, row, en_q, en_a, en_hash, hint))
            done_ids.add(sid)
            if limit is not None and len(pending) >= limit:
                break

    if not pending:
        return stats

    lock = threading.Lock()
    with (
        output_path.open("a", encoding="utf-8") as fout,
        rejected_path.open("a", encoding="utf-8") as frej,
    ):
        def _process_one(item: tuple[str, dict[str, Any], str, str, str, str]) -> str:
            sid, row, en_q, en_a, en_hash, hint = item
            try:
                raw_q_km, raw_a_km = translator_fn(en_q, en_a, hint)
                q_km = normalize_khmer_text(raw_q_km)
                a_km = normalize_khmer_text(raw_a_km)
            except Exception as exc:
                payload = {"source_id": sid, "reason": f"translator_error: {exc}"}
                with lock:
                    frej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    frej.flush()
                    stats["rejected_error"] += 1
                return "rejected_error"

            if not (is_clean_khmer(q_km) and is_clean_khmer(a_km)):
                payload = {
                    "source_id": sid,
                    "reason": "script_purity_failed",
                    "question_km": q_km,
                    "answer_km": a_km,
                }
                with lock:
                    frej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    frej.flush()
                    stats["rejected_script"] += 1
                return "rejected_script"

            cosine = float(similarity_fn(f"{en_q}\n{en_a}", f"{q_km}\n{a_km}"))
            if not (math.isfinite(cosine) and cosine >= min_cosine):
                payload = {
                    "source_id": sid,
                    "reason": "low_bge_m3_cosine",
                    "cosine": round(cosine, 4) if math.isfinite(cosine) else None,
                    "question_km": q_km,
                    "answer_km": a_km,
                }
                with lock:
                    frej.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    frej.flush()
                    stats["rejected_cosine"] += 1
                return "rejected_cosine"

            meta = dict(row.get("meta") or {})
            meta.update(
                {
                    "source_id": sid,
                    "source_en_hash": en_hash,
                    "bge_m3_cosine": round(cosine, 4),
                    "bge_m3_verified": bge_m3_verified,
                }
            )
            record = to_stage2_chatml_dict(
                q_km,
                a_km,
                source=f"stage2_km/localized/{row.get('source', 'stage1')}",
                domain_bucket=row.get("domain_bucket", "crops_agronomy"),
                role_bucket=row.get("role_bucket", "crops_agronomy"),
                lang="km",
                meta=meta,
            )
            with lock:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                stats["accepted"] += 1
            return "accepted"

        pbar = tqdm(total=len(pending), desc="Localizing EN->KM", disable=not show_progress)
        if workers <= 1:
            for item in pending:
                _process_one(item)
                pbar.update(1)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_process_one, item) for item in pending]
                for fut in as_completed(futs):
                    fut.result()
                    pbar.update(1)
        pbar.close()

    return stats


def _make_gemini_translator(
    model_name: str,
    *,
    thinking_level: str = "MINIMAL",
) -> Callable[[str, str, str], tuple[str, str]]:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required")
    client = genai.Client(api_key=api_key)
    level_enum = getattr(types.ThinkingLevel, thinking_level.upper(), types.ThinkingLevel.MINIMAL)

    def _translate(en_q: str, en_a: str, hint: str) -> tuple[str, str]:
        prompt = (
            "Translate and localize the following agricultural Q&A into natural, clear Cambodian Khmer "
            "for smallholder farmers. Preserve all numbers, units (kg, ha, NPK, pH, mg/L), and safety advice. "
            "Use pure Khmer script only—NEVER include any Thai or Vietnamese words.\n"
            f"{hint}\n\n"
            f"Question (EN): {en_q}\n"
            f"Answer (EN): {en_a}\n"
        )
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=LocalizationResult,
                        temperature=0.1,
                        thinking_config=types.ThinkingConfig(thinking_level=level_enum),
                    ),
                )
                parsed = LocalizationResult.model_validate_json(resp.text)
                return parsed.question_km, parsed.answer_km
            except Exception as exc:
                last_exc = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Translation failed after 3 attempts: {last_exc}") from last_exc

    return _translate


def _make_bge_m3_similarity() -> Callable[[str, str], float]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    embed_lock = threading.Lock()

    def _sim(en_txt: str, km_txt: str) -> float:
        with embed_lock:
            embs = model.encode([en_txt, km_txt], normalize_embeddings=True)
        return float((embs[0] * embs[1]).sum())

    return _sim


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable parallel EN->KM Stage 1 localization pipeline.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rejected", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gemini-3.5-flash")
    parser.add_argument("--thinking-level", type=str, default="MINIMAL")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min-cosine", type=float, default=0.78)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-refusals", action="store_true", help="Also translate refusal rows.")
    parser.add_argument("--skip-bge", action="store_true", help="Skip BGE-M3 verification (dry runs only).")
    args = parser.parse_args()

    translator_fn = _make_gemini_translator(args.model, thinking_level=args.thinking_level)
    similarity_fn = (lambda _a, _b: 1.0) if args.skip_bge else _make_bge_m3_similarity()
    stats = localize_jsonl(
        args.input,
        args.output,
        args.rejected,
        translator_fn=translator_fn,
        similarity_fn=similarity_fn,
        min_cosine=args.min_cosine,
        limit=args.limit,
        bge_m3_verified=not args.skip_bge,
        workers=args.workers,
        skip_refusals=not args.include_refusals,
        show_progress=True,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
