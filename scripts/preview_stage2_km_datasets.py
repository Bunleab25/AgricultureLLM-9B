#!/usr/bin/env python3
"""Fetch small offline JSON previews of Stage 2 Khmer datasets from Hugging Face."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS: tuple[str, ...] = (
    "saillab/alpaca-khmer-cleaned",
    "kimleang123/khmer_question_answer",
    "khopilot/khmer-medical-qa",
)


def _fetch_via_datasets_server(dataset_id: str, max_rows: int = 5) -> dict[str, Any]:
    splits_resp = requests.get(
        "https://datasets-server.huggingface.co/splits",
        params={"dataset": dataset_id},
        timeout=30,
    )
    splits_resp.raise_for_status()
    splits = splits_resp.json().get("splits", [])
    if not splits:
        raise RuntimeError(f"No splits returned for {dataset_id}")
    chosen = next((s for s in splits if s.get("split") == "train"), splits[0])
    config = chosen["config"]
    split = chosen["split"]

    rows_resp = requests.get(
        "https://datasets-server.huggingface.co/first-rows",
        params={"dataset": dataset_id, "config": config, "split": split},
        timeout=30,
    )
    rows_resp.raise_for_status()
    payload = rows_resp.json()
    sample_rows = [r["row"] for r in payload.get("rows", [])[:max_rows]]
    columns = [f["name"] for f in payload.get("features", [])]
    return {
        "dataset": dataset_id,
        "url": f"https://huggingface.co/datasets/{dataset_id}",
        "config": config,
        "split": split,
        "columns": columns,
        "sample_rows": sample_rows,
    }


def fetch_dataset_preview(dataset_id: str, max_rows: int = 5) -> dict[str, Any]:
    """Fetch up to max_rows sample records for a Hugging Face dataset."""
    try:
        return _fetch_via_datasets_server(dataset_id, max_rows=max_rows)
    except Exception:
        from datasets import load_dataset

        ds = load_dataset(dataset_id, split="train", streaming=True)
        rows = []
        for idx, row in enumerate(ds):
            if idx >= max_rows:
                break
            rows.append(dict(row))
        columns = list(rows[0].keys()) if rows else []
        return {
            "dataset": dataset_id,
            "url": f"https://huggingface.co/datasets/{dataset_id}",
            "config": "default",
            "split": "train",
            "columns": columns,
            "sample_rows": rows,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Stage 2 Khmer dataset previews.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Hugging Face dataset IDs to preview.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "previews" / "khmer",
        help="Directory to write JSON preview files.",
    )
    parser.add_argument("--max-rows", type=int, default=5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ds_id in args.datasets:
        preview = fetch_dataset_preview(ds_id, max_rows=args.max_rows)
        out_path = args.output_dir / (ds_id.replace("/", "__") + ".json")
        out_path.write_text(json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path} ({len(preview['sample_rows'])} rows, cols={preview['columns']})")


if __name__ == "__main__":
    main()
