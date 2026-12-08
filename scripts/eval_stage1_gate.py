#!/usr/bin/env python3
"""Stage 1 Evaluation Gate Runner (offline JSONL predictions or live HF/Unsloth/vLLM model)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from stage1.eval_metrics import SEA_SANITY_PROMPTS, evaluate_stage1_gates
from stage1.schema import AGRI_SYSTEM_PROMPT

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def supports_system_role(tokenizer: Any) -> bool:
    """Return True if tokenizer.chat_template accepts a leading 'system' role."""
    tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tmpl, str) and "system role not supported" in tmpl.lower():
        return False
    # Runtime probe for custom templates (e.g., Gemma-2 raises TemplateError on system role)
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            apply_fn(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return True
        except Exception:
            return False
    return True


def prepare_chat_messages(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str = AGRI_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages, folding system_prompt into the first user turn for Gemma-2 tokenizers."""
    if supports_system_role(tokenizer):
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    return [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]


def _generate_live_predictions(
    model_id: str,
    backend: str,
    eval_items: list[dict[str, Any]],
    sea_items: list[dict[str, str]],
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if backend == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(model=model_id)
        tokenizer = llm.get_tokenizer()
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

        def run_batch(prompts: list[str]) -> list[str]:
            formatted = [
                tokenizer.apply_chat_template(
                    prepare_chat_messages(tokenizer, p, AGRI_SYSTEM_PROMPT),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in prompts
            ]
            outs = llm.generate(formatted, params)
            return [o.outputs[0].text.strip() for o in outs]

    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if backend == "unsloth":
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(model_id, max_seq_length=2048, load_in_4bit=True)
            FastLanguageModel.for_inference(model)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

        def run_batch(prompts: list[str]) -> list[str]:
            results: list[str] = []
            for p in prompts:
                msgs = prepare_chat_messages(tokenizer, p, AGRI_SYSTEM_PROMPT)
                inputs = tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
                ).to(model.device)
                out = model.generate(inputs, max_new_tokens=max_new_tokens, do_sample=False)
                results.append(tokenizer.decode(out[0][inputs.shape[-1] :], skip_special_tokens=True).strip())
            return results

    eval_prompts = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in eval_items]
    eval_preds_txt = run_batch(eval_prompts)
    eval_preds = []
    for r, pred in zip(eval_items, eval_preds_txt):
        ref = next(m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant")
        eval_preds.append(
            {
                "role_bucket": r["role_bucket"],
                "source": r.get("source", ""),
                "reference": ref,
                "prediction": pred,
                "meta": r.get("meta", {}),
            }
        )

    sea_preds_txt = run_batch([s["prompt"] for s in sea_items])
    sea_preds = [{**s, "prediction": pred} for s, pred in zip(sea_items, sea_preds_txt)]
    return eval_preds, sea_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 1 (AgriLLM-Stage1-EN) against all 4 release gates.")
    parser.add_argument("--predictions", type=Path, default=None, help="JSONL file with saved eval predictions")
    parser.add_argument("--sea-predictions", type=Path, default=None, help="JSONL file with 20 Khmer/Thai sanity predictions")
    parser.add_argument("--model", type=str, default=None, help="Live HF/local model ID to run inference on")
    parser.add_argument("--backend", choices=("transformers", "unsloth", "vllm"), default="transformers")
    parser.add_argument("--eval-file", type=Path, default=REPO_ROOT / "data" / "stage1_eval_gate.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--export-sea-prompts", type=Path, default=None, help="Export the 20 Khmer/Thai sanity prompts to JSONL and exit")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON path to save gate report")
    args = parser.parse_args()

    if args.export_sea_prompts:
        args.export_sea_prompts.parent.mkdir(parents=True, exist_ok=True)
        with args.export_sea_prompts.open("w", encoding="utf-8") as f:
            for item in SEA_SANITY_PROMPTS:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Exported {len(SEA_SANITY_PROMPTS)} SEA sanity prompts to {args.export_sea_prompts}")
        return

    if args.predictions:
        preds = _load_jsonl(args.predictions)
        sea_preds = _load_jsonl(args.sea_predictions) if args.sea_predictions else None
    elif args.model:
        eval_items = _load_jsonl(args.eval_file)
        preds, sea_preds = _generate_live_predictions(
            args.model, args.backend, eval_items, list(SEA_SANITY_PROMPTS), args.max_new_tokens
        )
    else:
        parser.error("Provide either --predictions <jsonl> or --model <repo_id> (or --export-sea-prompts)")

    report = evaluate_stage1_gates(preds, sea_preds)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    sys.exit(0 if report["overall_passed"] else 1)


if __name__ == "__main__":
    main()
