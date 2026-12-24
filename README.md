# AgricultureLLM-9B: an agriculture-only assistant for Southeast Asia

[![CI](https://github.com/Bunleab25/AgricultureLLM-9B/actions/workflows/ci.yml/badge.svg)](https://github.com/Bunleab25/AgricultureLLM-9B/actions/workflows/ci.yml)
[![Stage 1 EN](https://img.shields.io/badge/HuggingFace-AgriLLM--Stage1--EN--9B-yellow?logo=huggingface)](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16)
[![Stage 2A KM](https://img.shields.io/badge/HuggingFace-AgriLLM--Stage2--KM--9B-brightgreen?logo=huggingface)](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16)
[![Base](https://img.shields.io/badge/Base-Gemma--SEA--LION--v3--9B--IT-green)](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-blue)

A two-stage fine-tuning project building a scope-restricted farm-to-market text assistant for Southeast Asia that politely refuses out-of-domain queries (recipes, coding, medical diagnosis, trivia) and never invents live market prices or unverified chemical/veterinary doses.

1. **Stage 1 — English (done):** 4-bit QLoRA fine-tune of [`Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT), merged to 16-bit: [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16).
2. **Stage 2A — Khmer (done, 7/7 release gates passed):** QLoRA fine-tune from the merged Stage 1 checkpoint with `BAAI/bge-m3`-verified localization, native Khmer refusals, and 22.5% English replay: [`BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16).
3. **Stage 2B — Thai (next):** Separate Thai adapter trained from the merged Stage 1 checkpoint.

Full documentation & Colab links: **[docs/README.md](docs/README.md)** · **[Stage 2A Khmer Report](docs/STAGE2_KM_REPORT.md)** · **[Stage 1 English Report](docs/STAGE1_REPORT.md)**.

## Headline Results

| Stage & Benchmark | Scope Refusal | False Refusal (↓) | Agronomy Math (±2%) | BGE-M3 Hit (≥ 0.75) | Script Purity / Retention | EN Regression |
|---|---:|---:|---:|---:|---:|---|
| **Stage 2A Khmer** (`600` KM + `100` EN) | **96.5%** *(Base 28.5%)* | **1.5%** *(S1 5.0%)* | **61.0%** *(Base 4.9%)* | **57.8%** *(Base 25.2%)* | **98.2%** · **0.0%** Thai/foreign bleed | **PASS** (`92.3%` refusal, `0.0 pp` drift) |
| **Stage 1 English** (`400` EN) | **96.2%** *(Base 40.4%)* | **0.0%** *(Base 2.0%)* | **92.0%** *(Base 34.7%)* | **86.0%** *(Base 62.5%)* | 90.0% zero-shot SEA *(motivated Stage 2)* | Baseline (`4.248/5` weighted rubric) |

| Stage 2A Khmer — 3-Way Evaluation (`7/7` gates passed) | Stage 1 English — Before vs. After |
|---|---|
| ![Stage 2A Khmer 3-way benchmark](assets/fig6_stage2_km_benchmark.png) | ![Stage 1 English benchmark](assets/fig3_benchmark.png) |

*Caveats:* Both stages are research prototypes without field validation by agronomists. Stage 1's blinded pairwise judge is a statistical tie (`p = 0.41`), while Stage 2A's positive agronomy rows are `BAAI/bge-m3`-filtered NLLB-200 translations and Method 3/4 Khmer LLM-judge scoring is deferred. See full metrics, 95% Wilson CIs, and training curves in [docs/STAGE2_KM_REPORT.md](docs/STAGE2_KM_REPORT.md) and [docs/STAGE1_REPORT.md](docs/STAGE1_REPORT.md).

## Quickstart (Stage 2A Khmer)

Gemma-2 has no native `system` role: fold the system prompt into the first `user` turn, tokenize with `tokenize=False` + `add_special_tokens=False` (prevents double `<bos>`), and include `<end_of_turn>` in `eos_token_id`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM

repo = "BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto", torch_dtype=torch.bfloat16)

question = "តើត្រូវការពារដំណាំដំឡូងមីពីជំងឺម៉ូសាអ៊ីកដោយរបៀបណា?"
prompt = tok.apply_chat_template(
    [{"role": "user", "content": f"{AGRI_SYSTEM_PROMPT_KM}\n\n{question}"}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
eot_id = tok.convert_tokens_to_ids("<end_of_turn>")
eos_ids = [i for i in (tok.eos_token_id, eot_id) if isinstance(i, int) and i >= 0]
with torch.inference_mode():
    out = model.generate(
        **inputs, max_new_tokens=256, do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id, eos_token_id=eos_ids or tok.eos_token_id,
    )
print(tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

<details>
<summary><b>Stage 1 English usage snippet (<code>BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16</code>)</b></summary>

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from stage1.schema import AGRI_SYSTEM_PROMPT

repo = "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto", torch_dtype=torch.bfloat16)

question = "My tilapia pond dissolved oxygen is 2.0 mg/L at dawn. What should I do?"
prompt = tok.apply_chat_template(
    [{"role": "user", "content": f"{AGRI_SYSTEM_PROMPT}\n\n{question}"}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
eot_id = tok.convert_tokens_to_ids("<end_of_turn>")
eos_ids = [i for i in (tok.eos_token_id, eot_id) if isinstance(i, int) and i >= 0]
with torch.inference_mode():
    out = model.generate(
        **inputs, max_new_tokens=256, do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id, eos_token_id=eos_ids or tok.eos_token_id,
    )
print(tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

</details>

## Reproduce & Repository Layout

```bash
uv sync --extra viz
uv run pytest                                                     # offline unit tests
uv run python scripts/build_stage1_dataset.py --profile full      # rebuild Stage 1 EN splits
uv run python scripts/build_stage2_km_dataset.py --profile medium # rebuild Stage 2A KM splits
uv run --extra viz python scripts/generate_stage1_plots.py        # regenerate fig1–fig5
uv run --extra viz python scripts/generate_stage2_km_plots.py     # regenerate fig6–fig7
```

```text
docs/           technical reports, eval logs, dataset audits, BibTeX (see docs/README.md)
assets/         publication figures (PNG + PDF; fig1–fig7)
configs/        Stage 1 & Stage 2A sampling mixes and Unsloth QLoRA configs
data/           tracked stats/eval JSONs, catalogs (data/catalogs/), previews (data/previews/)
notebooks/      Colab translation, probe, training, and evaluation notebooks
scripts/        dataset builders, localization, probe, eval gates, figure generation
src/            stage1/ and stage2_km/ Python packages
tests/          offline unit test suite
```

## Safety, Citation & License

Do **not** use these models as the sole authority for pesticide mixing, veterinary dosing, or live market pricing. **Naming note:** renamed to **AgricultureLLM-9B** to avoid collision with *AgriLLM* (Didwania et al., 2024); Hugging Face checkpoints remain `BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16` and `BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`.

Cite via [`CITATION.cff`](CITATION.cff) (`v0.2.0-stage2-km`). Code and docs are [Apache-2.0](LICENSE); fine-tuned weights follow the Gemma Terms of Use and upstream datasets retain their licenses ([Stage 1](docs/STAGE1_DATASETS.md), [Stage 2A](docs/STAGE2_KM_DATASETS.md)).
