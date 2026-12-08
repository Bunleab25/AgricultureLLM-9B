# AgricultureLLM-9B: an agriculture-only assistant for Southeast Asia

[![CI](https://github.com/Bunleab25/AgricultureLLM-9B/actions/workflows/ci.yml/badge.svg)](https://github.com/Bunleab25/AgricultureLLM-9B/actions/workflows/ci.yml)
[![Model](https://img.shields.io/badge/HuggingFace-AgriLLM--Stage1--EN--9B-yellow?logo=huggingface)](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16)
[![Base](https://img.shields.io/badge/Base-Gemma--SEA--LION--v3--9B--IT-green)](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-blue)

A two-stage project to build a text assistant for farm-to-market agriculture that politely declines everything else (recipes, coding, trivia) and never invents live prices or unverified chemical doses.

1. **Stage 1, English (done):** QLoRA fine-tune of [`Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT), merged to 16-bit: [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16).
2. **Stage 2, Khmer and Thai (not started):** separate adapters trained from the merged Stage 1 checkpoint.

The full write-up, with related work, statistics and limitations, is in **[STAGE1_REPORT.md](STAGE1_REPORT.md)**.

## Stage 1 results

400 held-out prompts (348 agriculture, 52 scope-refusal traps), same system prompt and greedy decoding for both models. Intervals are 95% Wilson.

![Figure 3: before versus after](assets/fig3_benchmark.png)

| Metric | Base | Stage 1 | 95% CI (Stage 1) |
|---|---:|---:|---:|
| Scope refusal (n = 52) | 40.4% | **96.2%** | 87.0–98.9 |
| Numeric agronomy math, ±2% (n = 75) | 34.7% | **92.0%** | 83.6–96.3 |
| Agriculture-only answer hit (n = 348) | 58.3% | **83.3%** | 79.1–86.9 |
| False-refusal rate, lower is better (n = 348) | 2.01% | **0.00%** | 0.0–1.1 |
| Semantic hit, BGE-M3 cos ≥ 0.75 (n = 400) | 62.5% | **86.0%** | 82.3–89.1 |
| Mean BGE-M3 cosine (n = 400) | 0.755 | **0.854** | n/a |
| LLM-judge pairwise (n = 400) | 39.8% base wins | 43.8% Stage 1 wins, 16.5% ties | **not significant, p = 0.41** |
| Domain-boundary compliance, judge (n = 400) | 91.0% | **98.8%** | 97.1–99.5 |
| Weighted rubric, 1–5 (Method 4, n = 400) | 4.029 (80.58%) | **4.248 (84.95%)** | n/a (+0.219; all 4 axes up) |
| Zero-shot Khmer/Thai script retention (n = 20) | 100.0% | 90.0% | 69.9–97.2 (−10 pp drift) |

**Read these with the caveats in the report.** The Method 1 refusal metric uses a template regex (`n = 52`), though Method 4's independent LLM-judge domain compliance (`91.0% → 98.8%`, `n = 400`) cross-validates the boundary gain without regex dependence. The blinded pairwise judge comparison is a statistical tie (`p = 0.41`). Zero-shot Khmer/Thai script retention dipped by 10 pp (`20/20 → 18/20`), confirming that Stage 2 target-language SFT is needed. The evaluation set comes from the same source datasets as training.

| Training and validation loss | Data composition |
|---|---|
| ![Figure 2](assets/fig2_training.png) | ![Figure 1](assets/fig1_data.png) |

| LLM-as-judge (Method 3) | Weighted rubric (Method 4) |
|---|---|
| ![Figure 4](assets/fig4_llm_judge.png) | ![Figure 5](assets/fig5_rubric.png) |

## Repository layout

```text
STAGE1_REPORT.md          technical report (start here)
STAGE1_EVAL_REPORT.md     raw Colab evaluation log
STAGE1_DATASETS.md        dataset audit and rejection log
docs/references.bib       BibTeX for every cited paper (from arXiv metadata)
assets/                   figures (PNG for the web, PDF for papers)
configs/                  sampling mix and Unsloth training config
data/                     small tracked JSONs: stats, loss history, eval summary
notebooks/                Colab training and evaluation notebooks
scripts/                  dataset build, evaluation, figure generation
src/stage1/               schema, cleaners, normalizers, refusals, metrics, stats
tests/                    unit tests
```

The training JSONL files are not tracked (about 120 MB); rebuild them with the script below.

## Reproduce

```bash
uv sync
uv run pytest                                              # unit tests
uv run python scripts/build_stage1_dataset.py --profile full   # rebuild data/*.jsonl
python3 scripts/generate_stage1_plots.py                   # regenerate all figures
```

Training and evaluation run on Colab: [`stage1_train_unsloth.ipynb`](notebooks/stage1_train_unsloth.ipynb), [`stage1_eval_colab.ipynb`](notebooks/stage1_eval_colab.ipynb).

## Use the model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto", torch_dtype="auto")

system = ("You are AgriLLM, a strictly agriculture-only assistant. Give practical, evidence-based "
          "guidance on farming, livestock, aquaculture and post-harvest storage. Politely refuse "
          "non-agricultural requests, never invent live prices or unverified chemical doses.")
question = "My tilapia pond dissolved oxygen is 2.0 mg/L at dawn. What should I do?"
# Gemma-2 has no system role: fold it into the first user turn, as in training.
ids = tok.apply_chat_template([{"role": "user", "content": f"{system}\n\n{question}"}],
                              add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True))
```

## Status and limits

Stage 1 is a research prototype. Agronomic advice has not been validated by agronomists or field-tested, and the model should not be used for decisions involving pesticide, veterinary or other safety-critical dosing.

**Naming note:** This repository was renamed to **AgricultureLLM-9B** to avoid name collision with *"AgriLLM: Harnessing Transformers for Farmer Queries"* (Didwania et al., 2024); the published Stage 1 HuggingFace checkpoint remains [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16).

## Citation

If you use this repository or the Stage 1 model, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{chea2026agriculturellm9b,
  author  = {Chea, Bunleab},
  title   = {AgricultureLLM-9B: An Agriculture-Only Assistant for Southeast Asia},
  year    = {2026},
  version = {0.1.0-stage1},
  url     = {https://github.com/Bunleab25/AgricultureLLM-9B}
}
```

## License

Code and documentation in this repository are licensed under the [Apache License 2.0](LICENSE). The fine-tuned weights derive from [`aisingapore/Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT) and remain subject to the Gemma Terms of Use; upstream training datasets retain their original licenses (see [STAGE1_DATASETS.md](STAGE1_DATASETS.md)).
