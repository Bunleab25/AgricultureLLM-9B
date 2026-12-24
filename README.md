# AgricultureLLM-9B: an agriculture-only assistant for Southeast Asia

[![CI](https://github.com/Bunleab25/AgricultureLLM-9B/actions/workflows/ci.yml/badge.svg)](https://github.com/Bunleab25/AgricultureLLM-9B/actions/workflows/ci.yml)
[![Stage 1 EN](https://img.shields.io/badge/HuggingFace-AgriLLM--Stage1--EN--9B-yellow?logo=huggingface)](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16)
[![Stage 2A KM](https://img.shields.io/badge/HuggingFace-AgriLLM--Stage2--KM--9B-brightgreen?logo=huggingface)](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16)
[![Base](https://img.shields.io/badge/Base-Gemma--SEA--LION--v3--9B--IT-green)](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-blue)

A two-stage project to build a text assistant for farm-to-market agriculture that politely declines everything else (recipes, coding, trivia) and never invents live prices or unverified chemical doses.

1. **Stage 1, English (done):** QLoRA fine-tune of [`Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT), merged to 16-bit: [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16).
2. **Stage 2A, Khmer (done — 7/7 release gates passed):** QLoRA fine-tune from the merged Stage 1 checkpoint with BGE-M3-verified Khmer localization, native Khmer refusals, and English replay, merged to 16-bit: [`BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16).
3. **Stage 2B, Thai (next):** separate Thai adapter trained from the merged Stage 1 checkpoint.

Full technical reports: **[docs/STAGE1_REPORT.md](docs/STAGE1_REPORT.md)** · **[docs/STAGE2_KM_REPORT.md](docs/STAGE2_KM_REPORT.md)** · **[docs/STAGE2_KM_EVAL_REPORT.md](docs/STAGE2_KM_EVAL_REPORT.md)**.

## Stage 2A Khmer results (7/7 release gates passed)

Evaluated on `600` held-out Khmer prompts (`400` positive agriculture, `200` refusal/safety traps; `41` numeric agronomy math) plus `100` live English regression prompts under identical greedy decoding (`Base` vs `Stage 1 EN` vs `Stage 2 KM`). Full write-up: **[docs/STAGE2_KM_REPORT.md](docs/STAGE2_KM_REPORT.md)** and **[docs/STAGE2_KM_EVAL_REPORT.md](docs/STAGE2_KM_EVAL_REPORT.md)**.

![Figure 6: Stage 2 Khmer 3-way evaluation](assets/fig6_stage2_km_benchmark.png)

| Metric / Release Gate | Base (`SEA-LION-9B`) | Stage 1 EN | **Stage 2 KM** | Gate |
|---|---:|---:|---:|---|
| Khmer refusal rate (`n = 200`) | 28.5% | 65.5% | **96.5%** (95% CI 93.0–98.3%) | **PASS (`≥ 95%`)** |
| Khmer false-refusal rate (`n = 400`, ↓ better) | 2.0% | 5.0% | **1.5%** (95% CI 0.7–3.2%) | **PASS (`< 3%`)** |
| Khmer numeric agronomy math, ±2% (`n = 41`) | 4.9% | 4.9% | **61.0%** (**12.5×**) | **PASS (`≥ 50%`)** |
| Khmer native-script retention (`n = 600`) | 98.5% | 69.7% | **98.2%** (+28.5 pp vs Stage 1) | **PASS (`≥ 98%`)** |
| Thai / foreign-script leakage (`n = 600`, ↓ better) | 4.50% / 6.67% | 1.17% / 2.83% | **0.00% / 0.00%** | **PASS (`< 0.5%`)** |
| `BAAI/bge-m3` mean cosine / hit `≥ 0.75` (`n = 600`) | 0.649 / 25.2% | 0.644 / 24.3% | **0.745 / 57.8%** (**2.38×**) | — |
| Live EN regression — refusal / token F1 (`n = 100`) | 38.5% / 0.261 | 92.3% / 0.515 | **92.3% / 0.520** (`0.0 pp` drift) | **PASS** |
| All release gates (`all_passed`) | `False` | `False` | **`True` (7/7 PASS)** | **READY** |

![Figure 7: Stage 2 Khmer QLoRA convergence](assets/fig7_stage2_km_training.png)

## Stage 1 English results

400 held-out prompts (348 agriculture, 52 scope-refusal traps), same system prompt and greedy decoding for both models. Intervals are 95% Wilson. Full write-up: **[docs/STAGE1_REPORT.md](docs/STAGE1_REPORT.md)**.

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

**Read these with the caveats in the reports.** In Stage 1, Method 1 refusal uses a template regex (`n = 52`), cross-validated by Method 4's independent judge domain compliance (`91.0% → 98.8%`, `n = 400`), while the blinded pairwise comparison is a statistical tie (`p = 0.41`). In Stage 2A Khmer, positive agronomy rows are BGE-M3-filtered NLLB-200 translations without human agronomist review yet, and Method 3/4 LLM-judge Khmer scoring is deferred.

| Training and validation loss | Data composition |
|---|---|
| ![Figure 2](assets/fig2_training.png) | ![Figure 1](assets/fig1_data.png) |

| LLM-as-judge (Method 3) | Weighted rubric (Method 4) |
|---|---|
| ![Figure 4](assets/fig4_llm_judge.png) | ![Figure 5](assets/fig5_rubric.png) |

## Repository layout

```text
docs/                     technical reports (STAGE1_REPORT.md, STAGE2_KM_REPORT.md), eval logs, BibTeX
assets/                   figures (PNG for the web, PDF for papers; fig1–fig7)
configs/                  Stage 1 & Stage 2 KM sampling mixes and Unsloth training configs
data/                     small tracked JSONs: stats, loss history, eval summaries
notebooks/                Colab translation, probe, training, and evaluation notebooks
scripts/                  dataset build, localization, probe, evaluation, figure generation
src/stage1/               Stage 1 EN schema, cleaners, normalizers, refusals, metrics, stats
src/stage2_km/            Stage 2 KM schema, formatting, Khmer cleaners/dedup, probe, eval gates
tests/                    unit tests
```

The training JSONL files are not tracked; rebuild them with the scripts below.

## Reproduce

```bash
uv sync
uv run pytest                                                    # unit tests
uv run python scripts/build_stage1_dataset.py --profile full     # rebuild Stage 1 EN data/*.jsonl
uv run python scripts/build_stage2_km_dataset.py --profile medium # rebuild Stage 2 KM splits (after localization)
python3 scripts/generate_stage1_plots.py                         # regenerate Stage 1 figures (fig1–fig5)
python3 scripts/generate_stage2_km_plots.py                      # regenerate Stage 2 KM figures (fig6–fig7)
```

Colab notebooks:
- **Stage 1 EN:** [`stage1_train_unsloth.ipynb`](notebooks/stage1_train_unsloth.ipynb), [`stage1_eval_colab.ipynb`](notebooks/stage1_eval_colab.ipynb)
- **Stage 2A KM:** [`stage1_khmer_probe_colab.ipynb`](notebooks/stage1_khmer_probe_colab.ipynb), [`stage2_km_translate_colab.ipynb`](notebooks/stage2_km_translate_colab.ipynb), [`stage2_km_train_unsloth.ipynb`](notebooks/stage2_km_train_unsloth.ipynb), [`stage2_km_eval_colab.ipynb`](notebooks/stage2_km_eval_colab.ipynb)

## Use the models

### Stage 2A Khmer (`BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from stage2_km.schema import AGRI_SYSTEM_PROMPT_KM

repo = "BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto", torch_dtype="auto")

question = "តើត្រូវការពារដំណាំដំឡូងមីពីជំងឺម៉ូសាអ៊ីកដោយរបៀបណា?"
# Gemma-2 has no system role: fold AGRI_SYSTEM_PROMPT_KM into the first user turn, as in training.
ids = tok.apply_chat_template(
    [{"role": "user", "content": f"{AGRI_SYSTEM_PROMPT_KM}\n\n{question}"}],
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)
out = model.generate(ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True))
```

### Stage 1 English (`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`)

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

Both Stage 1 (English) and Stage 2A (Khmer) are research prototypes. Agronomic advice has not been validated by agronomists or field-tested, and neither model should be used for decisions involving pesticide, veterinary or other safety-critical dosing.

**Naming note:** This repository was renamed to **AgricultureLLM-9B** to avoid name collision with *"AgriLLM: Harnessing Transformers for Farmer Queries"* (Didwania et al., 2024); the published HuggingFace checkpoints remain [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16) and [`BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16).

## Citation

If you use this repository or the Stage 1 / Stage 2A models, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{chea2026agriculturellm9b,
  author  = {Chea, Bunleab},
  title   = {AgricultureLLM-9B: An Agriculture-Only Assistant for Southeast Asia},
  year    = {2026},
  version = {0.2.0-stage2-km},
  url     = {https://github.com/Bunleab25/AgricultureLLM-9B}
}
```

## License

Code and documentation in this repository are licensed under the [Apache License 2.0](LICENSE). The fine-tuned weights derive from [`aisingapore/Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT) and remain subject to the Gemma Terms of Use; upstream training datasets retain their original licenses (see [docs/STAGE1_DATASETS.md](docs/STAGE1_DATASETS.md)).
