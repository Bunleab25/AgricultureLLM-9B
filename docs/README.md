# Documentation Index — AgricultureLLM-9B

All technical reports, evaluation logs, dataset audits, and Colab notebooks for **AgricultureLLM-9B** (`Bunleab25/AgricultureLLM-9B`).

## Technical Reports & Evaluation

| Stage | Model (Hugging Face) | Technical Report | Evaluation Log | Dataset Audit |
|---|---|---|---|---|
| **Stage 1 (English)** | [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16) | [STAGE1_REPORT.md](STAGE1_REPORT.md) | [STAGE1_EVAL_REPORT.md](STAGE1_EVAL_REPORT.md) | [STAGE1_DATASETS.md](STAGE1_DATASETS.md) |
| **Stage 2A (Khmer)** | [`BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16) | [STAGE2_KM_REPORT.md](STAGE2_KM_REPORT.md) | [STAGE2_KM_EVAL_REPORT.md](STAGE2_KM_EVAL_REPORT.md) | [STAGE2_KM_DATASETS.md](STAGE2_KM_DATASETS.md) |
| **Stage 2B (Thai)** | Planned ([Training Plan](STAGE2_TRAINING_PLAN.md)) | — | — | — |

- **Stage 2 Training Plan (Khmer & Thai):** [STAGE2_TRAINING_PLAN.md](STAGE2_TRAINING_PLAN.md)
- **Bibliography:** [references.bib](references.bib)
- **Tracked JSON Summaries:** [`data/stage1_stats.json`](../data/stage1_stats.json), [`data/stage1_eval_summary.json`](../data/stage1_eval_summary.json), [`data/stage2_km_stats.json`](../data/stage2_km_stats.json), [`data/stage2_km_eval_summary.json`](../data/stage2_km_eval_summary.json)
- **Catalogs & Previews:** [`data/catalogs/`](../data/catalogs/) and [`data/previews/`](../data/previews/)

## Colab Notebooks (Execution Order)

| Order | Notebook | Purpose | Open in Colab |
|---:|---|---|---|
| 1 | [`notebooks/stage1_train_unsloth.ipynb`](../notebooks/stage1_train_unsloth.ipynb) | Stage 1 EN QLoRA training & 16-bit merge | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bunleab25/AgricultureLLM-9B/blob/main/notebooks/stage1_train_unsloth.ipynb) |
| 2 | [`notebooks/stage1_eval_colab.ipynb`](../notebooks/stage1_eval_colab.ipynb) | Stage 1 EN 4-method evaluation (`n = 400`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bunleab25/AgricultureLLM-9B/blob/main/notebooks/stage1_eval_colab.ipynb) |
| 3 | [`notebooks/stage1_khmer_probe_colab.ipynb`](../notebooks/stage1_khmer_probe_colab.ipynb) | 20-prompt zero-shot Stage 1 Khmer diagnostic probe | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bunleab25/AgricultureLLM-9B/blob/main/notebooks/stage1_khmer_probe_colab.ipynb) |
| 4 | [`notebooks/stage2_km_translate_colab.ipynb`](../notebooks/stage2_km_translate_colab.ipynb) | Free GPU `NLLB-200-3.3B` + `BAAI/bge-m3` localization & dataset build | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bunleab25/AgricultureLLM-9B/blob/main/notebooks/stage2_km_translate_colab.ipynb) |
| 5 | [`notebooks/stage2_km_train_unsloth.ipynb`](../notebooks/stage2_km_train_unsloth.ipynb) | Stage 2A KM QLoRA training & 16-bit merge | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bunleab25/AgricultureLLM-9B/blob/main/notebooks/stage2_km_train_unsloth.ipynb) |
| 6 | [`notebooks/stage2_km_eval_colab.ipynb`](../notebooks/stage2_km_eval_colab.ipynb) | 3-way evaluation (`Base` vs `Stage 1 EN` vs `Stage 2 KM`, 600 KM + 100 EN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bunleab25/AgricultureLLM-9B/blob/main/notebooks/stage2_km_eval_colab.ipynb) |
