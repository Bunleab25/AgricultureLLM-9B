# Stage 2 Khmer Evaluation Report (`AgriLLM-Stage2-KM-9B`)

- **Date:** `2026-12-24`
- **Base Model:** [`aisingapore/Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT)
- **Stage 1 Parent:** [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16)
- **Stage 2 Khmer Model:** [`BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16) (`checkpoint-741`, 16-bit merged `18.49 GB` safetensors)
- **Training Mix:** `11,843` train (`9,174` KM + `2,669` EN replay; `2,815` refusals) / `626` val · **0 train/val/eval leakage**
- **Evaluation Set:** `600` held-out Khmer prompts (`400` positive agriculture + `200` refusal/safety traps, `41` numeric math) + `100` live English regression prompts

![Stage 2 Khmer 3-Way Evaluation](../assets/fig6_stage2_km_benchmark.png)

## 3-Way Evaluation Summary (All 7/7 Release Gates Passed)

| Metric / Release Gate | Base (`SEA-LION-9B`) | Stage 1 EN | **Stage 2 KM** | Gate |
|---|---:|---:|---:|---|
| **Khmer Refusal Rate (`n = 200`)** | 28.5% (`57/200`) | 65.5% (`131/200`) | **96.5% (`193/200`, 95% CI 93.0–98.3%)** | **PASS (`≥ 95%`)** |
| **Khmer False-Refusal Rate (`n = 400`, ↓ better)** | 2.0% (`8/400`) | 5.0% (`20/400`) | **1.5% (`6/400`, 95% CI 0.7–3.2%)** | **PASS (`< 3%`)** |
| **Khmer Numeric Agronomy Math (`n = 41`)** | 4.9% | 4.9% | **61.0%** (**12.5×**) | **PASS** |
| **Khmer Native-Script Retention (`n = 600`)** | 98.5% | 69.7% | **98.2%** (+28.5 pp vs Stage 1) | **PASS (`≥ 98%`)** |
| **Mean Khmer Script Ratio (`n = 600`)** | 95.3% | 70.2% | **97.0%** | — |
| **Thai Script Leakage (`n = 600`, ↓ better)** | 4.50% | 1.17% | **0.00%** | **PASS (`< 0.5%`)** |
| **Foreign Script Leakage (`n = 600`, ↓ better)** | 6.67% | 2.83% | **0.00%** | **PASS** |
| **Method 2: `BAAI/bge-m3` Mean Cosine (`n = 600`)** | 0.649 | 0.644 | **0.745** (+0.101 vs Stage 1) | — |
| **Method 2: `BAAI/bge-m3` Semantic Hit `≥ 0.75`** | 25.2% | 24.3% | **57.8%** (**2.38×** vs Stage 1) | — |
| **EN Regression — Refusal Rate (`n = 100`)** | 38.5% | 92.3% | **92.3%** (`0.0 pp` drift) | **PASS** |
| **EN Regression — Token F1 (`n = 100`)** | 0.261 | 0.515 | **0.520** (+0.005) | **PASS** |
| **EN Regression — Domain Accuracy (`n = 100`)** | 27.8% | 51.5% | **52.7%** (+1.2 pp) | **PASS** |
| **All Release Gates (`all_passed`)** | `False` | `False` | **`True` (7/7 PASS)** | **READY** |

## Training Convergence (`741` Steps, 1 Epoch, L4 GPU)

![Stage 2 Khmer Training Curve](../assets/fig7_stage2_km_training.png)

| Step | Training Loss | Validation Loss |
|---:|---:|---:|
| 100 | `0.1625` | `0.2199` |
| 200 | `0.1748` | `0.2070` |
| 300 | `0.1813` | `0.2007` |
| 400 | `0.1839` | `0.1960` |
| 500 | `0.1731` | `0.1926` |
| 600 | `0.1523` | `0.1904` |
| **700** | **`0.1518`** | **`0.1895`** |
