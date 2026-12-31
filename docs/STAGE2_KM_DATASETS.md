# Stage 2A Khmer Datasets — Audited Khmer Refusal, Glossary & Localization Sources

- **Generated:** `2026-12-24`
- **Catalog:** [`data/catalogs/stage2_km_catalog.json`](../data/catalogs/stage2_km_catalog.json)
- **Previews:** [`data/previews/khmer/`](../data/previews/khmer/) (schema + 5 audited Khmer sample rows per dataset)
- **Final Stage 2A Splits (`0` train/val/eval leakage):** `11,843` train (`9,174` KM + `2,669` EN replay; `2,815` refusals), `626` val, `600` held-out KM eval gate (`400` positive + `200` refusal), `100` live EN regression. See [`data/stage2_km_stats.json`](../data/stage2_km_stats.json).

---

## 1. Positive Agriculture Khmer Localization (`7,776` Accepted Rows)

Because no clean, open, domain-specific Khmer agricultural SFT corpus exists on the Hub, positive Khmer farming Q&A pairs are localized from audited Stage 1 English training rows (`stage1_train.jsonl`) using `facebook/nllb-200-3.3B` on Colab L4 and filtered through two automatic quality gates:

| Pipeline Stage | Rows | Notes |
|---|---:|---|
| Stratified Stage 1 EN sample | 13,500 | Balanced across all 5 positive agricultural buckets (crops, soil/irrigation/disease, livestock/vet, aquaculture, post-harvest). |
| Passed `is_clean_khmer()` | 12,764 | Rejects Thai (`\u0E00-\u0E7F`) / foreign script bleed, excessive ZWSP (`\u200b`), and low Khmer script ratio. |
| Passed `BAAI/bge-m3` cosine `≥ 0.72` | 7,776 | Cross-lingual semantic fidelity gate (`mean cos = 0.7342`). |

---

## 2. Native Khmer Refusal Sources (Prompts Only, Paired with Offline Khmer Refusals)

Non-agricultural Khmer prompts are filtered through a Khmer agriculture/livestock/fish/crop keyword guard (so valid farming questions are never turned into refusals) and paired deterministically with polite Khmer agriculture-only refusal templates.

| Dataset | Role | Access | Columns | Train / Val / Eval | Preview | Notes |
|---|---|---|---|---:|---|---|
| [`SeyhaLite/Q-A-M-khmer-Food-Conversations`](https://huggingface.co/datasets/SeyhaLite/Q-A-M-khmer-Food-Conversations) | `refusal_food` | Public | `Question`, `Answer`, `More explanation` | 451 / 30 / 33 | [`SeyhaLite__Q-A-M-khmer-Food-Conversations.json`](../data/previews/khmer/SeyhaLite__Q-A-M-khmer-Food-Conversations.json) | Khmer cooking & dish questions; teaches food-vs-farming boundary. |
| [`seyhachhorn/khmer-food-dataset`](https://huggingface.co/datasets/seyhachhorn/khmer-food-dataset) | `refusal_food` | Public | `instruction`, `input`, `output` | 255 / 16 / 25 | [`seyhachhorn__khmer-food-dataset.json`](../data/previews/khmer/seyhachhorn__khmer-food-dataset.json) | Khmer recipes and culinary instructions. |
| [`saillab/alpaca-khmer-cleaned`](https://huggingface.co/datasets/saillab/alpaca-khmer-cleaned) | `refusal_general` | Public | `instruction`, `input`, `output` | 747 / 35 / 68 | [`saillab__alpaca-khmer-cleaned.json`](../data/previews/khmer/saillab__alpaca-khmer-cleaned.json) | General Khmer instruction prompts filtered by agri-keyword guard. |
| [`kimleang123/khmer_question_answer`](https://huggingface.co/datasets/kimleang123/khmer_question_answer) | `refusal_general` | Gated (`HF_TOKEN`) | `question`, `answer` | 394 / 12 / 36 | [`kimleang123__khmer_question_answer.json`](../data/previews/khmer/kimleang123__khmer_question_answer.json) | General Khmer Q&A (MIT license; requires HF Hub access grant). |
| [`khopilot/khmer-medical-qa`](https://huggingface.co/datasets/khopilot/khmer-medical-qa) | `refusal_medical` | Public | `question_km`, `question_km_para` | 351 / 23 / 26 | [`khopilot__khmer-medical-qa.json`](../data/previews/khmer/khopilot__khmer-medical-qa.json) | Human medical questions; prevents human-health advice drift. |
| `stage2_km/safety_boundary_templates` | `refusal` (safety) | Offline | — | 246 / 10 / 12 | — | Cambodia live market-price & off-label pesticide/veterinary dosage refusal templates. |

---

## 3. Glossary-Only & English Replay Sources

| Dataset | Role | Include in SFT | Preview | Notes |
|---|---|---:|---|---|
| [`Soxavin/ardb-sft-v5`](https://huggingface.co/datasets/Soxavin/ardb-sft-v5) | `glossary_only` | `False` | [`Soxavin__ardb-sft-v5.json`](../data/previews/khmer/Soxavin__ardb-sft-v5.json) | OCR table of 2023 ARDB Phnom Penh market prices. Used **strictly** as a Cambodian agri-commodity glossary and live-price refusal seed — never as factual price Q&A. |
| Stage 1 EN replay (`stage1_train.jsonl`) | `en_replay` | `True` (`2,669` train / `158` val) | See [`STAGE1_DATASETS.md`](STAGE1_DATASETS.md) | 22.5% English replay with `source_en_hash` cross-lingual exclusion so no prompt translated into `stage2_km_eval_gate.jsonl` appears in English training replay. |

---

## 4. Explicitly Excluded Khmer Datasets

| Dataset | Reason for Exclusion |
|---|---|
| [`SeyhaLite/Translate-Khmer-Agriculture`](https://huggingface.co/datasets/SeyhaLite/Translate-Khmer-Agriculture) | Synthetic/templated nonsensical single-sentence translations (e.g., *"My mother uses a hoe to teach the lettuce."*). |
| [`electricsheepasia/asia-climate-cambodia-rainfall-subnational`](https://huggingface.co/datasets/electricsheepasia/asia-climate-cambodia-rainfall-subnational) | Raw tabular CHIRPS/HDX numerical rainfall time-series; not instruction/Q&A text. |
