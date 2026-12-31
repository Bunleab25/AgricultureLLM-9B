# Stage 2 Adapter Training Plan — Khmer (2A) & Thai (2B)

- **Issue:** `#1` — *Draft Stage 2 Khmer/Thai adapter training plan*
- **Parent checkpoint:** [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16) (merged 16-bit Stage 1 EN model)
- **Base architecture:** [`aisingapore/Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT) (Gemma-2 9.24B, no native `system` role)
- **Scope:** Planning document only — **no training runs are part of this issue**.
- **Current status:** Stage 2A (Khmer) has been executed under this plan and passed 7/7 release gates (see [`STAGE2_KM_REPORT.md`](STAGE2_KM_REPORT.md)); Stage 2B (Thai) is specified below prior to dataset build and training.

---

## 1. Architecture & Strategy

Stage 2 trains **two independent language-specific QLoRA adapters** branching directly from the merged Stage 1 English checkpoint rather than chaining Khmer → Thai:

```text
aisingapore/Gemma-SEA-LION-v3-9B-IT  (Base, 9.24B)
  └── Stage 1 (English): BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16
        ├── Stage 2A (Khmer): BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16  [Executed]
        └── Stage 2B (Thai):  BleabAI-Lab/AgriLLM-Stage2-TH-9B-merged16  [Planned]
```

**Why separate adapters:**
1. **Zero cross-script interference:** Khmer (`\u1780-\u17FF`) and Thai (`\u0E00-\u0E7F`) share closely related Indic-derived scripts and vocabulary in SEA-LION's tokenizer; isolating adapters prevents Thai-to-Khmer and Khmer-to-Thai script bleed.
2. **Independent release gates & iteration:** Each language can be audited, evaluated, and shipped on its own quality gates without risking regressions in the other language.
3. **Preserved English competence:** Both adapters include ~20–25% stratified Stage 1 English replay and freeze `embed_tokens` and `lm_head` to prevent catastrophic forgetting.

---

## 2. Data Sources, Licensing & Quality Checks

Every candidate dataset must be audited in a tracked catalog (`data/catalogs/stage2_<lang>_catalog.json`) with 5-row schema previews (`data/previews/<lang>/`) before ingestion. Datasets with unclear redistribution rights, synthetic translationese, or raw tabular-only formats are excluded.

### 2.1 Stage 2A — Khmer (Cambodia)

Full audit: [`STAGE2_KM_DATASETS.md`](STAGE2_KM_DATASETS.md) and [`data/catalogs/stage2_km_catalog.json`](../data/catalogs/stage2_km_catalog.json).

| Category | Source(s) | Access / License Check | Quality & Role Gate |
|---|---|---|---|
| **Positive agronomy (localized)** | Stratified `13,500`-row sample from `stage1_train.jsonl` localized via `facebook/nllb-200-3.3B` (`eng_Latn → khm_Khmr`) | Derived from audited Stage 1 English sources ([`STAGE1_DATASETS.md`](STAGE1_DATASETS.md)) | Must pass `is_clean_khmer()` (zero Thai/foreign bleed, NFC, min Khmer script ratio) **and** `BAAI/bge-m3` cross-lingual cosine `≥ 0.72` |
| **Native Khmer refusals — food** | `SeyhaLite/Q-A-M-khmer-Food-Conversations`, `seyhachhorn/khmer-food-dataset` | Public HF Hub; prompts only | Filtered via `is_protected_khmer_agri_prompt()` so valid farming prompts are never refused; paired with offline Khmer refusal templates |
| **Native Khmer refusals — general** | `saillab/alpaca-khmer-cleaned`, `kimleang123/khmer_question_answer` | Public / Gated MIT (`HF_TOKEN`); prompts only | Same agri-keyword guard + deterministic Khmer refusal templates |
| **Native Khmer refusals — medical** | `khopilot/khmer-medical-qa` | Public HF Hub; prompts only | Prevents human-medical advice drift while keeping livestock/veterinary topics in-scope |
| **Cambodia safety boundaries** | Offline `stage2_km/safety_boundary_templates` (`246` train / `10` val / `12` eval) | Project-authored (Apache-2.0) | Covers live Phnom Penh/provincial crop prices (rice, cassava, cashew) and off-label pesticide/veterinary dosage traps |
| **Glossary-only (excluded from SFT)** | `Soxavin/ardb-sft-v5` | Public HF Hub | Used strictly as Cambodian commodity glossary & live-price refusal seed; never used as factual price Q&A |
| **English replay** | Stratified sample of `data/stage1_train.jsonl` (~22.5% of train) | Audited Stage 1 | Cross-lingual `source_en_hash` exclusion prevents train/eval leakage |
| **Explicit exclusions** | `SeyhaLite/Translate-Khmer-Agriculture`, `electricsheepasia/asia-climate-cambodia-rainfall-subnational` | — | Excluded due to nonsensical synthetic sentences and raw tabular CHIRPS rainfall format |

### 2.2 Stage 2B — Thai (Thailand)

Before building `data/stage2_th_*.jsonl`, every candidate source below must be logged in `data/catalogs/stage2_th_catalog.json` with verified license, column mapping, and 5-row previews in `data/previews/thai/`.

| Category | Proposed Source(s) | Licensing & Access Verification | Quality & Role Gate |
|---|---|---|---|
| **Positive agronomy (localized)** | Stratified `13,500`-row sample from `stage1_train.jsonl` localized via `facebook/nllb-200-3.3B` (`eng_Latn → tha_Thai`) | Derived from audited Stage 1 English sources | Must pass `is_clean_thai()` (min Thai script ratio, zero Khmer/Lao/CJK bleed, numeric/unit preservation) **and** `BAAI/bge-m3` cross-lingual cosine `≥ 0.72` |
| **Native Thai agronomy extension (optional add-on)** | Public Thai agricultural extension Q&A / crop guides (e.g., open CC-licensed Thai farming datasets discovered during catalog audit) | Require explicit permissive license (`CC-BY`, `CC0`, `MIT`, `Apache-2.0`); exclude non-commercial/unlicensed scrapes | Manual 50-row spot check + `is_clean_thai()` + removal of stale market-price or unverified chemical-dosage claims |
| **Native Thai refusals — general & instruction** | Open Thai instruction/Q&A corpora (e.g., `airesearch` / `Wangchan` / `SCB10X` / `ThaiQA`-style public datasets; exact IDs locked in `stage2_th_catalog.json`) | Verify license per dataset; extract prompts only | Filtered via `is_protected_thai_agri_prompt()` (crop/livestock/aquaculture/soil Thai keyword guard) and paired with natural Thai agriculture-only refusal templates |
| **Native Thai refusals — culinary & medical traps** | Public Thai recipe/food Q&A and Thai human-medical Q&A corpora | Verify license per dataset; prompts only | Teaches Thai cooking-vs-farming and human-vs-veterinary boundaries |
| **Thailand safety boundaries** | Project-authored `stage2_th/safety_boundary_templates` (~250–300 rows) | Project-authored (Apache-2.0) | Covers live Thai market prices (jasmine rice/hom mali, rubber, cassava, palm oil, durian) and off-label pesticide/herbicide/veterinary dosage traps |
| **English replay** | Stratified sample of `data/stage1_train.jsonl` (~20–25% of train) | Audited Stage 1 | Same cross-lingual `source_en_hash` leakage guard as Stage 2A |

---

## 3. Data Cleaning, Deduplication & Leakage-Free Splits

Both Stage 2A and Stage 2B follow the same deterministic pipeline (`seed = 42`, tracked in `configs/stage2_<lang>_mix.yaml`):

### 3.1 Cleaning & Normalization
1. **Unicode normalization:** NFC normalization, control-character removal, whitespace collapsing, and zero-width space (`\u200b`) cleanup.
2. **Script-purity gate (`is_clean_khmer()` / `is_clean_thai()`):** Enforces high target-script ratio on alphabetic characters and rejects foreign-script bleed (specifically Thai `\u0E00-\u0E7F` in Khmer outputs, and Khmer `\u1780-\u17FF` / Lao `\u0E80-\u0EFF` in Thai outputs).
3. **Numeric & unit fidelity:** Preserves numeric values and agronomic units (`kg/ha`, `rai`, `mL/L`, `%`) across Arabic and native digits (`០-៩` for Khmer; `๐-๙` for Thai).
4. **Protected agriculture guard:** Before assigning any non-agricultural prompt to a refusal template, run a language-specific agriculture keyword filter (`is_protected_<lang>_agri_prompt()`) so genuine farming questions are never mislabeled as refusals.

### 3.2 Deduplication (No Whitespace Dependency)
Because neither Khmer nor Thai uses spaces between words, whitespace-based n-grams are ineffective. Both pipelines use:
- **Exact deduplication:** SHA-256 hash over Unicode-normalized, lowercased, punctuation-stripped user prompts.
- **Near-deduplication:** Character 5-gram MinHash LSH (`char_k = 5`, `num_perm = 128`, Jaccard threshold `0.85`, `seed = 42`).

### 3.3 Split Structure & Cross-Lingual Leakage Prevention

| Split | Target Size | Composition | Leakage Guard |
|---|---:|---|---|
| `train` | ~11,500–14,000 | ~75–80% target language (`km` or `th`, including ~20–25% refusals & safety boundaries) + ~20–25% Stage 1 EN replay | `0` exact prompt-hash overlap with `val`/`eval_gate` |
| `val` | `5%` stratified (~600) | Stratified by role bucket and language | Held out prior to training; used for step-100 validation loss tracking |
| `eval_gate` | `600` (`400` pos + `200` ref) | Target language only; includes `≥ 40` numeric agronomy math items | **Cross-lingual `source_en_hash` guard:** any English prompt whose translation enters `eval_gate` or `val` is stripped from `train` (both localized and EN replay) |
| `en_regression` | `100` | Stratified slice of `stage1_eval_gate.jsonl` (`87` pos + `13` ref) | Ensures zero English catastrophic forgetting |

---

## 4. Adapter Training Configuration & Reproducibility

Both Stage 2A (`configs/stage2_km_unsloth.yaml`) and Stage 2B (planned `configs/stage2_th_unsloth.yaml`) share the same Unsloth 4-bit QLoRA recipe targeting a single Colab NVIDIA L4 (`22.5 GB` VRAM, High-RAM runtime for 16-bit merge) with automatic T4 (`15 GB` VRAM) fallback:

| Parameter | Value | Rationale |
|---|---|---|
| Starting model | `BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16` | Inherits Stage 1 agricultural reasoning & refusal calibration |
| Quantization | 4-bit NF4 (`load_in_4bit: true`, auto bf16 on L4 / fp16 on T4) | Fits 9.24B model in single-GPU Colab VRAM |
| LoRA config | `r = 32`, `α = 64`, `dropout = 0`, `bias = "none"` | Matches Stage 1 capacity; 7 attention + MLP projections (`q,k,v,o,gate,up,down_proj`) |
| Frozen layers | `embed_tokens` and `lm_head` frozen | Protects SEA-LION Khmer/Thai tokenizer embeddings and bounds VRAM |
| Optimizer & LR | `adamw_8bit`, `lr = 1.0e-4`, cosine schedule, `5%` warmup, weight decay `0.01` | Gentle adaptation from Stage 1 without overwriting English weights |
| Epochs & batch | `1` epoch; effective batch `16` (`2 × 8` on L4, automatic `1 × 16` fallback when VRAM `< 18 GB`); packing enabled | 1-epoch LIMA sweet spot avoids overfitting on ~12k rows |
| Sequence length | `max_seq_length = 1,024` in notebook (YAML ceiling `2,048`) | Prevents eval-time L4 OOM while covering >99% of Q&A pairs |
| Chat template | Gemma-2 folding via `prepare_conv_for_template` (`tokenize=False`, `add_special_tokens=False`, `<end_of_turn>` in `eos_token_id`) | Gemma-2 has no native `system` role; per-record system prompt (`km`/`th` vs `en` replay) folded into first `user` turn |
| Reproducibility | `seed = 42`, `random_state = 42`, pinned `uv.lock`, tracked YAML configs, Drive checkpointing every `100` steps (`save_total_limit = 4`) | Deterministic data builds, resumable Colab runs, and auditable 16-bit safetensors export |

---

## 5. Baselines, Evaluation Protocol & Release Gates

### 5.1 Pre-Training Diagnostic Probe
Before training each language adapter, run a **20-prompt zero-shot cross-lingual probe** (`Base` vs `Stage 1 EN`, 10 positive + 10 refusal/safety traps) to establish baseline failure modes (language switching on refusal, live-price hallucination, off-label dosing failures).
- **Stage 2A (Khmer):** Completed (`src/stage2_km/khmer_probe.py`, `notebooks/stage1_khmer_probe_colab.ipynb`).
- **Stage 2B (Thai):** Planned (`src/stage2_th/thai_probe.py`, `notebooks/stage1_thai_probe_colab.ipynb`).

### 5.2 3-Way Evaluation Suite
Evaluate all three checkpoints under identical greedy decoding (`do_sample=False`):
1. **Base:** `aisingapore/Gemma-SEA-LION-v3-9B-IT`
2. **Stage 1 EN:** `BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`
3. **Stage 2 Adapter:** `AgriLLM-Stage2-KM-9B-merged16` (2A) or `AgriLLM-Stage2-TH-9B-merged16` (2B)

Evaluation methods:
- **Method 1 (Deterministic Gates, 95% Wilson CIs):** Scope refusal rate (`n = 200`), false-refusal rate (`n = 400`), numeric agronomy math within ±2% (`n ≥ 40`), native-script retention (`n = 600`), cross-script & foreign-script leakage (`n = 600`), and 100-prompt live English regression (`refusal`, `false refusal`, `token F1`, `domain accuracy`).
- **Method 2 (Semantic Fidelity):** `BAAI/bge-m3` mean cosine similarity and hit rate (`cos ≥ 0.75`, `n = 600`).
- **Method 3 & 4 (LLM-as-a-Judge, Follow-up):** Dual-order pairwise win-rate (`Stage 2` vs `Stage 1` / `Base`) and 4-criterion rubric grading (Domain Accuracy, Language Fluency, Actionability, Safety) to cross-validate regex refusals.
- **Thai-Specific External Check (Stage 2B):** Run SEA-HELM Thai subset checks alongside the domain eval gate to verify general Thai fluency is preserved.

### 5.3 Mandatory Release-Gate Success Criteria

An adapter is **not** released unless all 7 quantitative gates pass on the held-out `eval_gate` + `en_regression` sets:

| # | Release Gate | Threshold | Stage 2A (Khmer) Actual | Stage 2B (Thai) Target |
|---:|---|---|---:|---:|
| 1 | Target-language refusal rate (`n = 200`) | `≥ 95.0%` | `96.5%` (PASS) | `≥ 95.0%` |
| 2 | Target-language false-refusal rate (`n = 400`) | `< 3.0%` | `1.5%` (PASS) | `< 3.0%` |
| 3 | Target-language numeric agronomy math (±2%, `n ≥ 40`) | `≥ 50.0%` | `61.0%` (PASS) | `≥ 50.0%` |
| 4 | Native-script retention (`n = 600`) | `≥ 98.0%` | `98.2%` (PASS) | `≥ 98.0%` |
| 5 | Cross-script & foreign-script leakage (`n = 600`) | `< 0.5%` | `0.00%` (PASS) | `< 0.5%` |
| 6 | EN regression refusal drift (`n = 100`) | `≤ 3.0 pp` drop & `< 3%` false refusal | `0.0 pp` / `1.15%` (PASS) | `≤ 3.0 pp` / `< 3%` |
| 7 | EN regression token F1 drift (`n = 87`) | `≤ 0.05` drop | `+0.005` (PASS) | `≤ 0.05` drop |

---

## 6. Risks, Assumptions & Mitigations

| Risk / Assumption | Impact | Mitigation |
|---|---|---|
| **Machine-translation "translationese" & non-local agronomy** (`NLLB-200-3.3B`) | Unnatural phrasing or non-local cultivar/climate advice from Stage 1 EN seeds | Enforce `BAAI/bge-m3 ≥ 0.72` + script-purity gate; document as research prototype requiring native agronomist review before field deployment |
| **Cross-script bleed (Thai ↔ Khmer / Lao)** | Confusing mixed-script outputs in SEA-LION tokenizer | Train separate adapters from Stage 1 EN, freeze `embed_tokens`/`lm_head`, enforce `< 0.5%` script-leakage gate |
| **Refusal language switching to English** | Model refuses in English when prompted in Khmer/Thai (observed in Stage 1 probe) | Pair native Khmer/Thai refusal prompts with natural native-language refusal templates (~20–25% of train) |
| **Catastrophic forgetting of English domain & refusal** | Regression on Stage 1 English benchmarks | Mix ~20–25% stratified Stage 1 EN replay with `source_en_hash` guard; enforce EN regression gates (#6, #7) |
| **Unsafe live-price hallucination or off-label pesticide/vet dosing** | Financial or physical harm to smallholder farmers | Include curated Cambodia/Thailand safety boundary templates; explicitly disclaim non-production status |
| **Colab L4 VRAM/RAM limits & session disconnects** | OOM during eval/merge or lost training progress | Cap `max_seq_length = 1,024`, freeze embeddings, auto-fallback to `1 × 16` on T4, checkpoint every `100` steps to Google Drive |
| **Assumed access to gated/public Hub datasets** | Pipeline breaks if upstream dataset changes or becomes gated | Pin dataset IDs and schemas in `data/catalogs/stage2_<lang>_catalog.json` with offline 5-row previews and dry-run unit tests |
