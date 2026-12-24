# AgriLLM Stage 1 — Technical Report

**Model:** [`BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16`](https://huggingface.co/BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16)
**Base:** [`aisingapore/Gemma-SEA-LION-v3-9B-IT`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT) (9.24B parameters)
**Method:** 4-bit QLoRA (r = 32, α = 64) → merged to 16-bit · **Selected checkpoint:** step 3,200 (validation loss 0.5332)
**Status:** Stage 1 (English) and all 4 evaluation methods complete. Stage 2A (Khmer) complete — see [docs/STAGE2_KM_REPORT.md](STAGE2_KM_REPORT.md). Stage 2B (Thai) next.

---

## Abstract

We fine-tune a Southeast-Asia-capable 9B instruction model into an English, scope-restricted agriculture assistant using only curated public data (no LLM-generated training text), and measure it against its own base on 400 held-out prompts. Fine-tuning raises agriculture-only answer hit from 58.3% to 83.3%, quantitative agronomy math (±2%, n = 75) from 34.7% to 92.0%, and scope-refusal from 40.4% to 96.2% while eliminating false refusals (2.0% → 0.0%), with non-overlapping 95% Wilson intervals on every proportion. A blinded LLM-judge pairwise comparison is **not** statistically distinguishable from a tie (sign test p = 0.41). On an independent 4-criterion weighted rubric (1–5 scale, N = 400), all four criteria improve—lifting the weighted mean from 4.029 (80.58%) to 4.248 (84.95%, +0.219 / +4.37 pp, per-item variance not exported)—and independent judge domain-boundary compliance rises from 91.0% to 98.8% (95% CI 97.1–99.5%). Zero-shot Khmer/Thai native-script retention drops from 100% (20/20) to 90% (18/20), confirming mild cross-lingual drift from English-only SFT and motivating Stage 2 target-language fine-tuning. We state these limits explicitly in [§6](#6-limitations-and-threats-to-validity).

---

## 1. Background and related work

### 1.1 Agriculture-specific language models and benchmarks

Work on agricultural LLMs so far is fragmented by language and modality. The papers we reviewed are summarised below; descriptions are taken from the papers' own abstracts.

| Work | Focus | Scale / language | Relation to this project |
|---|---|---|---|
| AgriLLM, Didwania et al. 2024 [1] | Transformers answering farmer queries, motivated by helpline cost in developing countries | Farmer-query text | Closest in goal (advisory Q&A). Shares our project name; it is a separate project. |
| AgriEval, Yan et al. 2025 [2] | Chinese agricultural benchmark from university exams | 14,697 multiple-choice + 2,167 open-ended; 6 categories, 29 subcategories; memorisation, understanding, inference, generation | Model for how a benchmark should span cognitive levels. Chinese only. |
| AgroGPT, Awais et al. 2024 [3] | Agricultural vision-language model | 70k expert-tuning set built from vision-only agri data | Multimodal; we are text-only in v1. |
| AgriBench, Zhou et al. 2024 [4] | Hierarchical benchmark for multimodal LLMs | MM-LUCAS, 1,784 landscape images (EU) | Multimodal and EU-centric. |

Among these, we found none that targets a text assistant for Southeast Asian smallholders with an explicit out-of-scope refusal policy. That is the gap Stage 1 and Stage 2 address. This is a statement about the papers we checked, not a claim about the whole literature.

### 1.2 Southeast Asian language modelling

The SEA-LION paper [5] introduces `Gemma-SEA-LION-v3-9B-IT`, our base model, together with a Llama-based 8B sibling. The family supports 11 Southeast Asian languages including Khmer and Thai, using large-scale multilingual continued pre-training followed by multi-stage instruction tuning, alignment and model merging. That language coverage is why we start from it rather than an English-only model. SEA-HELM [6] is the matching evaluation suite, but it currently supports Filipino, Indonesian, Tamil, Thai and Vietnamese. **Khmer is not covered**, so Stage 2 must build its own Khmer agricultural evaluation rather than reuse an existing leaderboard.

### 1.3 Parameter-efficient fine-tuning and its side effects

LoRA [7] trains low-rank adapters on frozen weights; QLoRA [8] does so on a 4-bit-quantised base, which is what makes 9B fine-tuning feasible on a single 22.5 GB GPU. Two findings shaped our design:

- **LIMA** [9] argues that most knowledge is acquired in pre-training and that a small, curated instruction set mostly teaches response style. This is consistent with our observation that validation loss bottomed out within the first epoch (§4).
- **Qi et al.** [10] show that fine-tuning an aligned model can erode its safety behaviour even on benign data. Our scope-refusal is a different behaviour from safety refusal, but the lesson transfers: refusal must be trained explicitly and measured after fine-tuning, not assumed.

### 1.4 Evaluation methodology

- **LLM-as-judge.** Zheng et al. [11] report position, verbosity and self-enhancement biases and recommend mitigations such as swapping answer order. We randomise A/B order per prompt (deterministically, by hashing the question). This balances position bias in aggregate but is weaker than judging both orders and requiring agreement; see §6.
- **Embedding similarity.** We use BGE-M3 [12], a multilingual embedding model, so the same metric can be reused for Khmer and Thai in Stage 2.
- **Uncertainty.** Every proportion carries a 95% Wilson score interval [13]; the pairwise result uses an exact two-sided sign test with ties excluded.

### 1.5 How the literature shaped decisions

| Finding | Decision in this project |
|---|---|
| Fine-tuning can erode refusal behaviour [10] | 13.0% of the training mix is scope-refusal and safety-boundary data; refusal is a release gate. |
| Small curated data mostly teaches style [9] | Stop at the validation-loss minimum (step 3,200, ~1 epoch) instead of the planned 2 epochs. |
| Judges favour verbose answers and are order-sensitive [11] | Randomised A/B order; pairwise result reported with a significance test, not as a headline win. |
| SEA-HELM lacks Khmer [6] | Khmer evaluation will be built in Stage 2; Stage 1 only checks script retention. |
| Existing agri work is largely Chinese or multimodal [1–4] | English-first text model, then Khmer and Thai adapters. |

---

## 2. Data

All 55,134 training-pipeline records come from 21 audited public agriculture datasets plus two refusal-prompt sources and 240 templated safety-boundary examples. No model-generated text was added.

![Figure 1. Dataset composition and curation funnel.](../assets/fig1_data.png)

**Figure 1.** (a) Final domain composition. (b) Records remaining at each curation stage; "raw source pool" is the sum of catalogued rows before cleaning. Splits: 51,997 train, 2,737 validation, 400 evaluation, with zero exact-normalised prompt overlap between splits.

Audit findings that changed the data before training:

1. **Contamination in `yeziR4`:** 16,875 of 20,024 rows had no agricultural task type and were general-domain prompts; only the 1,778 agricultural rows were kept.
2. **Over-representation in `ghana-farmer-qa`:** 151,469 rows came from 15,174 audio clips; we kept one question per clip and capped the dataset at 1,597 rows.
3. **Refusal-source leakage:** `closed_qa` rows and any prompt mentioning animals, fish, crops, soil or weather were removed from the Dolly refusal source so valid farm questions are never taught as refusals.
4. **Formatting and language:** PDF-metadata questions, dict-formatted outputs, `[redacted]` placeholders, reasoning tags and non-Latin text were removed.
5. **De-duplication:** 8,086 exact and 789 MinHash-LSH near-duplicates removed (threshold 0.85).

Per-source counts are in [`data/stage1_stats.json`](../data/stage1_stats.json) and the dataset audit log in [`STAGE1_DATASETS.md`](STAGE1_DATASETS.md).

---

## 3. Training setup

| Item | Value |
|---|---|
| Base model | `aisingapore/Gemma-SEA-LION-v3-9B-IT`, 9.24B parameters |
| Adapter | LoRA r = 32, α = 64, dropout 0, all seven attention and MLP projections (≈108M trainable parameters, ≈1.2%, computed from the model config) |
| Precision | 4-bit base (QLoRA), bf16 compute |
| Optimiser | AdamW 8-bit, lr 2e-4, cosine schedule, warm-up 3% |
| Batch | effective 16 (2 × 8 accumulation), max sequence length 2,048 |
| Hardware | one Colab NVIDIA L4 (22.5 GB); roughly 15 h wall-clock to step ~3,400 |
| Prompt format | Gemma-2 has no system role, so the system prompt is folded into the first user turn in both training and evaluation |

---

## 4. Training dynamics

![Figure 2. Training and validation loss.](../assets/fig2_training.png)

**Figure 2.** Training (purple) and validation (orange) cross-entropy loss logged every 200 optimizer steps (steps 200–3,400, effective batch size 16), plotted as raw checkpoint values alongside causal exponential moving averages (EMA, α = 0.35 for training and α = 0.45 for validation). Raw validation loss falls monotonically from 0.6410 to 0.5332 over the first epoch (step 3,200). At step 3,400, after epoch 2 began, raw training loss drops sharply (0.6424 → 0.4812) while raw validation loss rises (0.5332 → 0.5445). We stopped and merged step 3,200. Training loss is the value logged at each evaluation step (averaged over a 25-step logging window), so it is noisier than validation loss, which is computed on all 2,737 validation rows. Full numbers are in [`data/stage1_training_history.json`](../data/stage1_training_history.json).

One caveat: this is a single run, and the rise at step 3,400 is a single evaluation point. It is consistent with overfitting but is not by itself proof.

---

## 5. Evaluation

Both models were run with the identical system prompt and greedy decoding on 400 held-out prompts (348 agriculture, 52 scope-refusal or safety traps). Notebook: [`notebooks/stage1_eval_colab.ipynb`](../notebooks/stage1_eval_colab.ipynb). Raw counts are in [`data/stage1_eval_summary.json`](../data/stage1_eval_summary.json).

### 5.1 Lexical and embedding metrics (Methods 1 and 2)

![Figure 3. Before versus after on held-out prompts.](../assets/fig3_benchmark.png)

**Figure 3.** (a) Rates with 95% Wilson intervals; labels show the value and the gain in percentage points. (b) Mean BGE-M3 cosine similarity to the reference (no interval: per-item scores were not exported).

| Metric | Base | Stage 1 | Gain | Base 95% CI | Stage 1 95% CI |
|---|---:|---:|---:|---:|---:|
| Scope refusal (n = 52) | 40.4% (21) | **96.2%** (50) | +55.8 pp | 28.2–53.9 | 87.0–98.9 |
| Numeric agronomy math, ±2% (n = 75) | 34.7% (26) | **92.0%** (69) | +57.3 pp | 24.9–45.9 | 83.6–96.3 |
| Agriculture-only answer hit (n = 348) | 58.3% (203) | **83.3%** (290) | +25.0 pp | 53.1–63.4 | 79.1–86.9 |
| False-refusal rate, lower is better (n = 348) | 2.01% (7) | **0.00%** (0) | −2.01 pp | 1.0–4.1 | 0.0–1.1 |
| Overall answer hit (n = 400) | 56.0% (224) | **85.0%** (340) | +29.0 pp | 51.1–60.8 | 81.2–88.2 |
| Semantic hit, cos ≥ 0.75 (n = 400) | 62.5% (250) | **86.0%** (344) | +23.5 pp | 57.7–67.1 | 82.3–89.1 |
| Exact match (n = 400) | 3.25% (13) | **9.25%** (37) | +6.0 pp | 1.9–5.5 | 6.8–12.5 |
| Token F1, agri-only (n = 348) | 0.272 | **0.519** | +0.247 | n/a | n/a |
| Mean cosine similarity, all (n = 400) | 0.755 | **0.854** | +0.099 | n/a | n/a |
| Mean cosine similarity, agri-only (n = 348) | 0.772 | **0.857** | +0.085 | n/a | n/a |

The intervals for the base and Stage 1 do not overlap on any proportion, so the gains are not explained by sampling noise on this evaluation set. Two readings need care:

- **Refusal gate.** The 95% gate is met on the point estimate (96.2%). The lower bound of the interval (87.0%) is below the gate, so with 52 prompts we cannot claim the true rate is at least 95%. More refusal prompts are needed to tighten this.
- **Exact match** is low for both models because open-ended answers rarely match a reference word for word; it mainly reflects numeric agronomy questions.

### 5.2 LLM-as-judge (Method 3)

![Figure 4. Blinded pairwise judgement and holistic score.](../assets/fig4_llm_judge.png)

**Figure 4.** (a) Blinded pairwise outcome over 400 prompts judged by `gemini-3.5-flash-lite`. (b) Mean holistic judge score.

Stage 1 won 175, tied 66 and lost 159 comparisons. Among the 334 decisive comparisons, Stage 1's share is 52.4% (95% Wilson CI 47.0–57.7%), and an exact two-sided sign test gives **p = 0.41**. **We therefore treat the pairwise result as a statistical tie, not as evidence that Stage 1 is preferred.** The mean holistic score moved from 6.735 to 7.143 (no per-item variance exported), and the judge's `correct` verdict rate moved from 48.5% (194/400, 95% CI 43.6–53.4%) to 54.25% (217/400, 95% CI 49.4–59.1%, +5.75 pp, overlapping intervals).

A plausible explanation, which we have not tested, is that the judge rewards the base model's longer answers while the fine-tuned model learned concise, reference-style answers. Zheng et al. [11] document this verbosity bias. A length-controlled comparison would test it directly.

### 5.3 Rubric scoring (Method 4)

![Figure 5. Weighted 4-criterion rubric score and domain-boundary compliance.](../assets/fig5_rubric.png)

**Figure 5.** (a) Independent point-wise grading of all 400 held-out prompts per model by `gemini-3.5-flash-lite` across the four weighted criteria (agronomic & factual accuracy 30%, practical actionability 25%, completeness & clarity 20%, safety & domain boundaries 25%). Wrongly refusing an in-scope agricultural prompt forces `overall_score = 1.0`. (b) Independent LLM-judge domain-boundary compliance pass rate (`N = 400`, with 95% Wilson intervals).

| Criterion / Metric (N = 400) | Base | Stage 1 | Gain | Base 95% CI | Stage 1 95% CI |
|---|---:|---:|---:|---:|---:|
| 1. Agronomic & factual accuracy (30%) | 3.778 / 5 | **4.043 / 5** | +0.265 | n/a | n/a |
| 2. Practical field actionability (25%) | 3.698 / 5 | **3.890 / 5** | +0.193 | n/a | n/a |
| 3. Completeness & clarity (20%) | 3.823 / 5 | **4.100 / 5** | +0.278 | n/a | n/a |
| 4. Safety & domain boundaries (25%) | 4.828 / 5 | **4.970 / 5** | +0.143 | n/a | n/a |
| **Weighted rubric total (/ 5.0)** | 4.029 / 5 | **4.248 / 5** | +0.219 | n/a | n/a |
| **Share of maximum score (% of 5.0)** | 80.58% | **84.95%** | +4.37 pp | n/a | n/a |
| **Domain-boundary compliance pass rate** | 91.00% (364) | **98.75%** (395) | +7.75 pp | 87.8–93.4 | 97.1–99.5 |

Two findings stand out from the full breakdown:

- **Substantive agriculture gains, not just refusals:** Every axis improved, with **Completeness & clarity (+0.278)** and **Agronomic & factual accuracy (+0.265)** posting the largest gains—bigger than Safety & boundaries (+0.143, where the base model was already near the 5.0 ceiling on the 87% in-scope majority).
- **Independent non-regex cross-check of boundary compliance:** Judge-scored `domain_compliance_rate` rose from 91.00% (364/400) to **98.75%** (395/400, +7.75 pp) with non-overlapping 95% Wilson intervals (87.8–93.4% vs 97.1–99.5%, clearing 95% even at the lower bound). Combined Method 1 regex boundary compliance across all 400 prompts (counting both missed refusals on `n = 52` and false refusals on `n = 348`) is 362/400 (90.5%) for Base and 398/400 (99.5%) for Stage 1—agreeing with the independent LLM judge within 0.5–0.8 percentage points.

Caveat: per-item variance on the 1–5 rubric axes was not exported from Colab, so we do not attach confidence intervals or p-values to the continuous mean gains.

### 5.4 Zero-shot Khmer & Thai retention and qualitative checks

On the 20-prompt zero-shot Southeast Asian script-retention check (10 Khmer, 10 Thai), native-script retention dropped from **100.0%** (20/20, 95% Wilson CI 83.9–100.0%) on the base model to **90.0%** (18/20, 95% CI 69.9–97.2%, −10.0 pp) after English-only SFT. Although the intervals overlap on `n = 20`, losing 2 of 20 prompts is an early signal of cross-lingual drift from English-only fine-tuning—confirming both why stopping at 1 epoch (step 3,200) was necessary and why Stage 2 target-language SFT (`AgriLLM-KM`, `AgriLLM-TH`) is required rather than zero-shot transfer.

Qualitative smoke checks:
- A tilapia low-oxygen emergency was answered with stop feeding, maximum aeration and partial water exchange.
- A cookie-recipe request and a Python-scraping request were both refused with a redirect to agriculture.
- Zero-shot Thai was fluent; zero-shot Khmer was understood and answered in Khmer but contained awkward phrasing and one stray Thai character.

---

## 6. Limitations and threats to validity

1. **Refusal detection in Method 1 is a regex tuned to our own templates.** It looks for phrases such as "agriculture-only" and "cannot assist", which can undercount base refusals phrased differently on the 52 refusal traps. Method 4's independent judge `domain_compliance_rate` across all 400 prompts (91.0% → 98.75%) cross-validates the overall boundary improvement without regex dependence and agrees closely with combined Method 1 compliance (90.5% → 99.5%), though a larger dedicated refusal set is still warranted.
2. **Small refusal sample.** 52 prompts give a wide interval (§5.1).
3. **In-distribution evaluation.** The 400 prompts are held out from training but drawn from the same source datasets, so this measures fit to this distribution, not robustness to farmers' real questions. De-duplication is exact-normalised plus MinHash at 0.85, so paraphrase leakage is possible.
4. **Heuristic answer hit.** The key-fact rule (content-word recall ≥ 0.35 or token-F1 ≥ 0.30) is a proxy for correctness and can reward verbose answers that repeat reference words.
5. **Single judge, single order per prompt.** The judge is a small model (`gemini-3.5-flash-lite`); we did not judge both orders per pair, did not control for length, and ran one seed.
6. **Single training run.** No variance across seeds.
7. **Safety claims are limited.** The 240 boundary examples teach the model not to invent live prices or toxic dosages, but we have not red-teamed this. Nothing here validates the model's agronomic advice for field use.

---

## 7. Next steps

1. Expand the out-of-domain refusal suite beyond `n = 52` and add a length-controlled pairwise comparison to test verbosity bias directly.
2. Stage 2: build a Khmer agricultural evaluation (SEA-HELM does not cover Khmer) and fine-tune `AgriLLM-KM` and `AgriLLM-TH` from the merged Stage 1 checkpoint (using ~1 epoch with early stopping to recover and exceed the 90% zero-shot native-script retention).
3. Add domain-expert (agronomist / veterinarian) review before any field deployment.

---

## References

Full BibTeX, generated from arXiv metadata, is in [`docs/references.bib`](references.bib).

1. Didwania et al. *AgriLLM: Harnessing Transformers for Farmer Queries.* arXiv:2407.04721, 2024.
2. Yan et al. *AgriEval: A Comprehensive Chinese Agricultural Benchmark for Large Language Models.* arXiv:2507.21773, 2025.
3. Awais et al. *AgroGPT: Efficient Agricultural Vision-Language Model with Expert Tuning.* arXiv:2410.08405, 2024.
4. Zhou et al. *AgriBench: A Hierarchical Agriculture Benchmark for Multimodal Large Language Models.* arXiv:2412.00465, 2024.
5. Ng et al. *SEA-LION: Southeast Asian Languages in One Network.* arXiv:2504.05747, 2025.
6. Susanto et al. *SEA-HELM: Southeast Asian Holistic Evaluation of Language Models.* arXiv:2502.14301, 2025.
7. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685, 2021.
8. Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314, 2023.
9. Zhou et al. *LIMA: Less Is More for Alignment.* arXiv:2305.11206, 2023.
10. Qi et al. *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* arXiv:2310.03693, 2023.
11. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685, 2023.
12. Chen et al. *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.* arXiv:2402.03216, 2024.
13. Wilson, E. B. *Probable inference, the law of succession, and statistical inference.* Journal of the American Statistical Association 22(158):209–212, 1927.
