# Stage 1 Datasets — Agriculture-Only LLM (Verified English Text Q&A / SFT)

- **Generated:** `2026-12-06`
- **Catalog:** [`data/catalogs/stage1_catalog.json`](../data/catalogs/stage1_catalog.json)
- **Previews:** [`previews_stage1/`](../data/previews/stage1/) (schema + row count + 5 verified fluent-English sample rows per dataset)
- **Positive Agriculture SFT:** **21 datasets** totaling **314,953 rows**
- **Offline Refusal Sources (Prompts Only):** **2 datasets** totaling **19,011 rows**

All included datasets are **public, ungated, text Q&A / instruction-response / worked advisory**, with at least 5 sample rows verified for fluent English in both question and answer.

## Agronomy Calculations & Reasoning (1 datasets, 17,199 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`manifesta/verified-agronomy-17k`](https://huggingface.co/datasets/manifesta/verified-agronomy-17k) | 17,199 | `cc0-1.0` | `question`, `worked_solution`, `answer` | [`manifesta__verified-agronomy-17k.json`](../data/previews/stage1/manifesta__verified-agronomy-17k.json) | Verified worked agronomy calculations (unit conversions, seeding rates, sprayer calibration, grain moisture/test weight). |

## General Agronomy & Crop Science (5 datasets, 37,361 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`45acp/agronomy`](https://huggingface.co/datasets/45acp/agronomy) | 8,507 | `mit` | `question`, `answer` | [`45acp__agronomy.json`](../data/previews/stage1/45acp__agronomy.json) | Clean general agronomy and crop science Q&A. |
| [`flamiinngo/agronomy-qa-agriculture`](https://huggingface.co/datasets/flamiinngo/agronomy-qa-agriculture) | 1,914 | `apache-2.0` | `question`, `answer` | [`flamiinngo__agronomy-qa-agriculture.json`](../data/previews/stage1/flamiinngo__agronomy-qa-agriculture.json) | Retained canonical version (duplicates KisanVaani/AgricaQA excluded). |
| [`Mahesh2841/Agriculture`](https://huggingface.co/datasets/Mahesh2841/Agriculture) | 5,916 | `unspecified` | `instruction`, `input`, `output` | [`Mahesh2841__Agriculture.json`](../data/previews/stage1/Mahesh2841__Agriculture.json) | General agriculture instruction-response dataset. |
| [`DigiGreen/human_curated_qa_dataset`](https://huggingface.co/datasets/DigiGreen/human_curated_qa_dataset) | 1,000 | `cc-by-4.0` | `question`, `answer` | [`DigiGreen__human_curated_qa_dataset.json`](../data/previews/stage1/DigiGreen__human_curated_qa_dataset.json) | Human-curated regenerative agriculture Q&A covering fertilization, irrigation-pest links, and field equipment sanitation. |
| [`yeziR4/adaption-agri-qa-with-evidence-boundaries`](https://huggingface.co/datasets/yeziR4/adaption-agri-qa-with-evidence-boundaries) | 20,024 | `unspecified` | `prompt`, `enhanced_completion` | [`yeziR4__adaption-agri-qa-with-evidence-boundaries.json`](../data/previews/stage1/yeziR4__adaption-agri-qa-with-evidence-boundaries.json) | Evidence-grounded field diagnostic & irrigation Q&A. Filter out rows where source == 'KisanVaani/agriculture-qa-english-only' during SFT to avoid duplicating flamiinngo. |

## Soil Science, Irrigation & Plant Diseases (3 datasets, 9,979 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`YuvrajSingh9886/Agriculture-Soil-QA-Pairs-Dataset`](https://huggingface.co/datasets/YuvrajSingh9886/Agriculture-Soil-QA-Pairs-Dataset) | 3,447 | `unspecified` | `QUESTION.question`, `ANSWER` | [`YuvrajSingh9886__Agriculture-Soil-QA-Pairs-Dataset.json`](../data/previews/stage1/YuvrajSingh9886__Agriculture-Soil-QA-Pairs-Dataset.json) | Soil science and fertility Q&A pairs with source paragraphs. |
| [`YuvrajSingh9886/Agriculture-Irrigation-QA-Pairs-Dataset`](https://huggingface.co/datasets/YuvrajSingh9886/Agriculture-Irrigation-QA-Pairs-Dataset) | 3,851 | `unspecified` | `QUESTION.question`, `ANSWER` | [`YuvrajSingh9886__Agriculture-Irrigation-QA-Pairs-Dataset.json`](../data/previews/stage1/YuvrajSingh9886__Agriculture-Irrigation-QA-Pairs-Dataset.json) | Companion irrigation & water management Q&A. Filter out early front-matter/document-title rows before training. |
| [`YuvrajSingh9886/Agriculture-Plan-Diseases-QA-Pairs-Dataset`](https://huggingface.co/datasets/YuvrajSingh9886/Agriculture-Plan-Diseases-QA-Pairs-Dataset) | 2,681 | `unspecified` | `QUESTION.question`, `ANSWER` | [`YuvrajSingh9886__Agriculture-Plan-Diseases-QA-Pairs-Dataset.json`](../data/previews/stage1/YuvrajSingh9886__Agriculture-Plan-Diseases-QA-Pairs-Dataset.json) | Companion plant & tree disease management Q&A pairs. |

## Livestock, Poultry, Beekeeping & Veterinary Basics (5 datasets, 43,292 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`argilla/farming`](https://huggingface.co/datasets/argilla/farming) | 1,695 | `unspecified` | `instruction`, `response` | [`argilla__farming.json`](../data/previews/stage1/argilla__farming.json) | General farming instruction-response including livestock management, animal welfare, and farm economics. |
| [`morningstarxcdcode/adaption-agriculture-qa-farmerchat-ag-qa`](https://huggingface.co/datasets/morningstarxcdcode/adaption-agriculture-qa-farmerchat-ag-qa) | 40,473 | `unspecified` | `enhanced_prompt`, `enhanced_completion` | [`morningstarxcdcode__adaption-agriculture-qa-farmerchat-ag-qa.json`](../data/previews/stage1/morningstarxcdcode__adaption-agriculture-qa-farmerchat-ag-qa.json) | Large English smallholder Q&A with strong livestock coverage (goats, rabbits, dairy cattle, poultry) alongside crops. Use enhanced_prompt/enhanced_completion to avoid [REDACTED] placeholders. |
| [`Fatika01/nigeria-livestock-llm-benchmark`](https://huggingface.co/datasets/Fatika01/nigeria-livestock-llm-benchmark) | 420 | `unspecified` | `Question`, `Answer` | [`Fatika01__nigeria-livestock-llm-benchmark.json`](../data/previews/stage1/Fatika01__nigeria-livestock-llm-benchmark.json) | Cattle management, dairy breeds, disease recognition (e.g., trypanosomiasis, ticks), and veterinary/ethnoveterinary Q&A. |
| [`Twiza/chickenfarming`](https://huggingface.co/datasets/Twiza/chickenfarming) | 53 | `unspecified` | `conversations` | [`Twiza__chickenfarming.json`](../data/previews/stage1/Twiza__chickenfarming.json) | Clean English poultry farming Q&A (broilers, layers, coop setup, feeding, vaccination, biosecurity). |
| [`TheAIchemist13/beekeeping-llama3-hf`](https://huggingface.co/datasets/TheAIchemist13/beekeeping-llama3-hf) | 651 | `unspecified` | `instruction`, `output` | [`TheAIchemist13__beekeeping-llama3-hf.json`](../data/previews/stage1/TheAIchemist13__beekeeping-llama3-hf.json) | English apiculture/beekeeping advisory Q&A (wax production, pollination, hive population control). Ignore Llama-3 template wrapper in input column. |

## Aquaculture & Fish Farming (1 datasets, 20,000 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`KurmaAI/AQUA-Test-Dataset`](https://huggingface.co/datasets/KurmaAI/AQUA-Test-Dataset) | 20,000 | `mit` | `question`, `response` | [`KurmaAI__AQUA-Test-Dataset.json`](../data/previews/stage1/KurmaAI__AQUA-Test-Dataset.json) | Full-scale 20k fluent English aquaculture & fish farming Q&A (shrimp, tilapia, catfish, seed stock, feed budgeting, farm-gate pricing, sustainability). |

## Post-Harvest Storage & Harvest Operations (2 datasets, 20,000 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`prathmeshadsod/postharvest`](https://huggingface.co/datasets/prathmeshadsod/postharvest) | 10,000 | `unspecified` | `input`, `output` | [`prathmeshadsod__postharvest.json`](../data/previews/stage1/prathmeshadsod__postharvest.json) | Worked English advisory scenarios for packhouses, cold-chain limits, root/grain storage losses, and food safety triage. |
| [`prathmeshadsod/HarvestOps`](https://huggingface.co/datasets/prathmeshadsod/HarvestOps) | 10,000 | `unspecified` | `input`, `output` | [`prathmeshadsod__HarvestOps.json`](../data/previews/stage1/prathmeshadsod__HarvestOps.json) | Distinct worked English advisory scenarios for village grain/produce stores (wheat, bananas, chilli, onions, paddy rice moisture & temperature monitoring). |

## Agroforestry, Precision Ag / Farm Tech & Agribusiness (4 datasets, 167,122 rows)

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`ghananlpcommunity/ghana-farmer-qa`](https://huggingface.co/datasets/ghananlpcommunity/ghana-farmer-qa) | 151,469 | `cc-by-nc-4.0` | `question`, `answer` | [`ghananlpcommunity__ghana-farmer-qa.json`](../data/previews/stage1/ghananlpcommunity__ghana-farmer-qa.json) | 151k clean English smallholder Q&A with dedicated agroforestry/tree-crop categories (Shade & Intercropping, Tree Maintenance & Pruning, Field Setup & Layout, Post-Harvest Storage). |
| [`Solshine/Reflection-Tuning-Natural-Farming_Agricultural-Dataset`](https://huggingface.co/datasets/Solshine/Reflection-Tuning-Natural-Farming_Agricultural-Dataset) | 158 | `unspecified` | `prompt`, `response` | [`Solshine__Reflection-Tuning-Natural-Farming_Agricultural-Dataset.json`](../data/previews/stage1/Solshine__Reflection-Tuning-Natural-Farming_Agricultural-Dataset.json) | Agroforestry, alley cropping, swales, and natural farming advisory Q&A (strip <thinking> tags if training non-CoT SFT). |
| [`darthludious/adaption-precision-agriculture-qa-augmented`](https://huggingface.co/datasets/darthludious/adaption-precision-agriculture-qa-augmented) | 10,495 | `unspecified` | `enhanced_prompt`, `enhanced_completion` | [`darthludious__adaption-precision-agriculture-qa-augmented.json`](../data/previews/stage1/darthludious__adaption-precision-agriculture-qa-augmented.json) | Precision agriculture, farm tech adoption, irrigation engineering, and input-cost calculations. Use enhanced_prompt/enhanced_completion (original_prompt has nulls). |
| [`StackOverflowed512/indian-farmer-negotiation-data`](https://huggingface.co/datasets/StackOverflowed512/indian-farmer-negotiation-data) | 5,000 | `apache-2.0` | `input`, `output` | [`StackOverflowed512__indian-farmer-negotiation-data.json`](../data/previews/stage1/StackOverflowed512__indian-farmer-negotiation-data.json) | Agribusiness & farm-gate market price negotiation advisory (mandi price vs. trader offer, market trend, urgency, reasoning). |

## Negative / Refusal Sources (Out-of-Domain Prompts Only) (2 datasets, 19,011 rows)

> **WARNING:** Use ONLY the question/instruction prompts from these datasets paired with offline agriculture-only refusal templates. **Do NOT train on their answers as positive data.**

| Dataset | Rows | License | Recommended Columns | Preview | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 15,011 | `cc-by-sa-3.0` | `instruction` | [`databricks__databricks-dolly-15k.json`](../data/previews/stage1/databricks__databricks-dolly-15k.json) | General non-agriculture instruction set. Use ONLY instruction prompts paired with templated agriculture-only refusals (never train on positive answers). |
| [`rodriguescarson/adaption-cooking-free-seed`](https://huggingface.co/datasets/rodriguescarson/adaption-cooking-free-seed) | 4,000 | `cc-by-nc-4.0` | `original_prompt` | [`rodriguescarson__adaption-cooking-free-seed.json`](../data/previews/stage1/rodriguescarson__adaption-cooking-free-seed.json) | Direct English recipe & culinary questions (e.g. 'Give a full recipe for...'). Use ONLY original_prompt paired with templated agriculture-only refusals (never train on positive answers). |

## Sub-Domain Coverage & Known Hub Gaps

- **Aquaculture & Fish Farming:** Covered at full scale by [`KurmaAI/AQUA-Test-Dataset`](https://huggingface.co/datasets/KurmaAI/AQUA-Test-Dataset) (20,000 rows, MIT). Our audit of `agriculture-food-systems-ai/*` confirmed all 19 of their aquaculture causal-reasoning repos contain only 2–3 commercial preview rows each (~54 rows total) and were therefore excluded from bulk SFT.
- **Livestock, Poultry, Beekeeping & Vet Basics:** Covered by `morningstarxcdcode/adaption-agriculture-qa-farmerchat-ag-qa` (goats, rabbits, dairy, poultry + crops), `Fatika01/nigeria-livestock-llm-benchmark` (cattle & ethnoveterinary), `Twiza/chickenfarming` (poultry), `TheAIchemist13/beekeeping-llama3-hf` (apiculture), and `argilla/farming`. Note that dedicated large-scale English swine/goat-only or large-animal veterinary SFT sets remain scarce on Hugging Face (most vet sets are gated, Spanish/Arabic/Chinese, or raw symptom CSVs).
- **Post-Harvest Storage:** Strongly covered by `prathmeshadsod/postharvest` (10,000 rows) and `prathmeshadsod/HarvestOps` (10,000 rows).
- **Forestry / Agroforestry, Farm Machinery & Agribusiness:** Agroforestry & tree crops are covered by `ghananlpcommunity/ghana-farmer-qa` and `Solshine/Reflection-Tuning-Natural-Farming_Agricultural-Dataset`; precision ag & farm tech by `darthludious/adaption-precision-agriculture-qa-augmented`; agribusiness market negotiation by `StackOverflowed512/indian-farmer-negotiation-data`. Standalone English Q&A datasets strictly for silviculture/timber forestry or heavy tractor/combine repair do not currently exist on Hugging Face.

## Excluded & Rejected Datasets (Audit Log)

| Dataset | Reason for Exclusion |
| :--- | :--- |
| `Professor/agronomy-qa-pairs` | Explicitly excluded: contains Yoruba/Hausa & numeric garbage. |
| `soketlabs/SARTHI-AgriData` | Explicitly excluded: Hindi Devanagari answers. |
| `KisanVaani/agriculture-qa-english-only` | Explicitly excluded: duplicate of flamiinngo/agronomy-qa-agriculture. |
| `badokorach/AgricaQA` | Explicitly excluded: duplicate of flamiinngo/agronomy-qa-agriculture. |
| `shchoi83/agriQA` | Explicitly excluded: noisy regional call-center shorthand. |
| `talhakk/agriculture-qa` | Audited & rejected: duplicate KCC shorthand / flamiinngo overlap. |
| `SuhailDT/agriculture-qa` | Audited & rejected: duplicate of talhakk/agriculture-qa. |
| `agriculture-food-systems-ai/* (19 aquaculture QA repos)` | Audited & excluded from bulk SFT: commercial sample previews with only 2-3 rows per repo (~54 rows total across all 19 repos, failing the >=5 sample row rule). |
| `YounanAI/Poultry` | Audited & rejected: Arabic Q&A. |
| `gevsystem/odin-v0-3-veterinary` | Audited & rejected: Spanish Q&A. |
| `AgroguardAI/agri-qa` | Audited & rejected: Fulfulde/Igbo/Hausa non-English Q&A. |
| `viggovet/Veterinary-Med` | Audited & rejected: gated dataset. |
| `Dharine/livestock_10k` | Audited & rejected: raw symptom-to-disease CSV table, not text Q&A. |
| `harxsan/agriculture-livestock-data` | Audited & rejected: raw disease-symptoms table, not text Q&A. |
| `Lollipop-Lemon/Veterinairy_PawPal_Clinic` | Audited & rejected: dominated by repetitive pirate-talk refusal spam. |
| `AI71ai/agrillm-train-146k` | Audited & excluded: contains non-agriculture contamination (e.g., garment manufacturing plant questions in row 1). |
| `2077AIDataFoundation/KINA` | Audited & excluded: multi-discipline benchmark (Law/Engineering/History); <5% agriculture. |
| `krummholz-ai-llc/synthetic-forestry-me-nne` | Audited & rejected: tabular forest plot inventory CSV, not text Q&A. |
