# Qalam-0.5B — End-to-End Project Phases & Requirements Mapping

This document is the single source of truth for tracking project progress from setup to final release. Every phase maps directly to the objectives, scope, experimental questions, and deliverables defined in `docs/Semester Project.pdf`.

> **Legend:** `[x]` Complete · `[ ]` Pending · `[~]` In Progress / Template Ready

---

## Quick Status Overview

| Phase | Name | Maps to Specification | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Project & Repository Setup | Deliverable 1 (Code Repository) | `[x]` Complete |
| **Phase 1** | Urdu & English CPT Data Curation | Stage 1 (CPT Corpus) | `[x]` Complete |
| **Phase 2** | Bilingual SFT Dataset Curation | Stage 1 (SFT Dataset) | `[x]` Complete |
| **Phase 3** | Continual Pre-Training (CPT) & Experiment 1 | Stage 2 (CPT) + Investigation Q1 | `[x]` Complete ([STAGE2.md](../STAGE2.md)) |
| **Phase 4** | Supervised Fine-Tuning (SFT) & Experiment 2 | Stage 3 (SFT) + Investigation Q2 | `[x]` Complete ([STAGE3.md](../STAGE3.md), [BUG_IN_STAGE_3_AND_4.md](../BUG_IN_STAGE_3_AND_4.md)) |
| **Phase 5** | Quantitative & Qualitative Evaluation | Stage 4 (PPL + LLM-as-a-Judge) | `[x]` Complete ([STAGE4.md](../STAGE4.md)) |
| **Phase 6** | Model Hosting (Hugging Face Hub) | Deliverable 2 (Model Weights) | `[x]` Complete (`furqanahmadbasra/qalam-0.5b-{sft,cpt,direct-sft}`) |
| **Phase 7** | Live Bilingual Chat Demo | Deliverable 4 (Live Demo) | `[~]` Gradio template ready (`app/demo.py`) |
| **Phase 8** | Technical Report & Final Submission | Deliverable 3 (4–6 page Report) + All Deliverables | `[ ]` Pending final report write-up |

---

## Phase-by-Phase Details & PDF Requirement Mapping

### Phase 0 — Project & Repository Setup
- **PDF Objective Mapped:**
  - *Deliverable 1 — Code Repository:* Clean, reproducible scripts/notebooks using Hugging Face `transformers`, `peft`, and `trl`.
- **Tasks:**
  - `[x]` Initialize GitHub repository (`Qalam-0.5B`) and clean directory layout (`configs/`, `src/`, `notebooks/`, `data/eval/`, `app/`, `outputs/`, `report/`, `docs/`).
  - `[x]` Remove empty placeholder folders (`llm_project/`) and organize documentation under `docs/`.
  - `[x]` Add `.gitignore` (blocking large datasets, model checkpoints, caches, `.env`), `.env.example`, `requirements-preprocess.txt`, and `requirements-cpu.txt` and `requirements-nvidia.txt`.
  - `[x]` Configure shared constants in `configs/project_config.py` (`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-0.5B-Instruct`, HF namespace `adeelnustllm`, Drive paths, seeds, mix ratios).
  - `[x]` Document stage handoffs in `docs/TEAM_WORKFLOW.md` and phase mapping in `docs/PROJECT_PHASES.md`.
  - `[x]` Commit and push scaffolded repository to GitHub `main`.
- **Key Artifacts:** `README.md`, `configs/project_config.py`, `docs/TEAM_WORKFLOW.md`, `docs/PROJECT_PHASES.md`, `.gitignore`, `requirements*.txt`.

---

### Phase 1 — Urdu & English CPT Data Curation & Preprocessing
- **PDF Objective Mapped:**
  - *Stage 1 — CPT Corpus:* Clean, deduplicate, and normalize the collected Urdu raw text corpus from Assignment 1 (removing HTML tags, noisy characters, and malformed Unicode). Include a **20–30% English replay buffer** (e.g., subset of FineWeb or Wikipedia) to prevent catastrophic forgetting.
- **Tasks:**
  - `[x]` Reuse Assignment 1 cleaned splits on Google Drive (`data/processed/{train.txt, val.txt, test.txt}`) — do **not** use Assignment 1's custom `tokenizer.json` or `train.bin` because Qwen2.5 uses its own tokenizer.
  - `[x]` Implement extra hygiene pass in `src/preprocess/normalize.py` (HTML entity unescaping, residual HTML tag stripping, `\uFFFD` and control-char removal, Urdu Unicode unification preserving ZWNJ, ASCII digits, Wikipedia city-stub detection).
  - `[x]` Implement streaming audit (`src/preprocess/audit_urdu_corpus.py`) measuring noise rates and exact `Qwen/Qwen2.5-0.5B` tokens/word and tokens/MB.
  - `[x]` Implement exact token-budget mixing script (`src/preprocess/build_cpt_datasets.py`) streaming **`HuggingFaceFW/fineweb-edu`** (`sample-10BT`) with strictly disjoint English validation.
  - `[x]` Run `notebooks/01_prepare_cpt_data_colab.ipynb` on Google Colab to generate and verify:
    - `val_ur.jsonl` (500K tokens), `val_en.jsonl` (500K tokens), `test_ur.jsonl` (500K tokens)
    - `pool_ur_train.jsonl` (50M tokens), `pool_en_train.jsonl` (25M tokens)
    - `exp1_ur100_en0_15m.jsonl`, `exp1_ur75_en25_15m.jsonl`, `exp1_ur50_en50_15m.jsonl`
    - `cpt_main_ur75_en25_50m.jsonl` (75% UR / 25% EN — inside required 20–30% replay window)
    - `dataset_manifest.json` (stats, SHA-256 checksums, cleaning counts for the report)
  - `[x]` Copy `urdu_corpus_audit.json` and `dataset_manifest.json` into `outputs/metrics/` (ready to push to GitHub).
- **Exit Criteria:** `dataset_manifest.json` verified on Google Drive with zero train/val overlap and exact Urdu/English token percentages matching targets.

---

### Phase 2 — Bilingual SFT Dataset Curation
- **PDF Objective Mapped:**
  - *Stage 1 — SFT Dataset:* Curate a high-quality bilingual instruction-response dataset combining open-source Urdu instructions with English instruction data.
  - *Stage 3 prerequisite:* Standardized chat format (ChatML) for turn-taking and language consistency (Urdu in → Urdu out, English in → English out).
- **Tasks:**
  - `[x]` Implement starter ChatML conversion, normalization, deduplication, and train/val split script (`src/preprocess/prepare_sft_dataset.py`).
  - `[x]` Select and verify open-source **Urdu instruction dataset** (`large-traversaal/urdu-instruct`, `cc-by-sa-4.0`, 7 task categories) and English counterpart (`yahma/alpaca-cleaned`).
  - `[x]` Run `prepare_sft_dataset.py` on Colab to write:
    - `qalam_data/sft/sft_train.jsonl` (28,500 rows: 14,240 UR / 14,260 EN, 5,048,193 tokens, 24.07 MB)
    - `qalam_data/sft/sft_val.jsonl` (1,500 rows: 760 UR / 740 EN, 264,023 tokens, 1.26 MB)
    - `qalam_data/sft/sft_manifest.json` (also copied to `outputs/metrics/`)
  - `[x]` Spot-check Urdu and English ChatML samples (note: minor `"Answer:"` prefix appears in some Urdu reasoning rows — worth tracking in error analysis).
- **Exit Criteria:** Clean, balanced Urdu + English ChatML `sft_train.jsonl` and `sft_val.jsonl` saved on Google Drive with manifest stats recorded.

---

### Phase 3 — Continual Pre-Training (CPT) & Experiment 1
- **PDF Objective Mapped:**
  - *Stage 2 — CPT:* Train `Qwen/Qwen2.5-0.5B` (base model) on the mixed Urdu–English corpus using next-token prediction with LoRA/QLoRA or full fine-tuning; monitor train/validation loss curves.
  - *Required Experimental Investigation Q1:* **Does increasing the proportion of Urdu training data improve Urdu fluency at the expense of English performance?**
- **Tasks:**
  - `[x]` Create `src/train/train_cpt.py` and `notebooks/02_cpt_training_colab.ipynb` (sequence packing, LoRA, dual Urdu & English eval loss logging, NaN guard, auto-resume, multi-GPU auto-tuning, CSV + PNG loss curves, merge & save).
  - `[x]` Measure baseline **`Qwen/Qwen2.5-0.5B`** (UR PPL `12.602`, EN PPL `13.453`, Test UR `12.202`) and **`Qwen/Qwen2.5-0.5B-Instruct`** (UR PPL `13.655`, EN PPL `14.513`) before CPT.
  - `[x]` Run **Experiment 1** under identical hyperparameters (15M tokens, 458 steps each):
    - `exp1_ur100_en0_15m.jsonl` (UR PPL `5.347`, EN PPL `14.627` — `+1.174` forgetting)
    - `exp1_ur75_en25_15m.jsonl` (UR PPL `5.591`, EN PPL `13.461` — `+0.008`, best balance)
    - `exp1_ur50_en50_15m.jsonl` (UR PPL `5.934`, EN PPL `13.342` — `−0.111`)
  - `[x]` Compare Urdu PPL vs. English PPL across all 3 runs (`exp1_ratio_tradeoff_*.png`) and select `75/25` for Main CPT.
  - `[x]` Train **Main CPT** (`cpt_main_ur75_en25_50m.jsonl`, 1,526 steps — UR Val PPL `4.412`, UR Test PPL `4.482`, EN Val PPL `13.702`), verify merged model load, promote to `checkpoints/cpt_main_ur75_en25/merged`, and archive complete `.zip` bundle on Drive.
- **Exit Criteria:** Quantitative Experiment 1 comparison table + main CPT loss curves + verified merged CPT checkpoint saved (see `STAGE2.md`).

---

### Phase 4 — Supervised Fine-Tuning (SFT) & Experiment 2
- **PDF Objective Mapped:**
  - *Stage 3 — SFT:* Fine-tune the CPT checkpoint using a standardized chat template (ChatML) for turn-taking, instruction following, and language consistency.
  - *Required Experimental Investigation Q2:* **Does CPT followed by SFT outperform direct SFT of the original base model on bilingual instruction-following tasks?**
- **Tasks:**
  - `[x]` Create `src/train/train_sft.py` and `notebooks/03_sft_training_colab.ipynb` (ChatML formatting via `apply_chat_template`, LoRA + `--train-chat-tokens` fix for `<|im_start|>`/`<|im_end|>`, `SafeSFTTrainer`, language-split val loss, NaN guard, auto-resume, loss curve saving, merge & disk verification).
  - `[x]` Train **`CPT → SFT` (`Qalam-0.5B`, Fixed v2 `stage3__new__2026-12-26_21-00-29`)** starting from Phase 3's merged CPT checkpoint (`val_ur_loss=0.6084`, `val_en_loss=1.1233`, post-SFT UR Val PPL `5.496`, UR Test PPL `5.490`, EN Val PPL `14.818`, `<|im_end|>` near-duplicates `2,256 → 1`).
  - `[x]` Train **`Direct SFT` (Fixed v2)** starting from untouched `Qwen/Qwen2.5-0.5B` using the **exact same SFT dataset, template, and hyperparameters** (`val_ur_loss=0.6784`, `val_en_loss=1.1121`, post-SFT UR Val PPL `9.999`, UR Test PPL `9.604`, EN Val PPL `14.573`, `<|im_end|>` near-duplicates `2,256 → 1`).
  - `[x]` Save both LoRA adapters + merged checkpoints on Drive (`checkpoints/qalam_cpt_sft/merged`, `checkpoints/qalam_direct_sft/merged`) and archive loss curves/CSVs/zips (see [STAGE3.md](../STAGE3.md) & [BUG_IN_STAGE_3_AND_4.md](../BUG_IN_STAGE_3_AND_4.md)).
- **Exit Criteria:** Both `qalam_cpt_sft` and `qalam_direct_sft` checkpoints verified (`0/50` stray artifacts, `0/50` cutoffs) and ready for Stage 4 evaluation.

---

### Phase 5 — Evaluation, Benchmarking & Failure Analysis
- **PDF Objective Mapped:**
  - *Stage 4 — Evaluation & Ablation Analysis:* Benchmark the final model against **`Qwen2.5-0.5B`** (base) and **`Qwen2.5-0.5B-Instruct`** (plus `Direct SFT` for Q2).
    1. **Perplexity (PPL)** on a held-out Urdu validation set before and after CPT (plus English PPL for forgetting analysis, and held-out `test_ur.jsonl` for final reporting).
    2. **LLM-as-a-Judge** scoring on a curated set of **50+ bilingual prompts** covering **QA, summarization, and translation**.
  - *Report requirement:* Failure-case analysis (hallucinations, code-switching issues, forgetting).
- **Tasks:**
  - `[x]` Create `src/eval/eval_perplexity.py`, `src/eval/eval_llm_judge.py` (Groq multi-key rotation & Gemini), `notebooks/04_evaluation_colab.ipynb`, and curated 60-prompt bilingual evaluation set (`development.jsonl`: 20 QA, 20 Summarization, 20 Translation; 30 UR / 30 EN; zero training overlap).
  - `[x]` Run PPL evaluation on all checkpoints (`Base`, `Instruct`, Exp 1 `100/0`, `75/25`, `50/50`, `Main CPT`, `Direct SFT`, `CPT → SFT`).
  - `[x]` Run LLM-as-a-Judge scoring (`openai/gpt-oss-120b` via Groq) across all 4 models (`final_dev_60`, 240/240 graded): **`Qalam-0.5B` = `3.396`** vs. **`Instruct` = `2.762`** (39–9 wins, nearly 2× Urdu `2.675` vs `1.442`, zero English forgetting `4.117` vs `4.083`), **`Base` = `1.821`**, **`Direct SFT` = `3.529`** (`Qalam-0.5B` beats `Direct SFT` on both Translation directions `3.075` vs `2.925` and by −45% on Urdu PPL).
  - `[x]` Collect real failure-case examples (0.5B Urdu QA hallucinations, SFT `"Reasoning:"` leakage + 1 greedy loop, `Instruct` Persian/English code-switching, Exp 1A English forgetting, and the pre-fix Stage 3 `<|im_end|>` bug) in [STAGE4.md](../STAGE4.md) and [BUG_IN_STAGE_3_AND_4.md](../BUG_IN_STAGE_3_AND_4.md).
- **Exit Criteria:** Complete metrics JSONs, `all_prompts_and_results.csv`, summary tables, and `tasks.png` archived & verified.

---

### Phase 6 — Model Hosting on Hugging Face Hub
- **PDF Objective Mapped:**
  - *Deliverable 2 — Model Weights:* Hosted LoRA adapters or merged checkpoints on Hugging Face Hub.
- **Tasks:**
  - `[x]` Create repos under **`furqanahmadbasra`**: `qalam-0.5b-sft`, `qalam-0.5b-cpt`, `qalam-0.5b-direct-sft`.
  - `[x]` Upload verified merged weights (`model.safetensors` + tokenizer + `chat_template.jinja`) with zero leaked tokens.
  - `[x]` Publish reviewed Hugging Face `README.md` model cards (base model, data mix, verified Stage 2/3/4 metrics, ChatML usage snippet, limitations).
- **Exit Criteria:** Public Hugging Face model URLs live at:
  - `https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft`
  - `https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt`
  - `https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft`

---

### Phase 7 — Live Bilingual Chat Demo
- **PDF Objective Mapped:**
  - *Deliverable 4 — Live Demo:* A simple Gradio or Streamlit interface demonstrating bilingual chat capabilities.
- **Tasks:**
  - `[x]` Create Gradio chat interface template (`app/demo.py`).
  - `[ ]` Test `app/demo.py` against the hosted `furqanahmadbasra/qalam-0.5b-sft` model with Urdu, English, and translation prompts.
  - `[ ]` Optionally deploy on Hugging Face Spaces (or run live with `--share` during presentation).
- **Exit Criteria:** Working demo responding cleanly in Urdu and English.

---

### Phase 8 — Technical Report (4–6 Pages) & Final Submission
- **PDF Objective Mapped:**
  - *Deliverable 3 — Technical Report (4–6 pages):* Detailing dataset statistics, hyperparameter choices, loss curves, quantitative/qualitative evaluation results, and failure-case analysis.
- **Required Report Sections:**
  - `[ ]` Introduction, problem statement & pipeline overview
  - `[ ]` Dataset statistics (A1 Urdu sources/cleaning + FineWeb-Edu replay + SFT dataset stats from manifests)
  - `[ ]` Training setup & hyperparameter tables (CPT, Experiment 1, Main SFT, Direct SFT)
  - `[ ]` Training & validation loss curves (from `outputs/plots/`)
  - `[ ]` Experimental Investigation Q1 (Urdu/English ratio trade-off) with numbers & chart
  - `[ ]` Experimental Investigation Q2 (`CPT → SFT` vs `Direct SFT`) with numbers & examples
  - `[ ]` Final benchmark table vs `Qwen2.5-0.5B` & `Qwen2.5-0.5B-Instruct` (PPL + 50+ prompt LLM-as-a-Judge)
  - `[ ]` Qualitative examples & failure-case analysis (hallucinations, code-switching, forgetting)
  - `[ ]` Final submission check: GitHub repo + HF Hub links + PDF report (4–6 pages) + Live Demo
