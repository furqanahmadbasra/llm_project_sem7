# Workflow & Stage Handoff Guide

This document defines the clean handoff between stages so contributors can work independently on GitHub and Google Drive without stepping on each other's files.

For the complete end-to-end phase tracker mapped to every objective in `docx/Semester Project.pdf`, see [PROJECT_PHASES.md](./PROJECT_PHASES.md).

## Shared Storage Conventions
- **GitHub Repo (`Qalam-0.5B`):** Code, notebooks, small eval prompt sets (`data/eval/`), plots, metrics JSONs, documentation, and the technical report.
- **Google Drive (`LLM-Project/`):**
  - `data/processed/` — Assignment 1 Urdu corpus (`train.txt`, `val.txt`, `test.txt`). *Do not modify.*
  - `qalam_data/cpt/` — Ready-to-use CPT JSONL datasets, validation/test sets, and `dataset_manifest.json`.
  - `qalam_data/sft/` — Ready-to-use bilingual ChatML SFT JSONLs (`sft_train.jsonl`, `sft_val.jsonl`) and `sft_manifest.json`.
  - `checkpoints/` — LoRA adapters & merged models saved during Colab/Kaggle runs.
- **Hugging Face Hub (`adeelnustllm`):**
  - `adeelnustllm/qalam-0.5b-cpt`
  - `adeelnustllm/qalam-0.5b-sft`
  - `adeelnustllm/qalam-0.5b-direct-sft`

> **Git Tip:** Use feature branches per stage (e.g., `feat/data-prep`, `feat/cpt`, `feat/sft`, `feat/eval-demo`) and open pull requests into `main`. Never commit large datasets, model checkpoints, or `.env` secrets.

---

## Stage Handoff Contract

### Stage 1 — Repository Setup & Data Curation / Preprocessing
- **Owns:** Repository layout, `configs/project_config.py`, `src/preprocess/*`, `notebooks/01_prepare_cpt_data_colab.ipynb`, `docs/*`.
- **Outputs (in `Google Drive/LLM-Project/qalam_data/cpt/`):**
  - `exp1_ur100_en0_15m.jsonl` (15M exact Qwen2.5 tokens — 100% UR / 0% EN)
  - `exp1_ur75_en25_15m.jsonl` (15M exact Qwen2.5 tokens — 75% UR / 25% EN)
  - `exp1_ur50_en50_15m.jsonl` (15M exact Qwen2.5 tokens — 50% UR / 50% EN)
  - `cpt_main_ur75_en25_50m.jsonl` (50M exact Qwen2.5 tokens — 75% UR / 25% EN)
  - `pool_ur_train.jsonl` (~50M UR tokens) & `pool_en_train.jsonl` (~25M EN tokens) for custom re-mixing
  - `val_ur.jsonl` (500K UR tokens), `val_en.jsonl` (500K EN tokens), `test_ur.jsonl` (500K UR tokens)
  - `dataset_manifest.json` (exact token counts, doc counts, byte sizes, SHA-256 checksums, cleaning stats)
  - `urdu_corpus_audit.json` (also copy into `outputs/metrics/` on GitHub)
- **Outputs (in `Google Drive/LLM-Project/qalam_data/sft/`):**
  - `sft_train.jsonl`, `sft_val.jsonl`, `sft_manifest.json` (via `src/preprocess/prepare_sft_dataset.py` once the Urdu instruction dataset ID is selected)

### Stage 2 — Continual Pre-Training (CPT) & Experiment 1
- **Starts from:** `qalam_data/cpt/*.jsonl`, `src/train/train_cpt.py`, and `notebooks/02_cpt_training_colab.ipynb`.
- **Runs:**
  1. **Experiment 1 (controlled comparison, 15M tokens each, identical hyperparameters):**
     - `exp1_ur100_en0_15m.jsonl`
     - `exp1_ur75_en25_15m.jsonl`
     - `exp1_ur50_en50_15m.jsonl`
     Record Urdu PPL & English PPL on `val_ur.jsonl` and `val_en.jsonl` for every run.
  2. **Main CPT run:** Train on `cpt_main_ur75_en25_50m.jsonl` (or the winning ratio from Experiment 1), save LoRA adapter and merged checkpoint.
- **Hands over:**
  - Merged CPT checkpoint path on Drive (and optionally `adeelnustllm/qalam-0.5b-cpt` on Hugging Face Hub).
  - Train/val loss CSVs & plots in `outputs/logs/` and `outputs/plots/`.
  - Experiment 1 summary table (Urdu PPL vs. English PPL across mix ratios).

### Stage 3 — Supervised Fine-Tuning (SFT) & Experiment 2
- **Starts from:** Merged CPT checkpoint, `Qwen/Qwen2.5-0.5B` (base), `qalam_data/sft/{sft_train.jsonl, sft_val.jsonl}`, `src/train/train_sft.py`, and `notebooks/03_sft_training_colab.ipynb`.
- **Runs:**
  1. **Main SFT (`CPT → SFT`):** Fine-tune the merged CPT checkpoint using ChatML.
  2. **Experiment 2 (`Direct SFT`):** Fine-tune untouched `Qwen/Qwen2.5-0.5B` on the **exact same SFT dataset and hyperparameters**.
- **Hands over:**
  - Merged `qalam_cpt_sft` and `qalam_direct_sft` checkpoints (Drive + Hugging Face Hub).
  - SFT train/val loss CSVs, plots, and hyperparameter records in `outputs/`.

### Stage 4 — Evaluation, Failure Analysis, Demo & Technical Report
- **Starts from:** All 4 checkpoints (`Qwen2.5-0.5B`, `Qwen2.5-0.5B-Instruct`, `Direct SFT`, `CPT → SFT`) + `val_ur.jsonl`, `val_en.jsonl`, `test_ur.jsonl`.
- **Produces:**
  - Curated **50+ bilingual prompts** in `data/eval/bilingual_prompts.jsonl` (QA, summarization, translation; Urdu + English).
  - Perplexity table (`src/eval/eval_perplexity.py`) and LLM-as-a-Judge results (`src/eval/eval_llm_judge.py`).
  - Failure-case analysis (hallucinations, code-switching issues, English forgetting).
  - Working Gradio chat interface (`app/demo.py`).
  - Final **4–6 page Technical Report** in `report/`.
