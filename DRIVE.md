# Google Drive Folder & File Guide (`LLM-Project/`)

This document maps every main folder, subfolder, and file inside our shared Google Drive folder **`LLM-Project/`** (mounted in Colab at `/content/drive/MyDrive/LLM-Project/`), what each one contains, and where it is used.

> **Colab Mount Note:** If `LLM-Project` is in your Google Drive's **"Shared with me"**, right-click it → **Organize → Add shortcut → My Drive**. All Colab notebooks then access it at `/content/drive/MyDrive/LLM-Project/`.

---

## 1. Top-Level Directory Overview (`LLM-Project/`)

```text
LLM-Project/
├── qalam_data/            # Stage 1 processed datasets (CPT mixes, eval sets, SFT ChatML splits)
├── checkpoints/           # All trained model weights (Stage 2 CPT + Stage 3 SFT + canonical handoff models)
├── stage2_cpt_outputs/    # Stage 2 logs, loss curves, PPL metrics, comparison tables & zip backups
├── stage3_sft_outputs/    # Stage 3 logs, loss curves, PPL metrics, chat samples, tables & zip backups (v1 + fixed v2)
├── stage4_eval_outputs/   # Stage 4 LLM-as-a-Judge runs, CSV tables, tasks.png charts & verified zip backups
├── data/                  # Raw source Urdu corpus from Assignment 1 (input used in Stage 1 only)
└── assignment-2/          # Earlier course assignment folder (unrelated to Qalam-0.5B training)
```

---

## 2. `qalam_data/` — Processed Stage 1 Datasets (Read-Only Inputs)

Built once in **Stage 1** (`notebooks/01_prepare_cpt_data_colab.ipynb`) using exact `Qwen2.5` token counts (`seed=42`). Never overwritten by Stage 2, 3, or 4.

```text
LLM-Project/qalam_data/
├── cpt/                                      # Continual Pre-Training datasets & held-out PPL splits
│   ├── val_ur.jsonl                          # 1.34 MB | 558 docs  | 503,264 tokens  — Held-out Urdu validation set (PPL eval)
│   ├── test_ur.jsonl                         # 1.32 MB | 514 docs  | 500,352 tokens  — Held-out Urdu final test set (never trained on)
│   ├── val_en.jsonl                          # 2.27 MB | 591 docs  | 500,143 tokens  — Held-out English validation set (forgetting check)
│   ├── pool_ur_train.jsonl                   # 132.91 MB | 52,782 docs | 50.0M tokens — Clean Urdu training pool (from A1 Urdu corpus)
│   ├── pool_en_train.jsonl                   # 113.94 MB | 27,199 docs | 25.0M tokens — Clean English replay pool (from FineWeb-Edu)
│   ├── exp1_ur100_en0_15m.jsonl              # 39.92 MB | 16,066 docs | 15.0M tokens — Exp 1A mix: 100% Urdu / 0% English
│   ├── exp1_ur75_en25_15m.jsonl              # 46.82 MB | 16,119 docs | 15.0M tokens — Exp 1B mix: 75% Urdu / 25% English
│   ├── exp1_ur50_en50_15m.jsonl              # 53.83 MB | 16,380 docs | 15.0M tokens — Exp 1C mix: 50% Urdu / 50% English
│   └── cpt_main_ur75_en25_50m.jsonl          # 156.48 MB | 53,772 docs | 50.0M tokens — Main CPT mix: 75% Urdu / 25% English
│
└── sft/                                      # Supervised Fine-Tuning ChatML datasets (Urdu + English)
    ├── sft_train.jsonl                       # 24.07 MB | 28,500 rows (14,240 UR + 14,260 EN, 5.05M tokens) — SFT training split
    └── sft_val.jsonl                         # 1.26 MB  |  1,500 rows (760 UR + 740 EN, 264K tokens) — SFT validation split
```

---

## 3. `checkpoints/` — All Saved Models (Canonical + Timestamped Archives)

Contains **three canonical ready-to-use model paths** at the top level (all three now verified, fixed, documented with `README.md` model cards, and published on Hugging Face Hub under **`furqanahmadbasra`**) plus **timestamped archive folders** for every training run.

```text
LLM-Project/checkpoints/
├── cpt_main_ur75_en25/
│   └── merged/                               # CANONICAL STAGE 2 MODEL (Verified Main CPT 50M 75/25)
│       ├── model.safetensors                 # ~942.3 MB — Full standalone merged 0.5B weights
│       ├── README.md                         # Published at https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt
│       └── config.json, generation_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja
│
├── qalam_cpt_sft/
│   └── merged/                               # CANONICAL FINAL MODEL — Qalam-0.5B (Fixed stage3__new__ CPT -> SFT)
│       ├── model.safetensors                 # ~942.3 MB — <|im_end|> near-duplicates = 1 (bug fixed!)
│       ├── README.md                         # Published at https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft
│       └── config.json, generation_config.json (eos=[151645,151643]), tokenizer files, chat_template.jinja
│
├── qalam_direct_sft/
│   └── merged/                               # CANONICAL EXP 2 BASELINE — Direct SFT (Fixed stage3__new__ No CPT)
│       ├── model.safetensors                 # ~942.3 MB — <|im_end|> near-duplicates = 1 (bug fixed!)
│       ├── README.md                         # Published at https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft
│       └── config.json, generation_config.json, tokenizer files, chat_template.jinja
│
├── stage2_2026-12-24_21-44-00/               # Full archive of ALL Stage 2 runs
│   ├── cpt_exp1_ur100/{adapter/, merged/, checkpoint-*/}
│   ├── cpt_exp1_ur75/{adapter/, merged/, checkpoint-*/}
│   ├── cpt_exp1_ur50/{adapter/, merged/, checkpoint-*/}
│   └── cpt_main_ur75_en25/{adapter/, merged/, checkpoint-*/}
│
├── stage3__new__2026-12-26_21-00-29/         # FINAL FIXED Stage 3 archive (--train-chat-tokens; promoted to canonical above)
│   ├── qalam_cpt_sft/{adapter/, merged/, checkpoint-1600/, checkpoint-1782/}
│   └── qalam_direct_sft/{adapter/, merged/, checkpoint-1600/, checkpoint-1782/}
│
└── stage3_2026-12-25_15-24-21/               # ARCHIVED pre-fix v1 Stage 3 run (kept untouched for bug postmortem)
    ├── qalam_cpt_sft/{adapter/, merged/, checkpoint-*/}
    └── qalam_direct_sft/{adapter/, merged/, checkpoint-*/}
```

---

## 4. `stage2_cpt_outputs/` — Stage 2 Metrics, Logs, Plots & Zips

All quantitative results, loss curves, and backups from **Stage 2 (`RUN_ID = stage2_2026-12-24_21-44-00`)**. Full analysis in [STAGE2.md](STAGE2.md).

```text
LLM-Project/stage2_cpt_outputs/
└── stage2_2026-12-24_21-44-00/
    ├── run_metadata_stage2_2026-12-24_21-44-00.json
    ├── exp1_ratio_tradeoff_stage2_2026-12-24_21-44-00.png
    ├── 00_baseline_2026-12-24_21-44-02/metrics/{ppl_base.json, ppl_instruct.json}
    ├── 01_exp1_ur100_en0_2026-12-24_22-57-21/{logs/, plots/, metrics/}
    ├── 02_exp1_ur75_en25_2026-12-25_01-06-31/{logs/, plots/, metrics/}
    ├── 03_exp1_ur50_en50_2026-12-25_10-27-28/{logs/, plots/, metrics/}
    ├── 04_main_cpt_ur75_en25_50m_2026-12-25_10-52-37/{logs/, plots/, metrics/}
    ├── 05_stage2_comparison_summary_*/{plots/, metrics/}
    └── zips/05_stage2_complete_bundle_stage2_2026-12-24_21-44-00.zip  (475.8 KB — ALL Stage 2 artifacts)
```

---

## 5. `stage3_sft_outputs/` — Stage 3 Metrics, Logs, Plots, Chat Samples & Zips

Contains both the **final fixed v2 run** (use for Technical Report!) and the **archived pre-fix v1 run**. Full analysis in [STAGE3.md](STAGE3.md) and [BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md).

```text
LLM-Project/stage3_sft_outputs/
├── stage3__new__2026-12-26_21-00-29/         # FINAL FIXED Stage 3 outputs (--train-chat-tokens)
│   ├── run_metadata_stage3__new__2026-12-26_21-00-29.json
│   ├── exp2_bilingual_chat_samples_stage3__new__2026-12-26_21-00-29.json
│   ├── 01_cpt_plus_sft_2026-12-26_21-07-56/{logs/, plots/, metrics/}
│   ├── 02_direct_sft_2026-12-26_21-33-28/{logs/, plots/, metrics/}
│   ├── 03_stage3_comparison_summary_*/{plots/, metrics/}
│   └── zips/03_stage3_complete_bundle_stage3__new__2026-12-26_21-00-29.zip
│
└── stage3_2026-12-25_15-24-21/               # ARCHIVED pre-fix v1 Stage 3 outputs
```

---

## 6. `stage4_eval_outputs/` — Stage 4 LLM-as-a-Judge Evaluations & Zip Backups

All Stage 4 evaluation runs, per-prompt checkpoints, CSV tables, comparison charts, and verified `.zip` bundles. Full analysis in [STAGE4.md](STAGE4.md).

```text
LLM-Project/stage4_eval_outputs/
├── smoke_run01/                                              # 6-prompt sanity check (post-fix verification)
├── development_final_dev_60/                                 # FINAL OFFICIAL STAGE 4 RUN (60 prompts × 4 models, Groq openai/gpt-oss-120b)
│   ├── all_prompts_and_results.csv                           # Complete 240-row Excel-ready CSV (UTF-8-SIG for Urdu)
│   ├── summary.csv & summary.md                              # Overall 4-model scores table (1–5)
│   ├── by_category.csv, by_output_language.csv, by_input_group.csv, by_difficulty.csv, by_task_set.csv
│   ├── per_prompt.csv & scores.csv                           # Prompt-level scores & win/tie/loss gaps
│   ├── generation_checks.csv & review_cases.json             # Truncation, empty & artifact audit
│   ├── tasks.png                                             # Task-by-model bar chart (for Report)
│   ├── judge_{base,instruct,direct_sft,cpt_sft}.json         # Full raw generations, token IDs & judge scores/notes
│   ├── prompts.jsonl & run.json                              # Exact prompt set & run provenance metadata
│   └── checkpoints/                                          # Per-resume JSON backups
└── development_final_dev_60_*.zip                            # Verified portable ZIP bundle of final Stage 4 run
```

---

## 7. Quick Reference: Which Path / URL Do I Use For What?

| Goal | Exact Path / Public URL |
| :--- | :--- |
| **Hugging Face — Main `Qalam-0.5B` (`CPT → SFT`)** | https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft |
| **Hugging Face — Stage 2 CPT (`50M, 75/25`)** | https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt |
| **Hugging Face — Exp 2 `Direct SFT` Baseline** | https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft |
| **Drive — Final Model (`Qalam-0.5B`)** | `/content/drive/MyDrive/LLM-Project/checkpoints/qalam_cpt_sft/merged` |
| **Drive — Exp 2 Baseline (`Direct SFT`)** | `/content/drive/MyDrive/LLM-Project/checkpoints/qalam_direct_sft/merged` |
| **Drive — Stage 2 Bundle (Plots/CSVs)** | `/content/drive/MyDrive/LLM-Project/stage2_cpt_outputs/stage2_2026-12-24_21-44-00/zips/05_stage2_complete_bundle_stage2_2026-12-24_21-44-00.zip` |
| **Drive — Stage 3 Final Bundle (Fixed v2)** | `/content/drive/MyDrive/LLM-Project/stage3_sft_outputs/stage3__new__2026-12-26_21-00-29/zips/03_stage3_complete_bundle_stage3__new__2026-12-26_21-00-29.zip` |
| **Drive — Stage 4 Final Graded Results** | `/content/drive/MyDrive/LLM-Project/stage4_eval_outputs/development_final_dev_60/` |
