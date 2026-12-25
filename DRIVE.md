# Google Drive Folder & File Guide (`LLM-Project/`)

This document maps every main folder, subfolder, and file inside our shared Google Drive folder **`LLM-Project/`** (mounted in Colab at `/content/drive/MyDrive/LLM-Project/`), what each one contains, and where it is used.

> **Colab Mount Note:** If `LLM-Project` is in your Google Drive's **"Shared with me"**, right-click it → **Organize → Add shortcut → My Drive**. All Colab notebooks then access it at `/content/drive/MyDrive/LLM-Project/`.

---

## 1. Top-Level Directory Overview (`LLM-Project/`)

```text
LLM-Project/
├── qalam_data/            # Stage 1 processed datasets (CPT mixes, eval sets, SFT ChatML splits)
├── checkpoints/           # All trained model weights (Stage 2 CPT + Stage 3 SFT + canonical handoff models)
├── stage2_cpt_outputs/    # All Stage 2 logs, loss curves, PPL metrics, comparison tables & zip backups
├── stage3_sft_outputs/    # All Stage 3 logs, loss curves, PPL metrics, chat samples, tables & zip backups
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

**What these files are used for:**
- `qalam_data/cpt/{exp1_*, cpt_main_*}` → Used in **Stage 2** to train Experiment 1 and Main CPT.
- `qalam_data/cpt/{val_ur, val_en, test_ur}.jsonl` → Used in **Stage 2, Stage 3, and Stage 4** to measure held-out Urdu & English perplexity on every model.
- `qalam_data/sft/{sft_train, sft_val}.jsonl` → Used in **Stage 3** to train both `CPT → SFT` and `Direct SFT` (`large-traversaal/urdu-instruct` + `yahma/alpaca-cleaned`, max 939 tokens).

---

## 3. `checkpoints/` — All Saved Models (Adapters, Merged Weights & Resume Snapshots)

Contains **three canonical ready-to-use model paths** at the top level (for Stage 3, Stage 4, Hugging Face Hub, and the Gradio Demo) plus **timestamped archive folders** for the full Stage 2 and Stage 3 runs.

```text
LLM-Project/checkpoints/
├── cpt_main_ur75_en25/
│   └── merged/                               # CANONICAL STAGE 2 MODEL (Verified Main CPT 50M 75/25)
│       ├── model.safetensors                 # ~942.3 MB — Full standalone merged 0.5B model weights
│       ├── config.json                       # Model architecture config
│       ├── generation_config.json            # Default generation settings
│       ├── tokenizer.json                    # ~10.9 MB — Qwen2.5 tokenizer vocabulary
│       ├── tokenizer_config.json             # Tokenizer settings
│       └── chat_template.jinja               # ChatML template
│
├── qalam_cpt_sft/
│   └── merged/                               # CANONICAL FINAL MODEL — Qalam-0.5B (CPT -> SFT)
│       └── (same standalone files; generation_config.json includes eos_token_id=[151645, 151643])
│                                             # Used by: Stage 4 Eval, Hugging Face Hub, Gradio Demo
│
├── qalam_direct_sft/
│   └── merged/                               # CANONICAL EXP 2 BASELINE — Direct SFT (No CPT)
│       └── (same standalone files)           # Used by: Stage 4 Eval (head-to-head vs Qalam-0.5B)
│
├── stage2_2026-12-24_21-44-00/               # Full archive of ALL Stage 2 runs
│   ├── cpt_exp1_ur100/                       # Exp 1A (100% UR / 0% EN, 15M tokens)
│   │   ├── adapter/                          # ~70 MB — LoRA adapter weights + tokenizer
│   │   ├── merged/                           # ~955 MB — Standalone merged 0.5B model
│   │   └── checkpoint-450/, checkpoint-458/  # Mid-training resume snapshots (not needed after completion)
│   ├── cpt_exp1_ur75/                        # Exp 1B (75% UR / 25% EN, 15M tokens)
│   │   ├── adapter/
│   │   ├── merged/
│   │   └── checkpoint-450/, checkpoint-458/
│   ├── cpt_exp1_ur50/                        # Exp 1C (50% UR / 50% EN, 15M tokens)
│   │   ├── adapter/
│   │   ├── merged/
│   │   └── checkpoint-450/, checkpoint-458/
│   └── cpt_main_ur75_en25/                   # Main CPT (75% UR / 25% EN, 50M tokens)
│       ├── adapter/                          # ~70 MB — LoRA adapter (for optional HF Hub upload)
│       ├── merged/                           # ~955 MB — Source copy promoted to checkpoints/cpt_main_ur75_en25/merged/
│       └── checkpoint-1400/, checkpoint-1526/
│
└── stage3_2026-12-25_15-24-21/               # Full archive of ALL Stage 3 runs
    ├── qalam_cpt_sft/                        # Run 1: CPT -> SFT (Final Qalam-0.5B)
    │   ├── adapter/                          # ~70 MB — SFT LoRA adapter + tokenizer
    │   ├── merged/                           # ~955 MB — Source copy promoted to checkpoints/qalam_cpt_sft/merged/
    │   └── checkpoint-1600/, checkpoint-1782/
    └── qalam_direct_sft/                     # Run 2: Direct SFT (Exp 2 Baseline)
        ├── adapter/                          # ~70 MB — SFT LoRA adapter + tokenizer
        ├── merged/                           # ~955 MB — Source copy promoted to checkpoints/qalam_direct_sft/merged/
        └── checkpoint-1600/, checkpoint-1782/
```

**What each subfolder inside a model directory means:**
- **`merged/` (~955 MB):** Full standalone model ready to load directly with `AutoModelForCausalLM.from_pretrained(...)` — no PEFT or adapter merging needed. **This is what Stage 4, Hugging Face Hub, and the Gradio Demo use.**
- **`adapter/` (~70 MB):** Only the trained LoRA weights (`adapter_model.safetensors` + `adapter_config.json`). Lightweight backup or adapter-only upload option.
- **`checkpoint-*/`:** Optimizer + scheduler + weight snapshots saved during training so Colab can auto-resume if disconnected. Once a stage is finished and verified, these are safe to delete if you ever need Drive space.

---

## 4. `stage2_cpt_outputs/` — Stage 2 Metrics, Logs, Plots & Zips

All quantitative results, loss curves, and backups from **Stage 2 (`RUN_ID = stage2_2026-12-24_21-44-00`)**. Full analysis in [STAGE2.md](STAGE2.md).

```text
LLM-Project/stage2_cpt_outputs/
└── stage2_2026-12-24_21-44-00/
    ├── run_metadata_stage2_2026-12-24_21-44-00.json             # Run timestamp, GPU profile, CPT hyperparams, dataset check
    ├── exp1_ratio_tradeoff_stage2_2026-12-24_21-44-00.png       # Experiment 1 Urdu vs English PPL trade-off chart (for Report)
    │
    ├── 00_baseline_2026-12-24_21-44-02/                         # Pre-CPT baselines
    │   └── metrics/
    │       ├── ppl_base.json                                    # Qwen2.5-0.5B (Base) PPL: UR 12.602, Test 12.202, EN 13.453
    │       └── ppl_instruct.json                                # Qwen2.5-0.5B-Instruct PPL: UR 13.655, Test 13.191, EN 14.513
    │
    ├── 01_exp1_ur100_en0_2026-12-24_22-57-21/                   # Exp 1A (100% UR / 0% EN, 15M)
    │   ├── logs/exp1_ur100_en0_losses.csv                       # Step-by-step train/val_ur/val_en loss & PPL
    │   ├── plots/exp1_ur100_en0_loss_curve.png                  # Loss curve figure
    │   └── metrics/{exp1_ur100_en0_summary.json, ppl_exp1_ur100_en0.json}
    │
    ├── 02_exp1_ur75_en25_2026-12-25_01-06-31/                   # Exp 1B (75% UR / 25% EN, 15M — winner)
    │   ├── logs/exp1_ur75_en25_losses.csv
    │   ├── plots/exp1_ur75_en25_loss_curve.png
    │   └── metrics/{exp1_ur75_en25_summary.json, ppl_exp1_ur75_en25.json}
    │
    ├── 03_exp1_ur50_en50_2026-12-25_10-27-28/                   # Exp 1C (50% UR / 50% EN, 15M)
    │   ├── logs/exp1_ur50_en50_losses.csv
    │   ├── plots/exp1_ur50_en50_loss_curve.png
    │   └── metrics/{exp1_ur50_en50_summary.json, ppl_exp1_ur50_en50.json}
    │
    ├── 04_main_cpt_ur75_en25_50m_2026-12-25_10-52-37/           # Main CPT (75% UR / 25% EN, 50M)
    │   ├── logs/cpt_main_ur75_en25_losses.csv
    │   ├── plots/cpt_main_ur75_en25_loss_curve.png
    │   └── metrics/
    │       ├── cpt_main_ur75_en25_summary.json                  # Runtime, steps (1,526), final eval loss/PPL
    │       ├── ppl_cpt_main_ur75_en25.json                      # Main CPT PPL: UR 4.412, Test 4.482, EN 13.702
    │       └── qualitative_base_vs_cpt.json                     # Side-by-side Urdu & English text samples
    │
    ├── 05_stage2_comparison_summary_2026-12-25_13-27-.../       # Master Stage 2 summary for Technical Report
    │   ├── plots/exp1_ratio_tradeoff_stage2_2026-12-24_21-44-00.png
    │   └── metrics/
    │       ├── stage2_results_table.csv                         # Master comparison table (CSV)
    │       ├── stage2_results_table.md                          # Master comparison table (Markdown)
    │       └── stage2_master_summary.json                       # Full verified JSON + Stage 3 handoff path
    │
    └── zips/                                                    # Portable backups (also downloaded to laptop)
        ├── 00_baseline_*.zip                                    # 1.1 KB
        ├── 01_exp1_ur100_en0_*.zip                              # 67.2 KB
        ├── 02_exp1_ur75_en25_*.zip                              # 67.3 KB
        ├── 03_exp1_ur50_en50_*.zip                              # 68.7 KB
        ├── 04_main_cpt_ur75_en25_50m_*.zip                      # 71.6 KB
        └── 05_stage2_complete_bundle_stage2_2026-12-24_21-44-00.zip  # 475.8 KB — ALL Stage 2 logs/plots/metrics
```

---

## 5. `stage3_sft_outputs/` — Stage 3 Metrics, Logs, Plots, Chat Samples & Zips

All quantitative results, loss curves, bilingual chat comparisons, and backups from **Stage 3 (`RUN_ID = stage3_2026-12-25_15-24-21`)**. Full analysis in [STAGE3.md](STAGE3.md).

```text
LLM-Project/stage3_sft_outputs/
└── stage3_2026-12-25_15-24-21/
    ├── run_metadata_stage3_2026-12-25_15-24-21.json             # Run timestamp, A100 config, SFT hyperparams, dataset check
    ├── exp2_bilingual_chat_samples_stage3_2026-12-25_15-24-21.json # Side-by-side chat outputs (Instruct vs Direct SFT vs CPT->SFT)
    │
    ├── 01_cpt_plus_sft_2026-12-25_15-27-43/                     # Run 1: CPT -> SFT (Final Qalam-0.5B)
    │   ├── logs/cpt_plus_sft_losses.csv                         # Step-by-step train/val_ur/val_en loss & PPL
    │   ├── plots/cpt_plus_sft_loss_curve.png                    # Loss curve figure (for Report)
    │   └── metrics/
    │       ├── cpt_plus_sft_summary.json                        # Steps (1,782), runtime (33.56m), final val_ur=0.8904, val_en=1.3414
    │       └── ppl_cpt_plus_sft.json                            # Post-SFT PPL: UR 5.462, Test 5.459, EN 14.747
    │
    ├── 02_direct_sft_2026-12-25_16-03-08/                       # Run 2: Direct SFT (Exp 2 Baseline, No CPT)
    │   ├── logs/direct_sft_losses.csv
    │   ├── plots/direct_sft_loss_curve.png
    │   └── metrics/
    │       ├── direct_sft_summary.json                          # Steps (1,782), runtime (34.56m), final val_ur=0.9618, val_en=1.3293
    │       └── ppl_direct_sft.json                              # Post-SFT PPL: UR 10.021, Test 9.630, EN 14.479
    │
    ├── 03_stage3_comparison_summary_2026-12-25_16-40-.../       # Master Stage 3 summary for Technical Report
    │   ├── plots/exp2_sft_comparison_stage3_2026-12-25_15-24-21.png # Experiment 2 bar chart (CPT->SFT vs Direct SFT)
    │   └── metrics/
    │       ├── stage3_results_table.csv                         # Master Experiment 2 table (CSV)
    │       ├── stage3_results_table.md                          # Master Experiment 2 table (Markdown)
    │       ├── stage3_master_summary.json                       # Verified JSON + Stage 4 handoff paths
    │       └── exp2_bilingual_chat_samples_stage3_2026-12-25_15-24-21.json
    │
    └── zips/                                                    # Portable backups (also downloaded to laptop)
        ├── 01_cpt_plus_sft_2026-12-25_15-27-43.zip              # 61.0 KB
        ├── 02_direct_sft_2026-12-25_16-03-08.zip                # 62.1 KB
        └── 03_stage3_complete_bundle_stage3_2026-12-25_15-24-21.zip # 167.6 KB — ALL Stage 3 logs/plots/metrics/chat samples
```

---

## 6. Quick Reference: Which Path Do I Use For What?

| Goal | Exact Google Drive Path |
| :--- | :--- |
| **Load Final Model (`Qalam-0.5B`)** | `/content/drive/MyDrive/LLM-Project/checkpoints/qalam_cpt_sft/merged` |
| **Load Experiment 2 Baseline (`Direct SFT`)** | `/content/drive/MyDrive/LLM-Project/checkpoints/qalam_direct_sft/merged` |
| **Load Main CPT Model (Pre-SFT)** | `/content/drive/MyDrive/LLM-Project/checkpoints/cpt_main_ur75_en25/merged` |
| **All Stage 2 Plots, CSVs & Tables** | `/content/drive/MyDrive/LLM-Project/stage2_cpt_outputs/stage2_2026-12-24_21-44-00/zips/05_stage2_complete_bundle_stage2_2026-12-24_21-44-00.zip` |
| **All Stage 3 Plots, CSVs, Tables & Chat** | `/content/drive/MyDrive/LLM-Project/stage3_sft_outputs/stage3_2026-12-25_15-24-21/zips/03_stage3_complete_bundle_stage3_2026-12-25_15-24-21.zip` |
| **Held-Out Perplexity Datasets** | `/content/drive/MyDrive/LLM-Project/qalam_data/cpt/{val_ur.jsonl, val_en.jsonl, test_ur.jsonl}` |
