# Stage 2: Continual Pre-Training (CPT) & Experiment 1 (`Qalam-0.5B`)

**Status:** Complete & Verified (`RUN_ID = stage2_2026-12-24_21-44-00`)
**Executed Notebooks (archived outputs):** [notebooks/runned_stages_all/](notebooks/runned_stages_all/)
**Clean Reproducible Notebook:** [notebooks/02_cpt_training_colab.ipynb](notebooks/02_cpt_training_colab.ipynb)
**Training & Eval Scripts:** [src/train/train_cpt.py](src/train/train_cpt.py), [src/eval/eval_perplexity.py](src/eval/eval_perplexity.py)

---

## 1. What We Did in Stage 2

We adapted the base model **`Qwen/Qwen2.5-0.5B`** (494M parameters) into a stronger Urdu–English base model using **Continual Pre-Training (CPT)** with next-token prediction on packed 1,024-token sequences and **LoRA** (`r=32`, `alpha=64`, `dropout=0.05` across all 7 linear layers: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` — `17,596,416` trainable parameters, **3.44%** of the model).

Stage 2 ran in four steps under one isolated run ID (`stage2_2026-12-24_21-44-00`):
1. **Baseline Perplexity (Before CPT):** Evaluated untouched `Qwen/Qwen2.5-0.5B` (Base) and `Qwen/Qwen2.5-0.5B-Instruct` on held-out `val_ur.jsonl` (~503K tokens), `val_en.jsonl` (~500K tokens), and `test_ur.jsonl` (~500K tokens).
2. **Experiment 1 (Ratio Ablation — Investigation Question 1):** Trained 3 controlled 15M-token runs (`100% UR / 0% EN`, `75% UR / 25% EN`, `50% UR / 50% EN`) with **identical hyperparameters** (`effective batch = 32 seqs = 32,768 tokens/step`, `lr=2e-4`, cosine schedule, 5% warmup, 1.0 epoch, `seed=42`, `458` steps each).
3. **Main CPT (50M Tokens):** Scaled the winning **`75% Urdu / 25% English`** mix (inside the project's required 20–30% English replay buffer) to **50M tokens** (`49,979,392` packed tokens, `1,526` steps, 1.0 epoch) and merged the LoRA weights into a standalone 0.5B checkpoint.
4. **Verification & Stage 3 Handoff:** Loaded the merged Main CPT model, verified finite logits on both Urdu and English inputs, ran qualitative Urdu/English generation checks against Base, promoted the verified merged model to the canonical Stage 3 checkpoint path, and bundled all logs/plots/metrics into a final `.zip`.

---

## 2. Verified Stage 2 Results

All perplexity scores below were computed using exact sliding-window causal-LM evaluation (`max_length=1024`, `stride=512`, `0` NaN windows):

| Model | Tokens | Steps | Urdu Val PPL ↓ | Urdu Test PPL ↓ | English Val PPL ↓ | Δ Urdu PPL vs Base | Δ English PPL vs Base |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B` (Base)** | 0 | — | `12.602` | `12.202` | `13.453` | `0.000` | `0.000` |
| **`Qwen2.5-0.5B-Instruct`** | 0 | — | `13.655` | `13.191` | `14.513` | `+1.053` | `+1.060` |
| **Exp 1A (`100% UR / 0% EN`)** | 15M | 458 | `5.347` | `5.382` | `14.627` | `−7.255` | `+1.174` *(forgetting)* |
| **Exp 1B (`75% UR / 25% EN`)** | 15M | 458 | `5.591` | `5.630` | `13.461` | `−7.011` | `+0.008` *(~0 forgetting)* |
| **Exp 1C (`50% UR / 50% EN`)** | 15M | 458 | `5.934` | `5.964` | `13.342` | `−6.668` | `−0.111` |
| **Main CPT (`75% UR / 25% EN`)** | **50M** | **1,526** | **`4.412`** | **`4.482`** | **`13.702`** | **`−8.190` (−65.0%)** | **`+0.249` (+1.85%)** |

### Answer to Required Investigation Question 1
> *Does increasing the proportion of Urdu training data improve Urdu fluency at the expense of English performance?*

- **Yes.** Increasing Urdu from `50% → 75% → 100%` improves Urdu Val PPL monotonically (`5.934 → 5.591 → 5.347`), **but** removing the English replay buffer (`100/0`) degrades English Val PPL by **`+1.174` (+8.7%)**, showing clear catastrophic forgetting.
- **`75% Urdu / 25% English`** captures **96.6%** of the maximum 15M-token Urdu improvement while leaving English virtually unchanged (`+0.008`, or `+0.06%`).
- Scaling `75/25` to **50M tokens** further reduced Urdu Val PPL to **`4.412`** (−65.0% vs Base) and held-out Urdu Test PPL to **`4.482`** (−63.3% vs Base), while keeping English Val PPL at **`13.702`** (+1.85% — much better than even the 15M `100/0` run).

### Qualitative Check Summary (Base vs. Main CPT)
- **Urdu:** Base `Qwen2.5-0.5B` produced broken/nonsensical Urdu and repeated the prompt; Main CPT produced fluent, grammatical Urdu text.
- **English:** Main CPT retained natural, grammatical English continuations.
- **Failure-case note for Technical Report:** As expected for a 0.5B base model before SFT, Main CPT still exhibits occasional factual hallucinations in Urdu (e.g., listing extra countries/provinces in a geography continuation), saved in `qualitative_base_vs_cpt.json`.

### Hardware & Runtime Note
- **Session 1 (Colab Tesla T4, 16 GB, `fp16`, `bs=2 × accum=16`, gradient checkpointing ON):** Baseline, Exp 1A (`123.81 min`), Exp 1B (`112.44 min`), and Steps 1–300 of Exp 1C.
- **Session 2 (Colab NVIDIA L4, 24 GB, `bf16 + tf32`, `bs=4 × accum=8`, gradient checkpointing OFF):** Resumed Exp 1C from `checkpoint-300` (`19.51 min` for remaining 158 steps), Section 7 analysis, Main CPT 50M (`151.19 min`), qualitative check, and Section 9 final verification.

---

## 3. Exact Google Drive Folder Structure & What Every File Is For

All Stage 2 models, logs, plots, and backups live inside the shared Google Drive folder **`LLM-Project/`** (mounted in Colab at `/content/drive/MyDrive/LLM-Project/`).

### A. Checkpoints Folder (`LLM-Project/checkpoints/`)

```text
LLM-Project/checkpoints/
├── cpt_main_ur75_en25/
│   └── merged/                            <-- CANONICAL STAGE 3 INPUT (verified copy of Main CPT)
│       ├── model.safetensors              (942.3 MB — full standalone 0.5B merged weights)
│       ├── config.json
│       ├── generation_config.json
│       ├── tokenizer.json                 (10.9 MB)
│       ├── tokenizer_config.json
│       └── chat_template.jinja
│
└── stage2_2026-12-24_21-44-00/            <-- Isolated archive of ALL Stage 2 models from this run
    ├── cpt_exp1_ur100/                    (Experiment 1A — 100% UR / 0% EN, 15M)
    │   ├── adapter/                       (~70 MB — LoRA adapter weights + tokenizer only)
    │   ├── merged/                        (~955 MB — full merged standalone 0.5B model)
    │   └── checkpoint-450/, checkpoint-458/   (auto-resume snapshots; safe to delete if freeing space)
    ├── cpt_exp1_ur75/                     (Experiment 1B — 75% UR / 25% EN, 15M)
    │   ├── adapter/
    │   ├── merged/
    │   └── checkpoint-450/, checkpoint-458/
    ├── cpt_exp1_ur50/                     (Experiment 1C — 50% UR / 50% EN, 15M)
    │   ├── adapter/
    │   ├── merged/
    │   └── checkpoint-450/, checkpoint-458/
    └── cpt_main_ur75_en25/                (Main CPT — 75% UR / 25% EN, 50M)
        ├── adapter/                       (~70 MB — LoRA adapter for optional HF Hub upload)
        ├── merged/                        (~955 MB — full merged 0.5B model; copied to canonical path above)
        └── checkpoint-1400/, checkpoint-1526/ (auto-resume snapshots)
```

**What each subfolder inside a checkpoint means:**
- **`merged/` (~955 MB):** Full standalone model (`model.safetensors` + `config.json` + tokenizer). Loaded directly by **Stage 3 (`train_sft.py`)**, **Stage 4 (`eval_perplexity.py`, `eval_llm_judge.py`)**, and the **Gradio demo**.
- **`adapter/` (~70 MB):** Only the trained LoRA delta weights (`adapter_model.safetensors` + `adapter_config.json`). Lightweight option for hosting LoRA adapters on Hugging Face Hub.
- **`checkpoint-*/`:** Mid-training resume snapshots (weights + AdamW optimizer + LR scheduler). Only needed if a Colab run disconnects; once training finishes, they are not needed for Stage 3 or 4.

---

### B. Stage 2 Outputs Folder (`LLM-Project/stage2_cpt_outputs/`)

```text
LLM-Project/stage2_cpt_outputs/
└── stage2_2026-12-24_21-44-00/
    ├── run_metadata_stage2_2026-12-24_21-44-00.json     (date/time, GPU, hyperparameters, dataset check)
    ├── exp1_ratio_tradeoff_stage2_2026-12-24_21-44-00.png   (Experiment 1 Q1 chart for Technical Report)
    │
    ├── 00_baseline_2026-12-24_21-44-02/
    │   └── metrics/
    │       ├── ppl_base.json                            (Base Qwen2.5-0.5B PPL on val_ur, val_en, test_ur)
    │       └── ppl_instruct.json                        (Qwen2.5-0.5B-Instruct PPL on val_ur, val_en, test_ur)
    │
    ├── 01_exp1_ur100_en0_2026-12-24_22-57-21/
    │   ├── logs/exp1_ur100_en0_losses.csv               (step-by-step train/val_ur/val_en loss & PPL)
    │   ├── plots/exp1_ur100_en0_loss_curve.png          (loss curve figure for Technical Report)
    │   └── metrics/
    │       ├── exp1_ur100_en0_summary.json              (hyperparams, runtime, final eval loss/PPL)
    │       └── ppl_exp1_ur100_en0.json                  (sliding-window PPL on val_ur, val_en, test_ur)
    │
    ├── 02_exp1_ur75_en25_2026-12-25_01-06-31/
    │   ├── logs/exp1_ur75_en25_losses.csv
    │   ├── plots/exp1_ur75_en25_loss_curve.png
    │   └── metrics/{exp1_ur75_en25_summary.json, ppl_exp1_ur75_en25.json}
    │
    ├── 03_exp1_ur50_en50_2026-12-25_10-27-28/
    │   ├── logs/exp1_ur50_en50_losses.csv
    │   ├── plots/exp1_ur50_en50_loss_curve.png
    │   └── metrics/{exp1_ur50_en50_summary.json, ppl_exp1_ur50_en50.json}
    │
    ├── 04_main_cpt_ur75_en25_50m_2026-12-25_10-52-37/
    │   ├── logs/cpt_main_ur75_en25_losses.csv
    │   ├── plots/cpt_main_ur75_en25_loss_curve.png
    │   └── metrics/
    │       ├── cpt_main_ur75_en25_summary.json
    │       ├── ppl_cpt_main_ur75_en25.json
    │       └── qualitative_base_vs_cpt.json             (side-by-side Urdu & English text samples)
    │
    ├── 05_stage2_comparison_summary_2026-12-25_13-27-.../
    │   ├── metrics/
    │   │   ├── stage2_results_table.csv                 (master table — import into Excel/LaTeX)
    │   │   ├── stage2_results_table.md                  (master table — paste straight into report/docs)
    │   │   └── stage2_master_summary.json               (full verified JSON + Stage 3 handoff path)
    │   └── plots/exp1_ratio_tradeoff_stage2_2026-12-24_21-44-00.png
    │
    └── zips/
        ├── 00_baseline_2026-12-24_21-44-02.zip          (1.1 KB)
        ├── 01_exp1_ur100_en0_2026-12-24_22-57-21.zip    (67.2 KB)
        ├── 02_exp1_ur75_en25_2026-12-25_01-06-31.zip    (67.3 KB)
        ├── 03_exp1_ur50_en50_2026-12-25_10-27-28.zip    (68.7 KB)
        ├── 04_main_cpt_ur75_en25_50m_2026-12-25_10-52-37.zip (71.6 KB)
        └── 05_stage2_complete_bundle_stage2_2026-12-24_21-44-00.zip (475.8 KB — ALL Stage 2 logs/plots/metrics)
```

---

## 4. What Each Output Is Used For Next

| Output | Where It Is | Used For |
| :--- | :--- | :--- |
| `checkpoints/cpt_main_ur75_en25/merged/` | Google Drive | **Stage 3 (SFT):** Input `--base-model` for `CPT → SFT` in `notebooks/03_sft_training_colab.ipynb` |
| `checkpoints/.../cpt_main_ur75_en25/{adapter, merged}` | Google Drive | **Stage 4 (HF Hub):** Optional upload to `adeelnustllm/qalam-0.5b-cpt` |
| `05_stage2_complete_bundle_*.zip` | Google Drive `zips/` | **GitHub + Technical Report:** Contains every loss CSV, PNG plot, PPL JSON, qualitative check, and comparison table |
| `exp1_ratio_tradeoff_*.png` + `stage2_results_table.md` | Inside `05_stage2_comparison_summary_*/` | **Technical Report:** Directly answers Required Investigation Q1 |
| `qualitative_base_vs_cpt.json` | Inside `04_main_cpt_*/metrics/` | **Technical Report:** Qualitative examples & base-model failure-case analysis |

---

## 5. Next Step for Anyone Continuing This Project (Stage 3 — SFT)

Stage 2 is completely finished. To start **Stage 3 (Supervised Fine-Tuning & Experiment 2)**:
1. Open [notebooks/03_sft_training_colab.ipynb](notebooks/03_sft_training_colab.ipynb) on Colab GPU.
2. Train **`CPT → SFT`** using `--base-model /content/drive/MyDrive/LLM-Project/checkpoints/cpt_main_ur75_en25/merged` on `LLM-Project/qalam_data/sft/{sft_train.jsonl, sft_val.jsonl}`.
3. Train **`Direct SFT`** using `--base-model Qwen/Qwen2.5-0.5B` on the **exact same SFT dataset & hyperparameters** (answers Investigation Question 2).
4. *(Note: `src/train/train_sft.py` currently uses `warmup_ratio=0.05` — update it to integer `warmup_steps` before running on Colab's `transformers v5`, just like we fixed in `train_cpt.py`.)*
