# Stage 3: Supervised Fine-Tuning (SFT) & Experiment 2 (`Qalam-0.5B`)

**Status:** Complete & Verified (`RUN_ID = stage3_2026-12-25_15-24-21`)
**Executed Notebook (archived outputs):** [notebooks/runned_stages_all/03_sft_training_colab_runned.ipynb](notebooks/runned_stages_all/03_sft_training_colab_runned.ipynb)
**Clean Reproducible Notebook:** [notebooks/03_sft_training_colab.ipynb](notebooks/03_sft_training_colab.ipynb)
**Training & Eval Scripts:** [src/train/train_sft.py](src/train/train_sft.py), [src/eval/eval_perplexity.py](src/eval/eval_perplexity.py)

---

## 1. What We Did in Stage 3

We instruction-tuned two models under **100% identical hyperparameters, dataset, and ChatML chat template** to produce our final bilingual assistant (`Qalam-0.5B`) and answer **Required Experimental Investigation Question 2**:

1. **Run 1 — `CPT → SFT` (`Qalam-0.5B`, Final Model):** Started from our verified Stage 2 merged Main CPT model (`LLM-Project/checkpoints/cpt_main_ur75_en25/merged`).
2. **Run 2 — `Direct SFT` (Experiment 2 Baseline, No CPT):** Started from untouched `Qwen/Qwen2.5-0.5B`.

### Controlled SFT Configuration (Identical for Both Runs)
- **Dataset (`LLM-Project/qalam_data/sft/`):** `28,500` train rows (`14,240` Urdu + `14,260` English) and `1,500` validation rows (`760` Urdu + `740` English) formatted with Qwen2.5-Instruct's ChatML template (`<|im_start|>`, `<|im_end|>`).
- **LoRA:** `r=32`, `alpha=64`, `dropout=0.05` across all 7 linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` — `17,596,416` trainable params, **3.44%** of model).
- **Training Schedule:** `2.0` epochs (`1,782` optimizer steps), effective batch size `32` (`bs=8 × accum=4` on A100-40GB), `lr=2e-4`, cosine schedule with 5% warmup (`89` steps), `max_seq_len=1024`, `bf16 + tf32`, `seed=42`.
- **ChatML Stop-Token Setup:** Kept `pad_token = <|endoftext|>` (`151643`) so `<|im_end|>` (`151645`) receives full training loss, and saved `eos_token_id = [151645, 151643]` in `merged/generation_config.json`.
- **Hardware & Runtime:** Single uninterrupted Google Colab **NVIDIA A100-SXM4-40GB** session (`0.9s/step`, `33.56 min` for `CPT → SFT`, `34.56 min` for `Direct SFT`).

---

## 2. Verified Stage 3 Results

All held-out perplexity scores use exact sliding-window evaluation (`max_length=1024`, `stride=512`, `0` NaN windows):

| Model | SFT Val UR Loss ↓ | SFT Val EN Loss ↓ | Post-SFT UR Val PPL ↓ | Post-SFT UR Test PPL ↓ | Post-SFT EN Val PPL ↓ | Steps | Train Time (A100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** *(Official Baseline)* | — | — | `13.655` | `13.191` | `14.513` | — | — |
| **`Direct SFT`** *(No CPT, Exp 2 Baseline)* | `0.9618` *(PPL 2.617)* | `1.3293` *(PPL 3.778)* | `10.021` | `9.630` | `14.479` | 1,782 | 34.56 min |
| **`CPT → SFT` (`Qalam-0.5B`)** *(Main Model)* | **`0.8904`** *(PPL 2.436)* | `1.3414` *(PPL 3.824)* | **`5.462`** | **`5.459`** | `14.747` | 1,782 | 33.56 min |

### Answer to Required Investigation Question 2
> *Does CPT followed by SFT outperform direct SFT of the original base model on bilingual instruction-following tasks?*

- **Yes, decisively.** Under identical SFT data and hyperparameters:
  - **`CPT → SFT` beats `Direct SFT` on Urdu by −45.5% Val PPL** (`5.462` vs. `10.021`) and **−43.3% Test PPL** (`5.459` vs. `9.630`).
  - **`CPT → SFT` beats `Direct SFT` on Urdu ChatML instruction-following loss** (`0.8904` vs. `0.9618`).
  - **`CPT → SFT` beats official `Qwen2.5-0.5B-Instruct` on Urdu by −60.0% Val PPL** (`5.462` vs. `13.655`).
  - **English performance is preserved:** `14.747` vs. `14.479` (`Direct SFT`) and `14.513` (official `Qwen2.5-0.5B-Instruct`) — confirming no catastrophic English forgetting.
  - **Alignment tax observation:** Just as official `Qwen2.5-0.5B-Instruct` has a ~`+1.0` PPL shift on raw prose over base `Qwen2.5-0.5B`, `CPT → SFT` shifts from `4.412 → 5.462` UR PPL and `13.702 → 14.747` EN PPL after ChatML alignment while still staying 2.5× better on Urdu than the official Instruct model.

### Qualitative Bilingual Chat Check (Section 6 — 6 Starter Prompts)
- **Urdu→English Translation (`tr_ur_en_01` — *"محنت کامیابی کی کنجی ہے۔"*):**
  - `Qwen2.5-0.5B-Instruct`: Collapsed into unrelated Arabic/Persian gibberish.
  - `CPT → SFT` & `Direct SFT`: Exact translation — **`"Hard work is the key to success."`**
- **Urdu Summarization (`sum_ur_01`):**
  - `Qwen2.5-0.5B-Instruct`: Code-switched into Persian (`"در اینجا ... نام دیگری..."`).
  - `CPT → SFT`: Stayed 100% in fluent Urdu.
- **English Summarization & QA (`sum_en_01`, `qa_en_01`):**
  - Both `CPT → SFT` and `Direct SFT` stayed coherent and grammatical in English.
- **Honest Failure Cases (for Technical Report Failure-Case Analysis):**
  1. **Small-model factual hallucination:** On short factual Urdu QA (`qa_ur_01`, capital of Pakistan), both 0.5B SFT models hallucinated the city name (`Direct SFT`: *"بھارت"*, `CPT → SFT`: *"بہادرآباد"*), even though `CPT → SFT`'s Urdu grammar and vocabulary were notably more natural.
  2. **Single stray end-of-turn token (`FilterWhere` / `핮` / ``):** Because LoRA trained attention/MLP projections while keeping `lm_head` frozen, the model occasionally emits 1 trailing token immediately before `<|im_end|>`. Strip trailing stray tokens cleanly in Stage 4 evaluation and the Gradio demo (`app/demo.py`).

---

## 3. Exact Google Drive Folder Structure & What Every File Contains

All Stage 3 outputs and models live inside Google Drive **`LLM-Project/`** (mounted in Colab at `/content/drive/MyDrive/LLM-Project/`).

### A. Checkpoints Folder (`LLM-Project/checkpoints/`)

```text
LLM-Project/checkpoints/
├── qalam_cpt_sft/
│   └── merged/                                <-- CANONICAL STAGE 4 / HF / DEMO MODEL (Main Qalam-0.5B)
│       ├── model.safetensors                  (~942 MB — standalone merged 0.5B weights)
│       ├── config.json
│       ├── generation_config.json             (includes eos_token_id=[151645, 151643])
│       ├── tokenizer.json                     (~10.9 MB)
│       ├── tokenizer_config.json
│       └── chat_template.jinja
│
├── qalam_direct_sft/
│   └── merged/                                <-- CANONICAL STAGE 4 MODEL (Direct SFT Exp 2 Baseline)
│       └── (same standalone merged files as above)
│
└── stage3_2026-12-25_15-24-21/                <-- Isolated archive of this Stage 3 run
    ├── qalam_cpt_sft/
    │   ├── adapter/                           (~70 MB — LoRA adapter weights + tokenizer)
    │   ├── merged/                            (~955 MB — full merged 0.5B model; copied to canonical path above)
    │   └── checkpoint-1600/, checkpoint-1782/ (auto-resume snapshots; not needed for Stage 4)
    └── qalam_direct_sft/
        ├── adapter/                           (~70 MB — LoRA adapter weights + tokenizer)
        ├── merged/                            (~955 MB — full merged 0.5B model; copied to canonical path above)
        └── checkpoint-1600/, checkpoint-1782/ (auto-resume snapshots; not needed for Stage 4)
```

### B. Stage 3 Outputs Folder (`LLM-Project/stage3_sft_outputs/`)

```text
LLM-Project/stage3_sft_outputs/
└── stage3_2026-12-25_15-24-21/
    ├── run_metadata_stage3_2026-12-25_15-24-21.json             (timestamp, A100 config, SFT hyperparams, dataset check)
    ├── exp2_bilingual_chat_samples_stage3_2026-12-25_15-24-21.json (side-by-side replies on 6 prompts)
    │
    ├── 01_cpt_plus_sft_2026-12-25_15-27-43/
    │   ├── logs/cpt_plus_sft_losses.csv                         (step-by-step train/val_ur/val_en loss & PPL)
    │   ├── plots/cpt_plus_sft_loss_curve.png                    (loss curve PNG for Technical Report)
    │   └── metrics/
    │       ├── cpt_plus_sft_summary.json                        (hyperparams, runtime, final eval loss/PPL)
    │       └── ppl_cpt_plus_sft.json                            (post-SFT PPL on val_ur, val_en, test_ur)
    │
    ├── 02_direct_sft_2026-12-25_16-03-08/
    │   ├── logs/direct_sft_losses.csv
    │   ├── plots/direct_sft_loss_curve.png
    │   └── metrics/
    │       ├── direct_sft_summary.json
    │       └── ppl_direct_sft.json
    │
    ├── 03_stage3_comparison_summary_2026-12-25_16-40-.../
    │   ├── plots/exp2_sft_comparison_stage3_2026-12-25_15-24-21.png  (Experiment 2 bar chart for Report)
    │   └── metrics/
    │       ├── stage3_results_table.csv                         (Experiment 2 comparison table — CSV)
    │       ├── stage3_results_table.md                          (Experiment 2 comparison table — Markdown)
    │       ├── stage3_master_summary.json                       (verified JSON + Stage 4 handoff paths)
    │       └── exp2_bilingual_chat_samples_stage3_2026-12-25_15-24-21.json
    │
    └── zips/
        ├── 01_cpt_plus_sft_2026-12-25_15-27-43.zip              (61.0 KB)
        ├── 02_direct_sft_2026-12-25_16-03-08.zip                (62.1 KB)
        └── 03_stage3_complete_bundle_stage3_2026-12-25_15-24-21.zip (167.6 KB — ALL Stage 3 logs/plots/metrics/samples)
```

---

## 4. How to Use Stage 3 Outputs Next

| Output | Where It Lives | How It Is Used Next |
| :--- | :--- | :--- |
| `checkpoints/qalam_cpt_sft/merged/` | Google Drive | **Stage 4 (Evaluation):** Main `Qalam-0.5B` model for 50+ prompt LLM-as-a-Judge.<br>**Phase 6 (HF Hub):** Upload to `adeelnustllm/qalam-0.5b-sft`.<br>**Phase 7 (Demo):** Pass to `app/demo.py --model-path ...`. |
| `checkpoints/qalam_direct_sft/merged/` | Google Drive | **Stage 4 (Evaluation):** Experiment 2 baseline for head-to-head LLM-as-a-Judge vs `CPT → SFT`.<br>**Phase 6 (HF Hub):** Optional upload to `adeelnustllm/qalam-0.5b-direct-sft`. |
| `03_stage3_complete_bundle_*.zip` | Google Drive `zips/` | **Technical Report + GitHub:** Contains all Stage 3 loss CSVs, loss curve PNGs, PPL JSONs, chat comparison JSON, and Experiment 2 comparison plot/tables. |
| `exp2_bilingual_chat_samples_*.json` | Drive & inside bundle zip | **Technical Report:** Side-by-side qualitative examples & honest failure-case analysis. |

---

## 5. Next Step (Stage 4 — Evaluation, HF Hub, Demo & Report)

Stage 3 is completely finished. Next steps:
1. Build the **50+ curated bilingual evaluation prompt set** (`data/eval/bilingual_prompts.jsonl` across QA, summarization, and translation in Urdu & English).
2. Run **Stage 4 (`notebooks/04_evaluation_colab.ipynb`)**: LLM-as-a-Judge across `Base`, `Qwen2.5-0.5B-Instruct`, `Direct SFT`, and `CPT → SFT`, plus failure-case analysis.
3. Upload verified checkpoints to **Hugging Face Hub (`adeelnustllm`)**, test the **Gradio demo (`app/demo.py`)**, and compile the **4–6 page Technical Report** in `report/`.
