# Stage 3: Supervised Fine-Tuning (SFT) & Experiment 2 (`Qalam-0.5B`)

**Status:** Complete, Fixed & Verified (`RUN_ID = stage3__new__2026-12-26_21-00-29`)  
**Published Models on Hugging Face Hub:**
- **Main Model (`CPT → SFT`):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft
- **Exp 2 Baseline (`Direct SFT`, No CPT):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft

**Executed Notebook (Final Fixed Run):** [notebooks/runned_stages_all/03_sft_training_colab_new_.ipynb](notebooks/runned_stages_all/03_sft_training_colab_new_.ipynb)  
**Clean Reproducible Notebook:** [notebooks/03_sft_training_colab.ipynb](notebooks/03_sft_training_colab.ipynb)  
**Training & Eval Scripts:** [src/train/train_sft.py](src/train/train_sft.py), [src/eval/eval_perplexity.py](src/eval/eval_perplexity.py)  
**Bug Fix Postmortem (v1 → v2):** [BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)  
**Stage 4 LLM-as-a-Judge Results:** [STAGE4.md](STAGE4.md)

---

## 1. What We Did in Stage 3

We instruction-tuned two models under **100% identical hyperparameters, dataset, ChatML template, and stop-token training** to produce our final bilingual assistant (`Qalam-0.5B`) and answer **Required Experimental Investigation Question 2**:

1. **Run 1 — `CPT → SFT` (`Qalam-0.5B`, Final Model):** Started from our verified Stage 2 merged Main CPT model (`LLM-Project/checkpoints/cpt_main_ur75_en25/merged`).
2. **Run 2 — `Direct SFT` (Experiment 2 Baseline, No CPT):** Started from untouched `Qwen/Qwen2.5-0.5B`.

### Controlled SFT Configuration (Identical for Both Runs — Final Fixed v2)
- **Dataset (`LLM-Project/qalam_data/sft/`):** `28,500` train rows (`14,240` Urdu + `14,260` English) and `1,500` validation rows (`760` Urdu + `740` English) formatted with Qwen2.5-Instruct's ChatML template (`<|im_start|>`, `<|im_end|>`).
- **LoRA + Chat Boundary Token Fix:** `r=32`, `alpha=64`, `dropout=0.05` across all 7 linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) **plus `--train-chat-tokens` (`trainable_token_indices=[151644, 151645]`)** via `SafeSFTTrainer` (`17,598,208` trainable params, **3.44%** of model — only 1,792 extra weights to cleanly separate `<|im_start|>` and `<|im_end|>` from 2,255 unused base embedding rows; see [BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)).
- **Training Schedule:** `2.0` epochs (`1,782` optimizer steps), effective batch size `32` (`bs=16 × accum=2` on A100-80GB), `lr=2e-4`, cosine schedule with 5% warmup (`89` steps), `max_seq_len=1024`, `bf16 + tf32`, `seed=42`.
- **ChatML Stop-Token Setup:** Kept `pad_token = <|endoftext|>` (`151643`) so `<|im_end|>` (`151645`) receives full training loss, saved `eos_token_id = [151645, 151643]` in `merged/generation_config.json`, and verified `<|im_end|>` near-duplicate `lm_head` rows dropped **`2,256 → 1`** on disk after merging.
- **Hardware & Runtime:** Single uninterrupted Google Colab **NVIDIA A100-SXM4-80GB** session (`0.6s/step`, `23.69 min` for `CPT → SFT`, `24.70 min` for `Direct SFT`).

---

## 2. Verified Stage 3 Results (Final Fixed v2 Run: `stage3__new__2026-12-26_21-00-29`)

All held-out perplexity scores use exact sliding-window evaluation (`max_length=1024`, `stride=512`, `0` NaN windows):

| Model | SFT Val UR Loss ↓ | SFT Val EN Loss ↓ | Post-SFT UR Val PPL ↓ | Post-SFT UR Test PPL ↓ | Post-SFT EN Val PPL ↓ | `<\|im_end\|>` Dups (`cos>0.9999`) | Train Time (A100-80GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** *(Official Baseline)* | — | — | `13.655` | `13.191` | `14.513` | `1` | — |
| **`Direct SFT`** *(No CPT, Fixed v2)* | `0.6784` *(PPL 1.971)* | `1.1121` *(PPL 3.041)* | `9.999` | `9.604` | `14.573` | **`1`** *(from 2,256)* | 24.70 min |
| **`CPT → SFT` (`Qalam-0.5B`)** *(Main, Fixed v2)* | **`0.6084`** *(PPL 1.838)* | `1.1233` *(PPL 3.075)* | **`5.496`** | **`5.490`** | `14.818` | **`1`** *(from 2,256)* | 23.69 min |

### Before-Fix (v1) vs. After-Fix (v2) Stage 3 Comparison

| Metric | Old Stage 3 v1 (`stage3_2026-12-25`, Frozen Embeddings) | New Stage 3 v2 (`stage3__new__2026-12-26`, `--train-chat-tokens`) | Improvement |
| :--- | :---: | :---: | :--- |
| **`CPT → SFT` SFT Val UR Loss** | `0.8904` (PPL `2.44`) | **`0.6084` (PPL `1.84`)** | **−0.2820 better!** |
| **`CPT → SFT` SFT Val EN Loss** | `1.3414` (PPL `3.82`) | **`1.1233` (PPL `3.07`)** | **−0.2181 better!** |
| **`Direct SFT` SFT Val UR Loss** | `0.9618` (PPL `2.62`) | **`0.6784` (PPL `1.97`)** | **−0.2834 better!** |
| **`<\|im_end\|>` `lm_head` Near-Duplicates** | `2,256` *(broken stopping)* | **`1`** *(clean stopping)* | **100% separated!** |
| **50-Prompt Diagnostic Stray Artifacts (`CPT→SFT` / `Direct`)** | `34/50` / `36/50` | **`0/50` / `0/50`** | **100% eliminated!** |
| **50-Prompt Diagnostic Token-Limit Cutoffs (`CPT→SFT` / `Direct`)** | `17/50` / `14/50` | **`0/50` / `0/50`** | **100% eliminated!** |

### Clear Interpretation & Answer to Investigation Question 2 (Stage 3 + Stage 4)
> *Does CPT followed by SFT outperform direct SFT of the original base model on bilingual instruction-following tasks?*

- **On Urdu Language Modeling & SFT Alignment (Stage 3):** **Yes, decisively.** Under identical SFT data and hyperparameters:
  - **`CPT → SFT` beats `Direct SFT` by −45.0% Urdu Val PPL** (`5.496` vs. `9.999`) and **−42.8% Urdu Test PPL** (`5.490` vs. `9.604`).
  - **`CPT → SFT` beats `Direct SFT` on Urdu ChatML SFT validation loss** (`0.6084` vs. `0.6784`).
  - **`CPT → SFT` beats official `Qwen2.5-0.5B-Instruct` by −59.8% Urdu Val PPL** (`5.496` vs. `13.655`).
  - **English is fully preserved:** `14.818` vs. `14.573` (`Direct SFT`) and `14.513` (official `Qwen2.5-0.5B-Instruct`).
- **On Downstream Stage 4 LLM-as-a-Judge (see [STAGE4.md](STAGE4.md)):**
  - **`Qalam-0.5B` (`3.396`) beats official `Qwen2.5-0.5B-Instruct` (`2.762`) by `+0.634` (`39–9` wins)** and beats `Direct SFT` across **both Translation directions (`3.075` vs `2.925`)**, while `Direct SFT` slightly edged ahead overall (`3.529` vs `3.396`) primarily due to 2 Urdu summarization formatting outliers (`qalam_sum_ur_08`, `qalam_sum_ur_09`) where `Qalam-0.5B` echoed `"Reasoning:"` labels from the `urdu-instruct` SFT dataset.

---

## 3. Exact Google Drive Folder Structure

All Stage 3 outputs and models live inside Google Drive **`LLM-Project/`** (mounted in Colab at `/content/drive/MyDrive/LLM-Project/`).

### A. Checkpoints Folder (`LLM-Project/checkpoints/`)

```text
LLM-Project/checkpoints/
├── qalam_cpt_sft/
│   └── merged/                                <-- CANONICAL FINAL MODEL (Promoted from stage3__new__, published on HF)
│       ├── model.safetensors                  (~942 MB — standalone merged 0.5B weights; <|im_end|> dups = 1)
│       ├── README.md                          (Hugging Face model card)
│       ├── config.json
│       ├── generation_config.json             (includes eos_token_id=[151645, 151643])
│       ├── tokenizer.json                     (~10.9 MB)
│       ├── tokenizer_config.json
│       └── chat_template.jinja
│
├── qalam_direct_sft/
│   └── merged/                                <-- CANONICAL EXP 2 BASELINE (Promoted from stage3__new__, published on HF)
│       └── (same standalone merged files + README.md)
│
├── stage3__new__2026-12-26_21-00-29/          <-- FINAL FIXED Stage 3 run archive (--train-chat-tokens)
│   ├── qalam_cpt_sft/{adapter/, merged/, checkpoint-1600/, checkpoint-1782/}
│   └── qalam_direct_sft/{adapter/, merged/, checkpoint-1600/, checkpoint-1782/}
│
└── stage3_2026-12-25_15-24-21/                <-- ARCHIVED pre-fix v1 run (kept untouched for audit comparison)
    ├── qalam_cpt_sft/{adapter/, merged/, checkpoint-1600/, checkpoint-1782/}
    └── qalam_direct_sft/{adapter/, merged/, checkpoint-1600/, checkpoint-1782/}
```

### B. Stage 3 Outputs Folder (`LLM-Project/stage3_sft_outputs/`)

```text
LLM-Project/stage3_sft_outputs/
├── stage3__new__2026-12-26_21-00-29/          <-- FINAL FIXED Stage 3 outputs (use these plots/tables for Report!)
│   ├── run_metadata_stage3__new__2026-12-26_21-00-29.json
│   ├── exp2_bilingual_chat_samples_stage3__new__2026-12-26_21-00-29.json
│   ├── 01_cpt_plus_sft_2026-12-26_21-07-56/{logs/, plots/, metrics/}
│   ├── 02_direct_sft_2026-12-26_21-33-28/{logs/, plots/, metrics/}
│   ├── 03_stage3_comparison_summary_*/{plots/, metrics/}
│   └── zips/
│       ├── 01_cpt_plus_sft_2026-12-26_21-07-56.zip
│       ├── 02_direct_sft_2026-12-26_21-33-28.zip
│       └── 03_stage3_complete_bundle_stage3__new__2026-12-26_21-00-29.zip
│
└── stage3_2026-12-25_15-24-21/                <-- ARCHIVED pre-fix v1 outputs (for before/after bug comparison)
```

---

## 4. Next Steps (Completed & Remaining)
- **Stage 4 Evaluation & Hugging Face Publication:** **Complete!** See [STAGE4.md](STAGE4.md) and https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft.
- **Remaining Deliverables:** Test the Gradio live demo ([app/demo.py](app/demo.py)) against `furqanahmadbasra/qalam-0.5b-sft` and compile the 4–6 page Technical Report in `report/`.
