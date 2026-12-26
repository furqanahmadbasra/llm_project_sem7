# Qalam-0.5B: Bilingual (Urdu–English) Compact Language Model

Adapting **`Qwen/Qwen2.5-0.5B`** (base model) into a bilingual **Urdu–English** instruction-following assistant via a reproducible two-stage post-pretraining pipeline:

1. **Stage 1 — Data Curation & Preprocessing (`DONE`):** Cleaned Urdu corpus (from Assignment 1) + **FineWeb-Edu** English replay buffer (`25%`, inside the 20–30% requirement), mixed by **exact Qwen2.5 token counts**, plus bilingual ChatML SFT instruction data (`28,500` train / `1,500` val rows).
2. **Stage 2 — Continual Pre-Training (CPT) & Experiment 1 (`DONE`):** LoRA CPT (`r=32, alpha=64`) on `Qwen/Qwen2.5-0.5B`, controlled **Experiment 1** (`100/0`, `75/25`, `50/50` at 15M tokens), and **Main CPT** (`75/25` at 50M tokens — Urdu Val PPL dropped **`12.602 → 4.412`**, **−65.0%**, while English stayed at **`13.702`**). Full details in **[STAGE2.md](STAGE2.md)**.
3. **Stage 3 — Supervised Fine-Tuning (SFT) & Experiment 2 (`DONE — Fixed v2`):** Controlled ChatML LoRA SFT (`28,500` train / `1,500` val rows, 2 epochs, `1,782` steps) with **`--train-chat-tokens`** (`trainable_token_indices=[151644, 151645]`) comparing **`CPT → SFT` (`Qalam-0.5B`)** vs. **`Direct SFT` (No CPT)**. `CPT → SFT` beat `Direct SFT` by **−45.0% Urdu Val PPL** (`5.496` vs. `9.999`), beat official `Qwen2.5-0.5B-Instruct` (`13.655`) by **−59.8%**, achieved **`0%` stray turn endings**, and preserved English (`14.818` vs. `14.513`). Full details in **[STAGE3.md](STAGE3.md)** and **[BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)**.
4. **Stage 4 — Evaluation, LLM-as-a-Judge & Hugging Face Hosting (`DONE`):** Evaluated all 4 models (`Base`, `Instruct`, `Direct SFT`, `Qalam-0.5B`) on **60 balanced bilingual prompts** (QA, Summarization, Translation) using Groq **`openai/gpt-oss-120b`** (1–5 rubric). **`Qalam-0.5B` scored `3.396` vs. official `Qwen2.5-0.5B-Instruct`'s `2.762` (`+0.634`, winning 39–9)**, nearly doubled `Instruct` in Urdu (`2.675` vs. `1.442`), beat `Instruct` in English (`4.117` vs. `4.083`, zero forgetting), and led all models in bilingual Translation (`3.075`). Full details in **[STAGE4.md](STAGE4.md)**.

### Hosted Model Weights (Hugging Face Hub)
- **Main Final Model (`CPT → SFT`):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft
- **Stage 2 CPT Model (`50M, 75/25`):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt
- **Exp 2 Baseline (`Direct SFT`, No CPT):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft

---

## Repository Layout

```text
Qalam-0.5B/
├── configs/
│   └── project_config.py             # Shared IDs, relative paths, token budgets, ratios, LoRA defaults
├── docs/
│   ├── PROJECT_PHASES.md             # End-to-end phases mapped to project objectives & checklist
│   ├── TEAM_WORKFLOW.md              # Stage-by-stage workflow & exact file handoff contract
│   └── Semester Project.pdf          # Project specification
├── src/
│   ├── chat_output.py                # ChatML stop-token decoding & ending diagnostics
│   ├── preprocess/
│   │   ├── normalize.py              # Urdu Unicode + residual HTML/control-char cleaner
│   │   ├── audit_urdu_corpus.py      # Deep audit + Qwen2.5 token stats for A1 Urdu corpus
│   │   ├── build_cpt_datasets.py     # Streams FineWeb-Edu EN & builds exact token-mixed CPT JSONLs
│   │   └── prepare_sft_dataset.py    # Bilingual Urdu+EN ChatML SFT dataset builder
│   ├── train/
│   │   ├── train_cpt.py              # Reusable LoRA/QLoRA CPT trainer + loss curve logger
│   │   └── train_sft.py              # Reusable ChatML SFT trainer + --train-chat-tokens fix
│   └── eval/
│       ├── eval_perplexity.py        # Held-out Urdu & English PPL benchmark
│       ├── eval_llm_judge.py         # LLM-as-a-Judge (Groq multi-key rotation & Gemini)
│       ├── build_benchmark.py        # Optional 300-prompt audited benchmark builder
│       └── audit_benchmark.py        # Contamination & SHA-256 audit
├── notebooks/
│   ├── 01_prepare_cpt_data_colab.ipynb
│   ├── 02_cpt_training_colab.ipynb
│   ├── 03_sft_training_colab.ipynb
│   ├── 04_evaluation_colab.ipynb     # All-in-one Stage 4 evaluation, grading & HF publishing
│   └── runned_stages_all/            # Archived executed Stage 2, 3, 4 runs & diagnostics
├── DRIVE.md                          # Complete Google Drive directory map (qalam_data, checkpoints, outputs)
├── STAGE2.md                         # Stage 2 CPT summary, Exp 1 results & Drive guide
├── STAGE3.md                         # Stage 3 SFT summary (Fixed v2), Exp 2 results & Drive guide
├── STAGE4.md                         # Stage 4 LLM-as-a-Judge results, interpretation & HF links
├── BUG_IN_STAGE_3_AND_4.md           # Root-cause postmortem & before/after proof of the <|im_end|> fix
├── data/
│   └── eval/                         # Evaluation prompt templates, manifests & benchmark README
├── app/
│   └── demo.py                       # Gradio bilingual chat UI
├── outputs/
│   ├── logs/                         # Training logs
│   ├── metrics/                      # Audit JSONs, PPL, Judge scores
│   └── plots/                        # Loss curves & comparison charts
├── report/                           # 4–6 page Technical Report & figures
├── requirements-preprocess.txt       # Lightweight Stage 1 deps
├── requirements-common.txt           # Shared dependencies for both hardware options
├── requirements-cpu.txt              # CPU-only PyTorch
├── requirements-nvidia.txt           # CUDA PyTorch and bitsandbytes
└── .env.example                      # Safe env template (never commit .env!)
```

> **Important:** Raw/processed datasets, model weights, checkpoints, and `.env` secrets are **gitignored**. Large training data and checkpoints live on Google Drive (`LLM-Project/`) and verified final models are hosted on Hugging Face Hub under **`furqanahmadbasra`**.

---

## Quick Setup

Choose **one** file for a fresh Python 3.12 environment. Run commands from the repository root.

| Use case | Requirements file |
| --- | --- |
| Laptop or desktop without an NVIDIA GPU | `requirements-cpu.txt` |
| NVIDIA GPU with a CUDA 12.8 compatible driver | `requirements-nvidia.txt` |
| Stage 1 preprocessing only, on any machine | `requirements-preprocess.txt` |

```bash
uv venv --python 3.12
uv pip install -r requirements-cpu.txt
```

Copy `.env.example` → `.env` for local runs (never commit API keys!).

---

## End-to-End Pipeline Commands

### Stage 1 — Data Audit & CPT Dataset Build
```bash
python -m src.preprocess.audit_urdu_corpus --a1-dir "data/text_data" --out outputs/metrics/urdu_corpus_audit.json
python -m src.preprocess.build_cpt_datasets --a1-dir "data/text_data" --out-dir "qalam_data/cpt"
python -m src.preprocess.prepare_sft_dataset --out-dir "qalam_data/sft"
```

### Stage 2 — CPT & Experiment 1
```bash
python -m src.train.train_cpt \
  --train-file "../drive/MyDrive/LLM-Project/qalam_data/cpt/cpt_main_ur75_en25_50m.jsonl" \
  --val-ur-file "../drive/MyDrive/LLM-Project/qalam_data/cpt/val_ur.jsonl" \
  --val-en-file "../drive/MyDrive/LLM-Project/qalam_data/cpt/val_en.jsonl" \
  --output-dir "../drive/MyDrive/LLM-Project/checkpoints/cpt_main_ur75_en25" \
  --run-name "cpt_main_ur75_en25" --merge-and-save
```

### Stage 3 — SFT & Experiment 2 (with `--train-chat-tokens` fix)
```bash
# CPT -> SFT (Main Qalam-0.5B)
python -m src.train.train_sft \
  --base-model "../drive/MyDrive/LLM-Project/checkpoints/cpt_main_ur75_en25/merged" \
  --train-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_train.jsonl" \
  --val-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_val.jsonl" \
  --output-dir "../drive/MyDrive/LLM-Project/checkpoints/qalam_cpt_sft" \
  --run-name "cpt_plus_sft" --train-chat-tokens --merge-and-save

# Direct SFT baseline (Experiment 2: no CPT)
python -m src.train.train_sft \
  --base-model "Qwen/Qwen2.5-0.5B" \
  --train-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_train.jsonl" \
  --val-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_val.jsonl" \
  --output-dir "../drive/MyDrive/LLM-Project/checkpoints/qalam_direct_sft" \
  --run-name "direct_sft" --train-chat-tokens --merge-and-save
```

### Stage 4 — Evaluation & Live Demo
```bash
python -m src.eval.eval_llm_judge \
  --prompts data/eval/development.jsonl \
  --model-path "furqanahmadbasra/qalam-0.5b-sft" \
  --out outputs/metrics/judge_cpt_sft.json

python app/demo.py --model-path "furqanahmadbasra/qalam-0.5b-sft"
```

---

## Project Deliverables
1. **Code Repository:** `https://github.com/furqanahmadbasra/llm_project_sem7`
2. **Model Weights (Live on Hugging Face Hub):**
   - https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft
   - https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt
   - https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft
3. **Technical Report (4–6 pages):** Inside `report/`
4. **Live Demo:** Gradio interface in [app/demo.py](app/demo.py)
