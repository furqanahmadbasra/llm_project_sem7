# Qalam-0.5B: Bilingual (Urdu–English) Compact Language Model

Adapting **`Qwen/Qwen2.5-0.5B`** (base model) into a bilingual **Urdu–English** instruction-following assistant via:
1. **Stage 1 — Data Curation & Preprocessing (`DONE`):** Cleaned Urdu corpus (from Assignment 1) + **FineWeb-Edu** English replay buffer (`20–30%`), mixed by **exact Qwen2.5 token counts**, plus bilingual SFT instruction data (`28,500` train / `1,500` val ChatML rows).
2. **Stage 2 — Continual Pre-Training (CPT) & Experiment 1 (`DONE`):** Next-token prediction with LoRA (`r=32, alpha=64`) on `Qwen/Qwen2.5-0.5B`, controlled **Experiment 1** (`100/0`, `75/25`, `50/50` at 15M tokens), and **Main CPT** (`75/25` at 50M tokens — Urdu Val PPL dropped **`12.602 → 4.412`**, −65.0%, while English stayed at **`13.702`**). Full details, results, and Drive folder map in **[STAGE2.md](STAGE2.md)**.
3. **Stage 3 — Supervised Fine-Tuning (SFT) & Experiment 2 (`DONE`):** Controlled ChatML LoRA SFT (`28,500` train / `1,500` val rows, 2 epochs, `1,782` steps) comparing **`CPT → SFT` (`Qalam-0.5B`)** vs. **`Direct SFT` (No CPT)**. `CPT → SFT` beat `Direct SFT` by **−45.5% Urdu Val PPL** (`5.462` vs. `10.021`), beat official `Qwen2.5-0.5B-Instruct` (`13.655`) by **−60.0%**, and preserved English (`14.747` vs. `14.513`). Full details, results, and Drive folder map in **[STAGE3.md](STAGE3.md)**.
4. **Stage 4 — Evaluation, HF Hub, Demo & Report (`NEXT`):** Perplexity summary (Urdu & English), LLM-as-a-Judge on 50+ bilingual prompts (QA, summarization, translation), failure analysis, Gradio demo, Hugging Face upload (`adeelnustllm`), and 4–6 page technical report.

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
│   ├── preprocess/
│   │   ├── normalize.py              # Urdu Unicode + residual HTML/control-char cleaner
│   │   ├── audit_urdu_corpus.py      # Deep audit + Qwen2.5 token stats for A1 Urdu corpus
│   │   ├── build_cpt_datasets.py     # Streams FineWeb-Edu EN & builds exact token-mixed CPT JSONLs
│   │   └── prepare_sft_dataset.py    # Starter bilingual Urdu+EN ChatML SFT dataset builder
│   ├── train/
│   │   ├── train_cpt.py              # Reusable LoRA/QLoRA CPT trainer + loss curve logger
│   │   └── train_sft.py              # Reusable ChatML SFT trainer (CPT->SFT & Direct SFT)
│   └── eval/
│       ├── eval_perplexity.py        # Held-out Urdu & English PPL benchmark
│       └── eval_llm_judge.py         # LLM-as-a-Judge over 50+ bilingual prompts
├── notebooks/
│   ├── 01_prepare_cpt_data_colab.ipynb
│   ├── 02_cpt_training_colab.ipynb
│   ├── 03_sft_training_colab.ipynb
│   ├── 04_evaluation_colab.ipynb
│   └── runned_stages_all/            # Archived executed Stage 2 & Stage 3 Colab outputs (for reference only)
├── DRIVE.md                          # Complete Google Drive directory map (qalam_data, checkpoints, outputs)
├── STAGE2.md                         # Complete Stage 2 CPT summary, results & Drive folder guide
├── STAGE3.md                         # Complete Stage 3 SFT summary, results & Drive folder guide
├── data/
│   └── eval/
│       └── bilingual_prompts_template.jsonl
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

> **Important:** Raw/processed datasets, model weights, checkpoints, and `.env` secrets are **gitignored**. By default, source data lives in `data/text_data/` and generated datasets in `qalam_data/`, relative to the repository. In Colab, the notebooks use paths relative to the mounted Drive folder. Model checkpoints can also be hosted on Hugging Face Hub under **`adeelnustllm`**.

---

## Quick Setup

Choose **one** file for a fresh Python 3.12 environment. Run the commands from the repository root.

| Use case | Requirements file |
| --- | --- |
| Laptop or desktop without an NVIDIA GPU | `requirements-cpu.txt` |
| NVIDIA GPU with a CUDA 12.8 compatible driver | `requirements-nvidia.txt` |
| Stage 1 preprocessing only, on any machine | `requirements-preprocess.txt` |

With uv, the CPU setup is

```bash
uv venv --python 3.12
uv pip install -r requirements-cpu.txt
```

For NVIDIA or preprocessing, replace the filename in the install command. Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

If you use pip, create and activate a virtual environment first, then run `python -m pip install -r requirements-cpu.txt` or use the corresponding file above.

The CPU setup skips bitsandbytes. Use the NVIDIA setup for 4-bit QLoRA. The Colab training and evaluation notebooks install the NVIDIA file automatically.

Copy `.env.example` → `.env` for local runs (or use **Colab/Kaggle Secrets** for `HF_TOKEN` and `JUDGE_API_KEY`).

---

## End-to-End Pipeline Commands

### Stage 1 — Data Audit & CPT Dataset Build
```bash
# 1. Audit Assignment 1 Urdu corpus with Qwen2.5 tokenizer
python -m src.preprocess.audit_urdu_corpus \
  --a1-dir "data/text_data" \
  --out outputs/metrics/urdu_corpus_audit.json

# 2. Build clean Urdu/EN pools, validation sets, Experiment 1 mixes, and main 75/25 CPT corpus
python -m src.preprocess.build_cpt_datasets \
  --a1-dir "data/text_data" \
  --out-dir "qalam_data/cpt"

# 3. Prepare bilingual ChatML SFT dataset (starter template — customize HF dataset IDs as needed)
python -m src.preprocess.prepare_sft_dataset \
  --out-dir "qalam_data/sft"
```

### Stage 2 — CPT & Experiment 1
Run these commands from the repository root in Colab; the paths beginning with `../drive` are relative to the mounted Drive.
```bash
python -m src.train.train_cpt \
  --train-file "../drive/MyDrive/LLM-Project/qalam_data/cpt/exp1_ur75_en25_15m.jsonl" \
  --val-ur-file "../drive/MyDrive/LLM-Project/qalam_data/cpt/val_ur.jsonl" \
  --val-en-file "../drive/MyDrive/LLM-Project/qalam_data/cpt/val_en.jsonl" \
  --output-dir "../drive/MyDrive/LLM-Project/checkpoints/cpt_exp1_ur75" \
  --run-name "exp1_ur75_en25"
```

### Stage 3 — SFT & Experiment 2
```bash
# CPT -> SFT (uses the verified Main CPT merged model from Stage 2)
python -m src.train.train_sft \
  --base-model "../drive/MyDrive/LLM-Project/checkpoints/cpt_main_ur75_en25/merged" \
  --train-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_train.jsonl" \
  --val-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_val.jsonl" \
  --output-dir "../drive/MyDrive/LLM-Project/checkpoints/qalam_cpt_sft" \
  --run-name "cpt_plus_sft"

# Direct SFT baseline (Experiment 2: no CPT)
python -m src.train.train_sft \
  --base-model "Qwen/Qwen2.5-0.5B" \
  --train-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_train.jsonl" \
  --val-file "../drive/MyDrive/LLM-Project/qalam_data/sft/sft_val.jsonl" \
  --output-dir "../drive/MyDrive/LLM-Project/checkpoints/qalam_direct_sft" \
  --run-name "direct_sft"
```

### Stage 4 — Evaluation, Hugging Face Upload & Demo
```bash
python -m src.eval.eval_perplexity \
  --model-path "Qwen/Qwen2.5-0.5B" \
  --ur-val "../drive/MyDrive/LLM-Project/qalam_data/cpt/val_ur.jsonl" \
  --en-val "../drive/MyDrive/LLM-Project/qalam_data/cpt/val_en.jsonl" \
  --out outputs/metrics/ppl_base.json

python -m src.eval.eval_llm_judge \
  --prompts data/eval/bilingual_prompts.jsonl \
  --model-path "adeelnustllm/qalam-0.5b-sft" \
  --out outputs/metrics/judge_cpt_sft.json

python app/demo.py --model-path "adeelnustllm/qalam-0.5b-sft"
```

---

## Project Deliverables
1. **Code Repository:** `https://github.com/adeelHassan123/Qalam-0.5B`
2. **Model Weights:** Hosted on Hugging Face Hub (`https://huggingface.co/adeelnustllm`)
3. **Technical Report (4–6 pages):** Inside `report/`
4. **Live Demo:** Gradio interface in `app/demo.py`
