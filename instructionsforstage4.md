# Instructions for Stage 4: Evaluation, Hugging Face Upload, Demo & Report (`Qalam-0.5B`)

> **STATUS UPDATE (COMPLETED):** **Stage 4 Evaluation (60-prompt bilingual LLM-as-a-Judge) and Hugging Face Hub Model Publication are now 100% COMPLETE & VERIFIED!**
> - Full Stage 4 results & analysis: **[STAGE4.md](STAGE4.md)**
> - Stage 3/4 stop-token bug root cause & fix proof: **[BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)**
> - Live Hugging Face models: [`furqanahmadbasra/qalam-0.5b-sft`](https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft), [`furqanahmadbasra/qalam-0.5b-cpt`](https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt), [`furqanahmadbasra/qalam-0.5b-direct-sft`](https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft)
> - **Only Steps 5 & 6 below remain:** testing the live Gradio Demo ([app/demo.py](app/demo.py)) and writing the 4–6 page Technical Report in `report/`.

---

This guide originally outlined **everything needed to complete Stage 4** (and the final project deliverables). Stages 1, 2, 3, 4, and Hugging Face Hub publishing are now **100% complete and verified** — **no more model training or evaluation is required**.

---

## 1. What Is Already Done (Do NOT Re-Run)

- **Stage 1 (Data Curation):** All CPT & SFT datasets are on Google Drive under `LLM-Project/qalam_data/`.
- **Stage 2 (CPT & Experiment 1):** Completed & verified ([STAGE2.md](STAGE2.md)). Perplexity (PPL) is already computed for `Base`, `Instruct`, `Exp1 100/0`, `Exp1 75/25`, `Exp1 50/50`, and `Main CPT (50M)`.
- **Stage 3 (SFT & Experiment 2):** Completed & verified ([STAGE3.md](STAGE3.md)). Perplexity (PPL) is already computed for `CPT → SFT` (`Qalam-0.5B`) and `Direct SFT` (No CPT).
- **Google Drive Map:** See [DRIVE.md](DRIVE.md) for every folder and file path.

### Verified Models Ready on Google Drive (`LLM-Project/checkpoints/`)
| Model Name | Role in Stage 4 | Exact Path / Hugging Face ID |
| :--- | :--- | :--- |
| **`Qwen2.5-0.5B`** | Untouched base baseline | `Qwen/Qwen2.5-0.5B` |
| **`Qwen2.5-0.5B-Instruct`** | Official instruction-tuned baseline | `Qwen/Qwen2.5-0.5B-Instruct` |
| **`Main CPT` (50M, 75/25)** | Pre-SFT Urdu-adapted model (optional HF upload) | `/content/drive/MyDrive/LLM-Project/checkpoints/cpt_main_ur75_en25/merged` |
| **`Direct SFT` (No CPT)** | Experiment 2 baseline (head-to-head vs `Qalam-0.5B`) | `/content/drive/MyDrive/LLM-Project/checkpoints/qalam_direct_sft/merged` |
| **`CPT → SFT` (`Qalam-0.5B`)** | **Final Main Model** | `/content/drive/MyDrive/LLM-Project/checkpoints/qalam_cpt_sft/merged` |

---

## 2. Prerequisites Before Running Stage 4

1. **Google Drive Shortcut:** Make sure `LLM-Project` is added as a shortcut in your **My Drive** so Colab can access `/content/drive/MyDrive/LLM-Project/`.
2. **Colab GPU:** A **free T4 GPU** is enough (inference only, ~2 GB VRAM used, ~18–30 min total).
3. **Colab Secrets (left sidebar 🔑 icon — NEVER hardcode or commit keys):**
   - `JUDGE_API_KEY`: Gemini API key from Google AI Studio for LLM-as-a-Judge scoring.
   - `JUDGE_MODEL`: Set to `gemini-3.5-flash-lite` for the current evaluator.
   - `HF_TOKEN`: Hugging Face **Write** token for uploading final models to Hugging Face Hub (`adeelnustllm`).

---

## 3. Step-by-Step Tasks for Stage 4

### Step 1 — Create the 50+ Curated Bilingual Prompt Set (`data/eval/bilingual_prompts.jsonl`)
- Currently `data/eval/bilingual_prompts_template.jsonl` only has **6 starter prompts**.
- Expand it into **`data/eval/bilingual_prompts.jsonl`** with **60 balanced bilingual prompts** (meets and exceeds the project's **50+** requirement):
  - **QA:** 10 Urdu + 10 English = **20**
  - **Summarization:** 10 Urdu + 10 English = **20**
  - **Translation:** 10 Urdu→English + 10 English→Urdu = **20**
- Keep the exact JSONL schema from `bilingual_prompts_template.jsonl`:
  ```json
  {"id": "qa_ur_01", "category": "qa", "lang": "ur", "expected_lang": "ur", "prompt": "..."}
  ```
- Commit `data/eval/bilingual_prompts.jsonl` to GitHub before running Colab.

---

### Step 2 — Update `src/eval/eval_llm_judge.py` & `notebooks/04_evaluation_colab.ipynb`
Before running on Colab, make sure `src/eval/eval_llm_judge.py` has:
1. **`dtype=`** instead of deprecated `torch_dtype=` (Colab uses `transformers v5`).
2. **Proper ChatML stop tokens:** pass `eos_token_id = [<|im_end|>, <|endoftext|>]` during `model.generate(...)`.
3. **Turn endings.** Keep token IDs, raw text and the uncorrected visible answer for scoring. Record any presentation cleanup separately. See [the diagnostic notes](data/eval/README.md#turn-endings).
4. **Rate-limit retry / backoff:** add short sleep + retry on `429` errors so 240 Gemini API calls (4 models × 60 prompts) finish cleanly on free or paid API tiers.
5. **Isolated Drive outputs + zip backups:** save everything under `LLM-Project/stage4_eval_outputs/stage4_<DATE_TIME>/` and download `.zip` backups just like Stages 2 and 3.

---

### Step 3 — Run LLM-as-a-Judge Evaluation on All 4 Models (Colab T4)
Run `notebooks/04_evaluation_colab.ipynb` on all **4 models** using the same **60 prompts**:
1. `Qwen/Qwen2.5-0.5B` → `judge_base.json`
2. `Qwen/Qwen2.5-0.5B-Instruct` → `judge_instruct.json`
3. `checkpoints/qalam_direct_sft/merged` → `judge_direct_sft.json`
4. `checkpoints/qalam_cpt_sft/merged` → `judge_cpt_sft.json`

Each response is scored **1–5** on 4 criteria:
- **Fluency** (grammar, naturalness, script quality)
- **Accuracy** (factual correctness & completeness)
- **Instruction Following** (follows QA / summarization / translation instructions)
- **Language Consistency** (stays in the expected language without unwanted code-switching)

**Required Stage 4 Outputs to Save (`outputs/metrics/` + `outputs/plots/` + Drive `stage4_eval_outputs/`):**
- Per-model judge JSONs (`judge_base.json`, `judge_instruct.json`, `judge_direct_sft.json`, `judge_cpt_sft.json`)
- Master benchmark comparison table (CSV + Markdown) combining:
  - **Perplexity (from Stages 2 & 3):** `Base`, `Instruct`, `Exp1 (100/0, 75/25, 50/50)`, `Main CPT`, `Direct SFT`, `CPT → SFT`
  - **LLM-as-a-Judge averages (from Stage 4):** Overall + Urdu vs English + per category (QA / Summarization / Translation)
- Comparison bar charts (PNG) for the Technical Report
- **Failure-Case Analysis file (`failure_cases.md` / `.json`):** Collect real concrete examples of:
  1. Factual hallucinations (e.g., 0.5B small-model knowledge limits in Urdu QA)
  2. Unwanted code-switching (especially in `Qwen2.5-0.5B-Instruct` vs `Qalam-0.5B`)
  3. English forgetting comparison (100/0 CPT vs 75/25 CPT vs SFT)
  4. Observed trailing tokens in the merged SFT models

---

### Step 4 — Upload Verified Models to Hugging Face Hub (Deliverable 2)
Using `HF_TOKEN` from Colab Secrets (never commit tokens), upload the verified merged models to **`https://huggingface.co/adeelnustllm`**:
- **Required (Main Model):** `checkpoints/qalam_cpt_sft/merged` → `adeelnustllm/qalam-0.5b-sft`
- **Recommended (Stage 2 CPT):** `checkpoints/cpt_main_ur75_en25/merged` → `adeelnustllm/qalam-0.5b-cpt`
- **Optional (Exp 2 Baseline):** `checkpoints/qalam_direct_sft/merged` → `adeelnustllm/qalam-0.5b-direct-sft`

Add a short `README.md` model card to each Hugging Face repo (base model, training data mix, ChatML usage snippet, and known limitations) and verify that `AutoModelForCausalLM.from_pretrained("adeelnustllm/qalam-0.5b-sft")` loads and generates cleanly.

---

### Step 5 — Test the Live Bilingual Chat Demo (Deliverable 4)
Test [app/demo.py](app/demo.py) against the hosted model (or local/Drive merged model):
```bash
python app/demo.py --model-path "adeelnustllm/qalam-0.5b-sft"
```
- Verify Urdu QA, English QA, Urdu summarization, and Urdu↔English translation all respond cleanly in the Gradio UI.
- Optionally deploy to Hugging Face Spaces or launch with `--share` for the live presentation.

---

### Step 6 — Write the Technical Report (4–6 Pages, Deliverable 3)
Place the final PDF + source in `report/`. Include all required sections using the verified numbers and plots from Stages 1–4:
1. **Introduction, Problem Statement & Pipeline Overview**
2. **Dataset Statistics** (Stage 1 manifests: `outputs/metrics/urdu_corpus_audit.json`, `dataset_manifest.json`, `sft_manifest.json`)
3. **Training Setup & Hyperparameters** (CPT LoRA + SFT LoRA tables from [STAGE2.md](STAGE2.md) & [STAGE3.md](STAGE3.md))
4. **Training & Validation Loss Curves** (PNGs from Stage 2 & Stage 3 `.zip` bundles)
5. **Experiment 1 (Q1 — Urdu/English Ratio Trade-off):** `100/0` vs `75/25` vs `50/50` table + `exp1_ratio_tradeoff_*.png`
6. **Experiment 2 (Q2 — `CPT → SFT` vs `Direct SFT`):** Stage 3 PPL/loss table + Stage 4 LLM-as-a-Judge scores + comparison chart
7. **Full Benchmark vs. `Qwen2.5-0.5B` & `Qwen2.5-0.5B-Instruct`** (PPL + 60-prompt LLM-as-a-Judge)
8. **Qualitative Examples & Failure-Case Analysis** (hallucinations, code-switching, forgetting, stop-token behavior)
9. **Final Submission Checklist:** GitHub repo link + Hugging Face Hub model links + 4–6 page PDF report + Working Live Demo.
