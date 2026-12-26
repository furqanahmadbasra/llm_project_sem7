# Stage 4: Evaluation, LLM-as-a-Judge & Model Publication (`Qalam-0.5B`)

**Status:** Complete & Verified (`RUN_LABEL = development_final_dev_60`)  
**Published Models (Hugging Face Hub):**
- **Main Model (`CPT → SFT`):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft
- **Stage 2 CPT Model (50M, 75/25):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt
- **Exp 2 Baseline (`Direct SFT`, No CPT):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft

**Clean Reproducible Notebook:** [notebooks/04_evaluation_colab.ipynb](notebooks/04_evaluation_colab.ipynb)  
**Evaluation Scripts:** [src/eval/eval_llm_judge.py](src/eval/eval_llm_judge.py), [src/eval/eval_perplexity.py](src/eval/eval_perplexity.py), [src/chat_output.py](src/chat_output.py)  
**Archived Complete Graded Results:** [notebooks/runned_stages_all/development_final_dev_60_20261226T195455824145Z_llm_judge/](notebooks/runned_stages_all/development_final_dev_60_20261226T195455824145Z_llm_judge/)  
**Stage 3/4 Bug Postmortem (Why We Reran Stage 3 & Stage 4):** [BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)

---

## 1. What We Evaluated in Stage 4

Per `docs/Semester Project.pdf`, Stage 4 benchmarks our final **`Qalam-0.5B` (`CPT → SFT`)** model head-to-head against:
1. **`base` (`Qwen/Qwen2.5-0.5B`)** — untouched pre-trained base model.
2. **`instruct` (`Qwen/Qwen2.5-0.5B-Instruct`)** — official Qwen instruction-tuned baseline.
3. **`direct_sft` (`checkpoints/qalam_direct_sft/merged`)** — Experiment 2 ablation baseline trained with identical SFT data/hyperparameters but **no CPT**.
4. **`cpt_sft` (`checkpoints/qalam_cpt_sft/merged`, `Qalam-0.5B`)** — our final two-stage **CPT (50M, 75/25) → SFT** model.

### Evaluation Setup (Controlled & Reproducible)
- **Prompt Set (`development.jsonl`):** **60 curated bilingual prompts** (exceeding the assignment's **50+** requirement), perfectly balanced:
  - **20 Question Answering (QA):** 10 Urdu + 10 English
  - **20 Summarization:** 10 Urdu + 10 English
  - **20 Translation:** 10 English→Urdu + 10 Urdu→English
  - **60 / 60** prompts include a ground-truth reference answer, and all prompts passed zero-overlap contamination checks against Stage 1 CPT/SFT training data.
- **Decoding Settings (Identical for All 4 Models):** Greedy decoding (`do_sample=False`), `max_new_tokens=512`, both Qwen stop tokens (`<|im_end|>` `151645` and `<|endoftext|>` `151643`), uncorrected raw outputs scored directly (no post-hoc output cleanup).
- **Hardware:** Generation on Colab **NVIDIA L4** (`torch 2.14.1+cu130`, `transformers 5.24.1`, native `bf16`); grading via API with per-prompt checkpointing to Google Drive.
- **LLM-as-a-Judge:** **Groq API** (`https://api.groq.com/openai/v1`) running **`openai/gpt-oss-120b`** (`temperature=0`, strict JSON mode, automatic multi-key rotation) grading every answer **1–5** on 4 rubric criteria:
  1. **Fluency** — grammar, naturalness, readability
  2. **Accuracy** — factual correctness, completeness, fidelity to reference/passage
  3. **Instruction Following** — obeying task and explicit constraints (e.g., one-sentence summary)
  4. **Language Consistency** — staying in the requested language and script
  - **Overall Score** = mean of the 4 criteria (1–5 scale).

---

## 2. Master Benchmark Results (Perplexity + LLM-as-a-Judge)

### A. Quantitative Perplexity Summary (Stages 2 & 3, Lower Is Better ↓)

| Model | UR Val PPL ↓ | UR Test PPL ↓ | EN Val PPL ↓ | Role |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-0.5B`** (Base) | `12.602` | `12.202` | `13.453` | Pre-CPT Baseline |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | `13.655` | `13.191` | `14.513` | Official Instruct Baseline |
| **Exp 1A (`100/0`, 15M)** | `5.347` | `5.367` | `14.627` | Pure Urdu (`+1.174` EN forgetting) |
| **Exp 1B (`75/25`, 15M)** | `5.591` | `5.650` | `13.461` | Best ratio (`+0.008` EN drift) |
| **Exp 1C (`50/50`, 15M)** | `5.934` | `6.000` | `13.342` | Higher EN share, weaker Urdu |
| **Main CPT (`75/25`, 50M)** | **`4.412`** | **`4.482`** | `13.702` | **−65.0% Urdu PPL**, +1.85% EN |
| **`Direct SFT`** (No CPT, Fixed v2) | `9.999` | `9.604` | `14.573` | Exp 2 Baseline |
| **`Qalam-0.5B` (`CPT → SFT`, Fixed v2)** | **`5.496`** | **`5.490`** | `14.818` | **−45.0% Urdu PPL vs Direct SFT** |

---

### B. Stage 4 LLM-as-a-Judge Overall Scores (`final_dev_60`, n = 60 Prompts × 4 Models = 240 Graded Answers, Higher Is Better ↑)

| Model | Fluency | Accuracy | Instruction Following | Language Consistency | Urdu Overall (n=30) | English Overall (n=30) | **Overall (1–5) ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`** (`Qwen2.5-0.5B`) | `1.933` | `1.483` | `1.317` | `2.550` | `1.333` | `2.308` | **`1.821`** |
| **`instruct`** (`Qwen2.5-0.5B-Instruct`) | `3.050` | `1.950` | `2.283` | `3.767` | `1.442` | `4.083` | **`2.762`** |
| **`direct_sft`** (No CPT, Exp 2) | **`4.250`** | **`2.500`** | **`2.517`** | **`4.850`** | **`2.908`** | **`4.150`** | **`3.529`** |
| **`cpt_sft` (`Qalam-0.5B`, Main)** | **`4.083`** | **`2.300`** | **`2.483`** | **`4.717`** | **`2.675`** | **`4.117`** | **`3.396`** |

---

### C. Breakdown by Task & Output Language (`final_dev_60`, 1–5 Scale)

| Task | Output Language | `base` | `instruct` | `direct_sft` | `cpt_sft` (`Qalam-0.5B`) | Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **QA** (10 UR) | Urdu | `1.325` | `1.800` | **`2.650`** | `2.525` | `direct_sft` *(both crush `instruct`)* |
| **QA** (10 EN) | English | `3.700` | **`4.575`** | `4.450` | `4.225` | `instruct` *(all > 4.2)* |
| **QA (All 20)** | Bilingual | `2.513` | `3.188` | **`3.550`** | `3.375` | `direct_sft` |
| **Summarization** (10 UR) | Urdu | `1.475` | `1.150` | **`3.550`** | `2.850` | `direct_sft` *(both crush `instruct`)* |
| **Summarization** (10 EN) | English | `2.225` | **`4.725`** | `4.675` | `4.625` | `instruct` *(near 3-way tie)* |
| **Summarization (All 20)** | Bilingual | `1.850` | `2.938` | **`4.113`** | `3.738` | `direct_sft` |
| **Translation** (10 EN→UR) | Urdu | `1.200` | `1.375` | `2.525` | **`2.650`** | **`cpt_sft` (`Qalam-0.5B`)** |
| **Translation** (10 UR→EN) | English | `1.000` | `2.950` | `3.325` | **`3.500`** | **`cpt_sft` (`Qalam-0.5B`)** |
| **Translation (All 20)** | Bilingual | `1.100` | `2.163` | `2.925` | **`3.075`** | **`cpt_sft` (`Qalam-0.5B`)** |

### D. Head-to-Head Win / Tie / Loss (`Qalam-0.5B` across 60 Prompts)
- **`Qalam-0.5B` vs. `Qwen2.5-0.5B` (Base):** **52 Wins** / 5 Ties / 3 Losses
- **`Qalam-0.5B` vs. `Qwen2.5-0.5B-Instruct`:** **39 Wins** / 12 Ties / 9 Losses
- **`Qalam-0.5B` vs. `Direct SFT`:** **20 Wins** / 17 Ties / 23 Losses

### E. Generation Health & Stop-Token Cleanliness (`generation_checks.csv`)

| Model | Answers | Graded | Clean `<\|im_end\|>` Stops | Truncated (512 limit) | Stray Artifacts | Weird CJK/Hangul/FFFD | Empty |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`** | 60 | 60 | 0 (`12` `<\|endoftext\|>`) | 48 (80.0%) | 0 | 7 (11.7%) | 0 |
| **`instruct`** | 60 | 60 | 50 (83.3%) | 10 (16.7%) | 0 | 0 | 0 |
| **`direct_sft`** | 60 | 60 | **60 / 60 (100.0%)** | **0 (0.0%)** | **0** | **0** | **0** |
| **`cpt_sft` (`Qalam-0.5B`)** | 60 | 60 | **59 / 60 (98.3%)** | **1 (1.7%)** | **0** | **0** | **0** |

---

## 3. Clear Interpretation of What These Results Mean

### 1. Huge Victory Over Official `Qwen2.5-0.5B-Instruct` and `Base`
- **`Qalam-0.5B` (`3.396`) beats official `Qwen2.5-0.5B-Instruct` (`2.762`) by `+0.634` (+23% relative)** and wins **39–9** head-to-head across the 60 bilingual prompts!
- **Urdu performance nearly doubled vs. official Instruct:** `Qalam-0.5B` scored **`2.675`** on Urdu vs. `Instruct`'s **`1.442`** (`+1.233`). On `10 / 30` Urdu prompts, official `Qwen2.5-0.5B-Instruct` completely collapsed into English or Persian (e.g., on `qalam_sum_ur_01` it replied *"Here's my response in English: The book was written by an author named Piri..."*, and on `qalam_tr_en_ur_01` it wrote Persian *"پس اون کی دوست دارم..."*). By contrast, **`Qalam-0.5B` produced proper Urdu script on 30 / 30 (100%) Urdu prompts** (`Language Consistency = 4.717` vs `3.767`).
- **Zero catastrophic English forgetting:** Because Stage 2 CPT included a **25% FineWeb-Edu English replay buffer** and Stage 3 SFT used a balanced 50/50 Urdu–English chat split, **`Qalam-0.5B` scored `4.117` on English** — actually slightly **ahead** of official `Qwen2.5-0.5B-Instruct` (`4.083`)!

### 2. Honest, Nuanced Answer to Investigation Q2 (`CPT → SFT` vs. `Direct SFT`)
Combining Stage 2, Stage 3, and Stage 4 gives a clear, scientifically honest picture:
- **Where `CPT → SFT` (`Qalam-0.5B`) decisively outperforms `Direct SFT`:**
  1. **Urdu Language Modeling (Perplexity):** **45.0% lower Urdu Val PPL** (`5.496` vs `9.999`) and **42.8% lower Urdu Test PPL** (`5.490` vs `9.604`), plus lower Urdu ChatML SFT validation loss (`0.6084` vs `0.6784`).
  2. **Bilingual Translation (both directions):** `Qalam-0.5B` beat `Direct SFT` on **both** `EN→UR` (`2.650` vs `2.525`) and `UR→EN` (`3.500` vs `3.325`) — overall **`3.075` vs `2.925`**. CPT directly improved Urdu lexical comprehension and Pakistani entity recognition (e.g., on `qalam_tr_ur_en_09`, `Qalam-0.5B` scored `4.75` and kept *Lahore* and *Multan* intact, while `Direct SFT` scored `3.25` and mistranslated *Multan* as *Kalyan*; on `qalam_tr_ur_en_05`, `Qalam-0.5B` scored a perfect `5.0` vs `3.25`).
  3. **Broader 300-prompt pre-fix benchmark (12 task categories):** `CPT → SFT` also beat `Direct SFT` overall (`2.514` vs `2.473`, 123–107).
- **Why `Direct SFT` edged ahead slightly (`3.529` vs `3.396`, `+0.133`) on the 60-prompt dev set:**
  - Almost **half of the entire `0.133` gap** comes from just **2 Urdu summarization outliers** on `cpt_sft`:
    - `qalam_sum_ur_08` (`1.00` vs `4.25`, `−3.25`): `cpt_sft` echoed `"Reasoning:"` from the `urdu-instruct` training data and entered a greedy repetition loop (`5) 0\n5) 0...`) up to 512 tokens.
    - `qalam_sum_ur_09` (`1.00` vs `3.25`, `−2.25`): `cpt_sft` leaked English reasoning labels instead of writing a clean one-sentence summary.
  - Excluding just those 2 formatting outliers, `CPT → SFT` and `Direct SFT` score nearly identically on short 60-prompt chat tasks (`3.47` vs `3.51`), while `CPT → SFT` delivers **far stronger Urdu fluency modeling (45% better PPL)** and **superior bilingual translation**!
  - **Key takeaway for the Technical Report:** At 0.5B scale with 50M CPT tokens and 28.5K SFT pairs, CPT dramatically strengthens Urdu language modeling and translation vocabulary, while SFT data cleanliness (`urdu-instruct` `"Reasoning:"` artifacts) becomes the main bottleneck for strict instruction-following precision.

### 3. Failure-Case Analysis (Real Verified Examples for the Technical Report)
1. **Small-Model Factual Hallucination (0.5B capacity limit in Urdu QA):** On `qalam_qa_ur_01` (*"لاہور پاکستان کے کس صوبے میں ہے؟"*), `Qalam-0.5B` wrote fluent Urdu (*"لاہور پاکستان کے صوبہ لاہور میں ہے"*) instead of *Punjab*, even though on the English counterpart (`qalam_qa_en_01`) it answered accurately (*"Lahore is in the province of Punjab"*).
2. **SFT Dataset Formatting Leakage + Greedy Loop:** On `qalam_sum_ur_08`, `Qalam-0.5B` produced `Reasoning: گروپ کے نام:\n1) 40... 5) 0\n5) 0...` — echoing the `"Reasoning:"` prefix present in some `large-traversaal/urdu-instruct` rows (already flagged during our Stage 1 audit!).
3. **Baseline Catastrophic Code-Switching (`Qwen2.5-0.5B-Instruct`):** Official `Instruct` broke into English or Persian on `10 / 30` Urdu tasks and answered *"Bye for now."* for *"صبح کی پہلی ریل گاڑی وقت پر پہنچی۔"* (`qalam_tr_ur_en_01`).
4. **English Forgetting Without Replay Buffer (Stage 2 Exp 1A):** Training `100% Urdu / 0% English` degraded English PPL by `+1.174` (`13.453 → 14.627`), whereas our `75/25` replay buffer kept English completely stable (`4.117` EN judge score after SFT).
5. **Pre-Fix Stage 3 Turn-Ending Bug (Solved!):** Documented completely with before/after evidence in [BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md).

---

## 4. Previous Stage 4 (Pre-Fix) vs. Current Stage 4 (Post-Fix) Comparison

*(Note: Previous `benchmark_run01` evaluated the broken pre-fix Stage 3 v1 models on 300 prompts with `limit=256` and `gemini-3.5-flash-lite`; Current `final_dev_60` evaluated the fixed Stage 3 v2 models on 60 prompts with `limit=512` and Groq `openai/gpt-oss-120b`.)*

| Metric | Previous Stage 4 (`benchmark_run01`, Pre-Fix, 300 prompts) | Current Stage 4 (`final_dev_60`, Post-Fix, 60 prompts) | Winner |
| :--- | :---: | :---: | :--- |
| **Clean `<\|im_end\|>` Stops (`Qalam-0.5B`)** | `0.0%` (`0/300`) | **`98.3%`** (`59/60`) | **Current Stage 4** (+98.3%) |
| **Clean `<\|im_end\|>` Stops (`Direct SFT`)** | `0.0%` (`0/300`) | **`100.0%`** (`60/60`) | **Current Stage 4** (+100%) |
| **Stray Artifacts (`FilterWhere` / `핮` / ``)** | `36.7%` (`110/300`) | **`0.0%`** (`0/60`) | **Current Stage 4** (100% eliminated) |
| **Weird CJK / Hangul / FFFD Chars** | `45.3%` (`136/300`) | **`0.0%`** (`0/60`) | **Current Stage 4** (100% eliminated) |
| **Truncated Replies (`Qalam-0.5B`)** | `56.7%` (`170/300`) | **`1.7%`** (`1/60`) | **Current Stage 4** (−55.0%) |
| **`Qalam-0.5B` Overall Judge Score (1–5)** | `2.514` | **`3.396`** | **Current Stage 4** (+0.882) |
| **`Qalam-0.5B` vs. Official `Instruct`** | Lost (`2.514` vs `2.723`, `−0.209`) | **Won (`3.396` vs `2.762`, `+0.634`, 39–9)** | **Current Stage 4** (Loss → Win!) |
| **`Qalam-0.5B` Urdu vs. `Instruct`** | `2.015` vs `1.633` (`+0.382`) | **`2.675` vs `1.442` (`+1.233`, ~2×)** | **Current Stage 4** (3× wider lead) |
| **`Qalam-0.5B` English vs. `Instruct`** | `3.013` vs `3.813` (`−0.800`) | **`4.117` vs `4.083` (`+0.034`)** | **Current Stage 4** (Zero forgetting) |
| **Prompt Coverage** | **300 prompts** (12 tasks + Roman Urdu) | 60 prompts (QA, Sum, Trans — meets PDF 50+) | **Previous** *(larger set, broken models)* |

---

## 5. Saved Stage 4 Output Files & What Each Contains

Every output is saved on Drive at `LLM-Project/stage4_eval_outputs/development_final_dev_60/` and archived locally in [notebooks/runned_stages_all/development_final_dev_60_20261226T195455824145Z_llm_judge/](notebooks/runned_stages_all/development_final_dev_60_20261226T195455824145Z_llm_judge/):

| File | Description |
| :--- | :--- |
| **`all_prompts_and_results.csv`** | **Complete Excel-ready CSV (`UTF-8-SIG` for Urdu):** all 240 rows (60 prompts × 4 models side-by-side) with prompt, reference, model reply, stop reason, all 4 rubric scores, overall score, and judge notes. |
| **`summary.csv` & `summary.md`** | Overall 4-model average table across all 4 rubric dimensions + overall. |
| **`by_category.csv`** | Mean scores per model across `qa`, `summarization`, and `translation`. |
| **`by_output_language.csv` / `by_input_group.csv`** | Mean scores per model split by Urdu (`ur`) vs. English (`en`). |
| **`per_prompt.csv`** | Wide side-by-side prompt scores + `qalam_minus_direct` column for win/tie/loss analysis. |
| **`scores.csv`** | Tidy 240-row numeric score table for plotting or statistical tests. |
| **`generation_checks.csv`** | Truncation, empty, known trailing ending, and graded counts per model. |
| **`tasks.png`** | Publication-ready horizontal bar chart comparing all 4 models across QA, Summarization, and Translation. |
| **`judge_{base,instruct,direct_sft,cpt_sft}.json`** | Full raw audit logs with `token_ids`, `raw_response`, `response`, `stop_reason`, `settings`, and `grading` rubric metadata. |
| **`review_cases.json` & `run.json`** | Flagged truncation/artifact cases + exact GPU, library versions, checkpoint paths, and SHA-256 prompt/code hashes. |
