# Archived Run Outputs & Evaluation Bundles (`runned_stages_all/`)

This folder preserves executed Colab notebooks and downloaded Stage 2, Stage 3, and Stage 4 result bundles (both pre-fix and post-fix) so every metric, plot, and before-vs-after comparison in our documentation and Technical Report is 100% reproducible and auditable.

> For clean notebooks to run fresh, use the parent folder: [../02_cpt_training_colab.ipynb](../02_cpt_training_colab.ipynb), [../03_sft_training_colab.ipynb](../03_sft_training_colab.ipynb), and [../04_evaluation_colab.ipynb](../04_evaluation_colab.ipynb).

---

### 1. Stage 2 — CPT & Experiment 1 ([STAGE2.md](../../STAGE2.md))
- `02_cpt_training_colab_first_3.ipynb` — Session 1 (T4): Baseline PPL, Exp 1A (`100/0`), Exp 1B (`75/25`), and first 300 steps of Exp 1C (`50/50`).
- `02_cpt_training_colab_later_runs.ipynb` — Session 2 (L4): Resumed Exp 1C (`50/50`), Exp 1 comparison chart, Main CPT (`75/25`, 50M), qualitative check, and handoff verification.

### 2. Stage 3 — SFT & Experiment 2 ([STAGE3.md](../../STAGE3.md) & [BUG_IN_STAGE_3_AND_4.md](../../BUG_IN_STAGE_3_AND_4.md))
- `03_sft_training_colab_runned.ipynb` — **Pre-Fix v1 Run (`stage3_2026-12-25_15-24-21`):** Initial SFT run with frozen embeddings (exhibited `<|im_end|>` near-duplicate bug).
- **`03_sft_training_colab_new_.ipynb` — FINAL FIXED v2 Run (`stage3__new__2026-12-26_21-00-29`):** Retrained with `--train-chat-tokens` (`trainable_token_indices=[151644, 151645]`), dropping `<|im_end|>` near-duplicates **`2,256 → 1`** and cutting SFT Urdu val loss `0.8904 → 0.6084`.

### 3. Independent 50-Prompt Stop-Token Diagnostics (Pre-Fix vs. Post-Fix)
- `testing_20261226_145840_322133_complete_12_26_8_9_pm/` (and `.zip`) — **Pre-Fix 50-prompt audit:** `cpt_then_sft` had `34/50` stray artifacts & `17/50` cutoffs; `direct_sft` had `36/50` stray artifacts & `14/50` cutoffs.
- **`testing_20261226_170744_904771_complete_12_26_10_30_pm/`** (and `.zip`, `tetsing_new.ipynb`) — **Post-Fix 50-prompt audit:** **`0/50` stray artifacts & `0/50` cutoffs** on BOTH `cpt_then_sft` and `direct_sft`!

### 4. Stage 4 — LLM-as-a-Judge Evaluation ([STAGE4.md](../../STAGE4.md))
- `04_evaluation_colab.ipynb` — Executed 6-prompt smoke verification (`smoke_run01`, API keys scrubbed).
- `benchmark_run01-20261226T191359Z-1-001/` (and `.zip`) — **Pre-Fix 300-prompt benchmark** (old broken v1 models, `gemini-3.5-flash-lite`, `limit=256`: `Qalam-0.5B` = `2.514` vs `Instruct` = `2.723`, `170/300` truncated, `110/300` stray artifacts).
- `development_final_dev_60_20261226T185736608075Z/` (and `.zip`) — Post-fix 60-prompt pre-grading generation snapshot (`240/240` answers generated cleanly on L4).
- **`development_final_dev_60_20261226T195455824145Z_llm_judge/`** (and `.zip`) — **FINAL OFFICIAL GRADED STAGE 4 RESULTS (`240/240` Groq `openai/gpt-oss-120b` grades):** `all_prompts_and_results.csv`, `summary.csv`, `summary.md`, `by_category.csv`, `by_output_language.csv`, `per_prompt.csv`, `generation_checks.csv`, `tasks.png`, and all 4 raw `judge_*.json` files (`Qalam-0.5B` = **`3.396`** vs `Instruct` = `2.762`, **39–9 wins**, `0` stray artifacts).
