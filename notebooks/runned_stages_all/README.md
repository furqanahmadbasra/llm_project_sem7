# Archived Run Outputs (`runned_stages_all/`)

**No need to focus on this folder.**

These notebooks are executed copies of our Colab training notebooks saved strictly to preserve the Colab output logs, metrics tables, and rendered loss curves:

- **Stage 2 (CPT & Experiment 1)** — executed copies of [../02_cpt_training_colab.ipynb](../02_cpt_training_colab.ipynb) (run across two Colab sessions):
  - `02_cpt_training_colab_first_3.ipynb` — Session 1 (T4): Baseline, Exp 1A (`100/0`), Exp 1B (`75/25`), and first 300 steps of Exp 1C (`50/50`).
  - `02_cpt_training_colab_later_runs.ipynb` — Session 2 (L4): Resumed Exp 1C (`50/50`), Experiment 1 comparison & plot, Main CPT (`75/25`, 50M), qualitative check, and final verification.
- **Stage 3 (SFT & Experiment 2)** — executed copy of [../03_sft_training_colab.ipynb](../03_sft_training_colab.ipynb) (run in one A100 session):
  - `03_sft_training_colab_runned.ipynb` — Full Stage 3 run (`stage3_2026-12-25_15-24-21`): 5-step smoke test, Run 1 (`CPT -> SFT`), Run 2 (`Direct SFT`), 6-prompt bilingual chat comparison, live finite-logits verification, Stage 4 handoff, and complete `.zip` bundle.

For clean notebooks to run fresh, use [../02_cpt_training_colab.ipynb](../02_cpt_training_colab.ipynb) and [../03_sft_training_colab.ipynb](../03_sft_training_colab.ipynb).
