# Engineering Postmortem: The Stage 3 & Stage 4 Turn-Ending Bug (`FilterWhere`, `핮`, ``) & How We Fixed It

This document records a major real-world LLM fine-tuning bug we uncovered during Stage 3 & Stage 4 evaluation, the exact mathematical root cause, the minimal surgical fix we implemented, and full before-vs-after verification across independent 50-prompt diagnostics and Stage 4 evaluation.

---

## 1. What the Bug Looked Like (Symptoms)

After our **first Stage 3 SFT run (`stage3_2026-12-25_15-24-21`)**, both fine-tuned models (`CPT → SFT` and `Direct SFT`) loaded cleanly and produced coherent Urdu/English answers, **but failed to stop cleanly on `<|im_end|>` (`151645`)**:

1. **Stray garbage token appended before stopping:** Nearly every reply that stopped before the token limit ended with sentence punctuation, **one random garbage token** (`FilterWhere`, Korean Hangul `핮`, invalid UTF-8 byte ``, or ` norge`), a newline (`\n`, token `198`), and `<|endoftext|>` (`151643`) — **never** `<|im_end|>` (`151645`)!
2. **Massive truncation / looping:** Because the model could not reliably emit `<|im_end|>`, **over half of replies in the pre-fix Stage 4 benchmark ran straight into the 256-token ceiling** (`170/300 = 56.7%` for `cpt_sft`, `154/300 = 51.3%` for `direct_sft`).

### Real Verbatim Examples (Pre-Fix Stage 3 v1)
- **Urdu → English Translation (`tr_ur_en_01` — *"محنت کامیابی کی کنجی ہے۔"*):**
  - `CPT → SFT` (Pre-Fix): `Hard work is the key to success.FilterWhere\n<|endoftext|>`
  - `Direct SFT` (Pre-Fix): `Hard work is the key to success.핮\n<|endoftext|>`
- **English Summarization (`sum_en_01`):**
  - `CPT → SFT` (Pre-Fix): `...suitable for local and edge deployment through tailored adaptation.\n<|endoftext|>`
  - `Direct SFT` (Pre-Fix): `...suitable for local and edge deployment.\n<|endoftext|>`
- **Urdu QA (`qa_ur_01`):**
  - `CPT → SFT` (Pre-Fix): `...ہمارے لئے مشعل راہ ہیں۔핮\n<|endoftext|>`

---

## 2. Which Stage Was Faulty? (Ruling Out Stages 1 & 2)

We isolated the cause systematically across all 4 checkpoints (`base`, `cpt_only`, `direct_sft`, `cpt_then_sft`):
- **Stage 1 (Datasets) was 100% clean:** Scanning all `28,500` SFT assistant answers confirmed **zero** occurrences of `FilterWhere`, `핮`, ` norge`, or `` in the training data.
- **Stage 2 (CPT) was 100% clean:** `Direct SFT` — which **skipped CPT completely** and started directly from Hugging Face `Qwen/Qwen2.5-0.5B` — suffered the **exact same bug** (`36/50` artifacts vs `34/50` on `CPT → SFT`).
- **Stage 3 (LoRA SFT configuration on a base model) was the exact root cause.**

---

## 3. Exact Mathematical Root Cause (Why This Happens on `Qwen2.5-0.5B`)

Inspecting the output projection matrix (`lm_head.weight`, tied to `embed_tokens.weight`, shape `[151936, 896]`) revealed the exact cause:

1. **`Qwen/Qwen2.5-0.5B` is a raw pre-trained base model (`tie_word_embeddings=True`).** During Alibaba's original pre-training, the ChatML special tokens `<|im_start|>` (`151644`) and `<|im_end|>` (`151645`) were **never trained** — they stayed at their random/shared initialization vector alongside **2,255 other unused vocabulary tokens** (including `FilterWhere` = `83699`, `핮` = `151450`, ` norge` = `65922`, and raw byte `128` = ``).
2. **Cosine-similarity proof:** Measuring `cosine_similarity(lm_head[151645], lm_head[i]) > 0.9999` showed:
   - **`Qwen/Qwen2.5-0.5B` (Base):** **`2,256` near-duplicate rows** virtually identical to `<|im_end|>`!
   - **`Qwen/Qwen2.5-0.5B-Instruct` (Official):** **`1` row** (only `<|im_end|>` itself — because Alibaba trained the embeddings during full-parameter post-training!).
   - **Pre-Fix `CPT → SFT` & `Direct SFT`:** **`2,256` near-duplicate rows** — **identical to Base!**
3. **Why standard LoRA couldn't fix it:**
   - Standard LoRA only trains attention & MLP projection matrices (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) and **freezes `embed_tokens` / `lm_head`**.
   - Even when the transformer's final hidden state pointed **directly** in the direction of `<|im_end|>` at the end of an answer, the dot product `h · W_vocab` gave **all 2,256 near-identical rows almost the exact same logit**!
   - Under softmax, probability mass split evenly across ~2,256 twin tokens (`p < 0.001` each). Floating-point tie-breaking caused an arbitrary twin (`FilterWhere`, `핮`, ``, ` norge`) to rank #1 while `<|im_end|>` ranked #229–#443!

---

## 4. The Surgical Fix (Only 1,792 Extra Parameters = 0.00035% of Model!)

Instead of unfreezing the entire `151,936 × 896` embedding table (136M parameters, which risks overfitting and VRAM bloat), we added `--train-chat-tokens` to [src/train/train_sft.py](src/train/train_sft.py):

1. **Train ONLY the 2 ChatML boundary rows (`trainable_token_indices`):**
   - Configured PEFT `LoraConfig(trainable_token_indices=[151644, 151645])` so **only** the embedding rows for `<|im_start|>` (`151644`) and `<|im_end|>` (`151645`) receive gradients (`2 × 896 = 1,792` extra parameters — `17,598,208` trainable params vs `17,596,416` before, keeping total trainable share at `3.44%`).
   - Because `Qwen2.5-0.5B` ties `embed_tokens` and `lm_head`, updating those 2 rows cleanly separates `<|im_start|>` and `<|im_end|>` from all 2,255 unused twin tokens in both input embeddings and the output `lm_head`.
2. **TRL `fused_lm_head` Compatibility Fix (`SafeSFTTrainer`):**
   - On Colab's `trl` + `peft`, `SFTTrainer.compute_loss` passed `fused_lm_head=True` to PEFT's `TrainableTokensWrapper`, raising `AttributeError: 'TrainableTokensWrapper' object has no attribute 'bias'`.
   - Subclassing `SafeSFTTrainer(SFTTrainer)` to delegate `compute_loss` to `transformers.Trainer.compute_loss` (disabling `fused_lm_head`) resolved this cleanly with zero slowdown.
3. **Automatic Post-Merge Disk Verification:**
   - After `merge_and_unload()`, `train_sft.py` and the 5-step smoke test in [notebooks/03_sft_training_colab.ipynb](notebooks/03_sft_training_colab.ipynb) automatically reload the saved `merged/` weights from disk and assert that near-duplicate rows (`cos > 0.9999`) for `<|im_start|>` and `<|im_end|>` dropped from **`2,256 → 1`**.

---

## 5. Complete Before vs. After Proof

### A. Embedding Geometry & Stage 3 Training Metrics (`stage3__new__2026-12-26_21-00-29`)

| Metric | Pre-Fix Stage 3 v1 (`stage3_2026-12-25`) | Post-Fix Stage 3 v2 (`stage3__new__2026-12-26`) | Improvement |
| :--- | :---: | :---: | :--- |
| **`<\|im_end\|>` Near-Duplicate Rows (`cos > 0.9999`)** | `2,256` | **`1`** *(verified on disk after merge)* | **100% separated!** |
| **`<\|im_start\|>` Near-Duplicate Rows (`cos > 0.9999`)** | `2,256` | **`1`** *(verified on disk after merge)* | **100% separated!** |
| **`CPT → SFT` SFT Val UR Loss (ChatML)** | `0.8904` (PPL `2.44`) | **`0.6084`** (PPL **`1.84`**) | **−0.2820 better!** |
| **`CPT → SFT` SFT Val EN Loss (ChatML)** | `1.3414` (PPL `3.82`) | **`1.1233`** (PPL **`3.07`**) | **−0.2181 better!** |
| **`Direct SFT` SFT Val UR Loss (ChatML)** | `0.9618` (PPL `2.62`) | **`0.6784`** (PPL **`1.97`**) | **−0.2834 better!** |
| **`Direct SFT` SFT Val EN Loss (ChatML)** | `1.3293` (PPL `3.78`) | **`1.1121`** (PPL **`3.04`**) | **−0.2172 better!** |

*(Why did SFT validation loss drop by ~0.28 just from 1,792 parameters? Because previously, every single `<|im_end|>` token at the end of every validation reply suffered massive cross-entropy penalty `−log(1/2256) ≈ 7.72` nats!)*

---

### B. Independent 50-Prompt Diagnostic Stress Test (`testing_20261226_145840` vs. `testing_20261226_170744`)

| Model | Metric | Pre-Fix (50 prompts) | Post-Fix (50 prompts) | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **`cpt_then_sft` (`Qalam-0.5B`)** | Replies with stray artifacts | `34 / 50` (68%) | **`0 / 50` (0%)** | **100% fixed** |
| **`cpt_then_sft` (`Qalam-0.5B`)** | Replies hitting token limit | `17 / 50` (34%) | **`0 / 50` (0%)** | **100% fixed** |
| **`direct_sft` (No CPT)** | Replies with stray artifacts | `36 / 50` (72%) | **`0 / 50` (0%)** | **100% fixed** |
| **`direct_sft` (No CPT)** | Replies hitting token limit | `14 / 50` (28%) | **`0 / 50` (0%)** | **100% fixed** |

---

### C. Verbatim Side-by-Side Outputs (Exact Same Prompts — Before vs. After)

| Prompt | Model | BEFORE Fix (Stage 3 v1) | AFTER Fix (Stage 3 v2) |
| :--- | :--- | :--- | :--- |
| **`tr_ur_en_01`** (*"محنت کامیابی کی کنجی ہے۔"*) | `CPT → SFT` | `Hard work is the key to success.FilterWhere\n<\|endoftext\|>` | **`Hard work is the key to success.<\|im_end\|>`** |
| **`tr_ur_en_01`** (*"محنت کامیابی کی کنجی ہے۔"*) | `Direct SFT` | `Hard work is the key to success.핮\n<\|endoftext\|>` | **`Hard work is the key to success.<\|im_end\|>`** |
| **`sum_en_01`** (1-sentence EN summary) | `CPT → SFT` | `...local and edge deployment through tailored adaptation.\n<\|endoftext\|>` | **`...local and edge deployment through tailored adaptation.<\|im_end\|>`** |
| **`sum_en_01`** (1-sentence EN summary) | `Direct SFT` | `...suitable for local and edge deployment.\n<\|endoftext\|>` | **`...local and edge deployment through targeted adaptation.<\|im_end\|>`** |
| **`qa_ur_01`** (Urdu QA) | `CPT → SFT` | `...ہمارے لئے مشعل راہ ہیں۔핮\n<\|endoftext\|>` | **`پاکستان کا دارالحکومت بلوچستان ہے۔<\|im_end\|>`** |

---

### D. Stage 4 Evaluation Impact (`benchmark_run01` Pre-Fix vs. `final_dev_60` Post-Fix)

| Metric (`Qalam-0.5B` `CPT → SFT`) | Pre-Fix Stage 4 (`benchmark_run01`) | Post-Fix Stage 4 (`final_dev_60`) |
| :--- | :---: | :---: |
| **Clean `<\|im_end\|>` Stops** | `0 / 300` (`0.0%`) | **`59 / 60` (`98.3%`)** |
| **Stray Artifacts / Weird Chars** | `110` artifacts / `136` weird chars | **`0` artifacts / `0` weird chars** |
| **Truncated Replies** | `170 / 300` (`56.7%`) | **`1 / 60` (`1.7%`)** |
| **Overall LLM-as-a-Judge Score (1–5)** | `2.514` *(lost to Instruct `2.723`)* | **`3.396`** *(beats Instruct `2.762` by `+0.634`, **39–9**!)* |

**Takeaway:** Whenever you apply LoRA SFT with ChatML to a **raw base model** (`Qwen/Qwen2.5-0.5B`) whose `<|im_start|>`/`<|im_end|>` embeddings were never trained, **always make those 2 chat boundary token rows trainable (`trainable_token_indices=[151644, 151645]`)** — otherwise tied frozen embeddings guarantee broken turn-ending behavior.
