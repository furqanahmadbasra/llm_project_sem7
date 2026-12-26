"""Tab 3: Verified Perplexity, Stage 4 LLM-as-a-Judge, and Engineering Findings."""

from __future__ import annotations

import gradio as gr

from app.config import CPT_MODEL_URL, MODEL_REGISTRY, find_tasks_chart


def build_benchmark_tab() -> None:
    sft_url = MODEL_REGISTRY["qalam_sft"].hf_url
    direct_url = MODEL_REGISTRY["direct_sft"].hf_url

    with gr.Column(elem_classes=["qalam-bench-panel"]):
        gr.Markdown(
            f"""
## Verified Evaluation Summary

All results below are measured directly on the final published checkpoints hosted on Hugging Face:
[`qalam-0.5b-sft`]({sft_url}), [`qalam-0.5b-cpt`]({CPT_MODEL_URL}), and [`qalam-0.5b-direct-sft`]({direct_url}).

### 1. Held-out Perplexity (Stages 2 & 3, lower is better)

| Model | Urdu Val PPL | Urdu Test PPL | English Val PPL | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| `Qwen/Qwen2.5-0.5B` (Base) | `12.602` | `12.202` | `13.453` | Untouched baseline |
| `Qwen/Qwen2.5-0.5B-Instruct` | `13.655` | `13.191` | `14.513` | Official baseline |
| Exp 1A: `100% UR / 0% EN` (15M) | `5.347` | `5.367` | `14.627` | +1.174 English forgetting |
| Exp 1B: `75% UR / 25% EN` (15M) | `5.591` | `5.650` | `13.461` | Best ratio (+0.008 EN drift) |
| Exp 1C: `50% UR / 50% EN` (15M) | `5.934` | `6.000` | `13.342` | Weaker Urdu gain |
| Main CPT: `75/25` (50M) | **`4.412`** | **`4.482`** | `13.702` | **-65.0% Urdu PPL**, +1.85% EN |
| `Direct SFT` (No CPT, fixed v2) | `9.999` | `9.604` | `14.573` | Experiment 2 baseline |
| **`Qalam-0.5B` (`CPT + SFT`, fixed v2)** | **`5.496`** | **`5.490`** | `14.818` | **-45.0% Urdu PPL vs Direct SFT** |

### 2. Stage 4 LLM-as-a-Judge (60 balanced prompts, 1–5 scale, `openai/gpt-oss-120b`)

| Model | Fluency | Accuracy | Instruction | Lang. | Urdu (n=30) | English (n=30) | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` (Base) | `1.933` | `1.483` | `1.317` | `2.550` | `1.333` | `2.308` | **`1.821`** |
| `Qwen2.5-0.5B-Instruct` | `3.050` | `1.950` | `2.283` | `3.767` | `1.442` | `4.083` | **`2.762`** |
| `Direct SFT` (No CPT) | `4.250` | `2.500` | `2.517` | `4.850` | `2.908` | `4.150` | **`3.529`** |
| **`Qalam-0.5B` (`CPT + SFT`)** | **`4.083`** | **`2.300`** | **`2.483`** | **`4.717`** | **`2.675`** | **`4.117`** | **`3.396`** |

- **`Qalam-0.5B` vs. `Qwen2.5-0.5B-Instruct`:** **39 wins**, 12 ties, 9 losses (+0.634 overall; nearly 2x higher on Urdu while edging ahead on English `4.117` vs `4.083`).
- **`Qalam-0.5B` leads all four models on Translation** (`3.075` overall: `2.650` EN-to-UR and `3.500` UR-to-EN).
- **Turn-ending fix (`--train-chat-tokens`):** Making only the 2 ChatML boundary rows (`<|im_start|>`, `<|im_end|>`) trainable separated `2,256` near-duplicate base embeddings down to `1`, cutting stray turn-ending artifacts from **36.7% to 0.0%** and truncations from **56.7% to 1.7%**.
            """
        )

        chart_path = find_tasks_chart()
        if chart_path:
            gr.Image(
                value=chart_path,
                label="Stage 4 mean judge score by task (QA, Summarization, Translation)",
                interactive=False,
                show_download_button=True,
                height=340,
            )
