# Qalam-0.5B Interactive Bilingual Demo (`app/`)

Modular Gradio web application for **Qalam-0.5B** (`furqanahmadbasra/qalam-0.5b-sft`), supporting real-time streaming Urdu–English chat, live side-by-side model comparison (`Qalam-0.5B` vs. `Qwen2.5-0.5B-Instruct` / `Direct SFT` / `Base`), and verified Stage 2–4 evaluation tables.

## Folder Structure

```text
app/
├── demo.py                  # Main entrypoint (python -m app.demo)
├── config.py                # Model registry, curated bilingual prompts & chart path
├── inference.py             # Lazy-cached ModelManager + TextIteratorStreamer generator
├── theme.py                 # Restrained mineral-paper & emerald-ink Gradio theme
├── styles.css               # Design tokens, RTL Urdu typography (Noto Nastaliq + Naskh), responsive rules
└── tabs/
    ├── chat_tab.py          # Tab 1: Streaming Urdu/English chat + controls + live telemetry
    ├── compare_tab.py       # Tab 2: Live side-by-side comparison on identical prompts
    └── benchmark_tab.py     # Tab 3: Verified Perplexity, Stage 4 LLM-as-a-Judge & tasks.png
```

## Run Locally

```bash
python -m app.demo
```

Optional flags:
- `--port 7860` — custom port
- `--share` — create a public Gradio share link
- `--preload` — pre-load `furqanahmadbasra/qalam-0.5b-sft` before opening the UI
- `--model-path <local_or_hf_path>` — override the default `Qalam-0.5B` checkpoint
