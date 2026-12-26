"""
Qalam-0.5B Bilingual (Urdu–English) Interactive Demo (Deliverable 4).

Usage:
    python -m app.demo
    python -m app.demo --model-path furqanahmadbasra/qalam-0.5b-sft --port 7860
    python -m app.demo --share
"""

from __future__ import annotations

import argparse
import os

import gradio as gr

from app.config import CPT_MODEL_URL, MODEL_REGISTRY
from app.inference import ModelManager
from app.tabs.benchmark_tab import build_benchmark_tab
from app.tabs.chat_tab import build_chat_tab
from app.tabs.compare_tab import build_compare_tab
from app.theme import build_theme, load_css


def _header_html() -> str:
    sft_url = MODEL_REGISTRY["qalam_sft"].hf_url
    direct_url = MODEL_REGISTRY["direct_sft"].hf_url
    return f"""
    <header class="qalam-header">
      <div class="qalam-brand">
        <div class="qalam-mark" lang="ur" dir="rtl" aria-label="Qalam calligraphy mark">قلم</div>
        <div class="qalam-title-group">
          <h1>Qalam-0.5B</h1>
          <p>Bilingual Urdu–English assistant adapted from Qwen2.5-0.5B via CPT and SFT</p>
        </div>
      </div>
      <nav class="qalam-links" aria-label="Published models">
        <a class="qalam-link qalam-link-primary" href="{sft_url}" target="_blank" rel="noopener">Qalam SFT (HF)</a>
        <a class="qalam-link" href="{CPT_MODEL_URL}" target="_blank" rel="noopener">Qalam CPT</a>
        <a class="qalam-link" href="{direct_url}" target="_blank" rel="noopener">Direct SFT</a>
      </nav>
    </header>
    """


def build_app(
    model_path: str | None = None,
    raw_endings: bool = False,
    preload: bool = False,
) -> gr.Blocks:
    manager = ModelManager(
        max_cached=2,
        custom_default_path=model_path,
        raw_endings=raw_endings,
    )
    if preload:
        manager.get(MODEL_REGISTRY["qalam_sft"].label)

    with gr.Blocks(
        title="Qalam-0.5B — Bilingual Urdu–English Assistant",
        theme=build_theme(),
        css=load_css(),
        js="() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }",
    ) as demo:
        gr.HTML(_header_html())

        with gr.Tabs():
            with gr.Tab("Chat"):
                build_chat_tab(manager)
            with gr.Tab("Compare models"):
                build_compare_tab(manager)
            with gr.Tab("Evaluation"):
                build_benchmark_tab()

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Qalam-0.5B bilingual Gradio demo.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv("QALAM_MODEL_PATH") or None,
        help="Optional local path or HF repo override for Qalam-0.5B.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--preload", action="store_true", help="Load Qalam-0.5B before opening the UI.")
    parser.add_argument(
        "--raw-endings",
        action="store_true",
        help="Disable legacy turn-ending fallback processor.",
    )
    args = parser.parse_args()

    demo = build_app(
        model_path=args.model_path,
        raw_endings=args.raw_endings,
        preload=args.preload,
    )
    demo.queue(default_concurrency_limit=2).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_api=False,
    )


if __name__ == "__main__":
    main()
