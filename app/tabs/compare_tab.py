"""Tab 2: Live side-by-side comparison across Qalam-0.5B and baselines."""

from __future__ import annotations

import gradio as gr

from app.config import COMPARE_PRESETS, DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY
from app.inference import ModelManager, stream_reply


def build_compare_tab(manager: ModelManager) -> None:
    model_labels = [spec.label for spec in MODEL_REGISTRY.values()]
    left_default = MODEL_REGISTRY["qalam_sft"].label
    right_default = MODEL_REGISTRY["instruct"].label

    gr.Markdown(
        "## Compare models\nRun the same Urdu or English prompt through two models.",
        elem_classes=["qalam-heading"],
    )

    with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-compare-form"]):
        with gr.Row(elem_classes=["qalam-compare-controls"]):
            left_model = gr.Dropdown(choices=model_labels, value=left_default, label="Model A", min_width=0)
            right_model = gr.Dropdown(choices=model_labels, value=right_default, label="Model B", min_width=0)
            max_tokens = gr.Slider(minimum=32, maximum=512, value=256, step=32, label="Max output tokens", min_width=0)

        prompt_input = gr.Textbox(
            label="Shared prompt",
            placeholder="Write a prompt in Urdu or English",
            lines=3,
            elem_classes=["qalam-input"],
        )
        with gr.Row(elem_classes=["qalam-actions"]):
            compare_btn = gr.Button("Compare", variant="primary", min_width=0)
            clear_btn = gr.Button("Clear", variant="secondary", min_width=0)
            with gr.Row(elem_classes=["qalam-starters"]):
                preset_buttons = [
                    (gr.Button(title, size="sm", min_width=0, elem_classes=["qalam-starter-btn"]), text)
                    for title, text in COMPARE_PRESETS
                ]

    with gr.Row(equal_height=True, elem_classes=["qalam-compare-results"]):
        with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-result"]):
            gr.Markdown("### Model A response", elem_classes=["qalam-panel-title"])
            left_out = gr.Textbox(
                label="Model A response", show_label=False, container=False, lines=8, max_lines=8,
                interactive=False, placeholder="Model A’s reply will appear here.",
                elem_classes=["qalam-compare-out"],
            )
            left_status = gr.Markdown("Waiting for prompt.", elem_classes=["qalam-telemetry"])

        with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-result"]):
            gr.Markdown("### Model B response", elem_classes=["qalam-panel-title"])
            right_out = gr.Textbox(
                label="Model B response", show_label=False, container=False, lines=8, max_lines=8,
                interactive=False, placeholder="Model B’s reply will appear here.",
                elem_classes=["qalam-compare-out"],
            )
            right_status = gr.Markdown("Waiting for prompt.", elem_classes=["qalam-telemetry"])

    def run_comparison(prompt_text: str, m_left: str, m_right: str, max_tok: int):
        clean = (prompt_text or "").strip()
        if not clean:
            yield "", "Enter a prompt first.", "", "Enter a prompt first."
            return

        left_text, left_stat = "", f"Loading {m_left}..."
        right_text, right_stat = "", "Queued after Model A..."
        yield left_text, left_stat, right_text, right_stat

        try:
            for partial, status in stream_reply(
                manager=manager,
                model_choice=m_left,
                prompt=clean,
                history=[],
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                max_new_tokens=max_tok,
                temperature=0.0,
            ):
                left_text, left_stat = partial, status
                yield left_text, left_stat, right_text, right_stat
        except Exception as exc:
            left_text, left_stat = f"Failed: {exc}", f"Error: {exc}"
            yield left_text, left_stat, right_text, right_stat

        try:
            for partial, status in stream_reply(
                manager=manager,
                model_choice=m_right,
                prompt=clean,
                history=[],
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                max_new_tokens=max_tok,
                temperature=0.0,
            ):
                right_text, right_stat = partial, status
                yield left_text, left_stat, right_text, right_stat
        except Exception as exc:
            right_text, right_stat = f"Failed: {exc}", f"Error: {exc}"
            yield left_text, left_stat, right_text, right_stat

    compare_btn.click(
        fn=run_comparison,
        inputs=[prompt_input, left_model, right_model, max_tokens],
        outputs=[left_out, left_status, right_out, right_status],
    )
    clear_btn.click(
        fn=lambda: ("", "", "Waiting for prompt.", "", "Waiting for prompt."),
        inputs=None,
        outputs=[prompt_input, left_out, left_status, right_out, right_status],
    )

    for btn, text in preset_buttons:
        btn.click(fn=lambda t=text: t, inputs=None, outputs=prompt_input)
