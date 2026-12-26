"""Tab 1: Streaming bilingual (Urdu–English) chat workspace."""

from __future__ import annotations

import gradio as gr

from app.config import DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY, STARTER_PROMPTS
from app.inference import ModelManager, stream_reply


def build_chat_tab(manager: ModelManager) -> None:
    model_labels = [spec.label for spec in MODEL_REGISTRY.values()]
    default_label = MODEL_REGISTRY["qalam_sft"].label

    with gr.Row(equal_height=False):
        # Main conversation column
        with gr.Column(scale=7):
            chatbot = gr.Chatbot(
                label="Conversation",
                type="messages",
                height=470,
                elem_classes=["qalam-chat-box"],
                placeholder=(
                    "Ask a question, paste an Urdu or English paragraph to summarize, "
                    "or request a translation. Pick any starter prompt below to try it immediately."
                ),
                show_copy_button=True,
            )

            with gr.Row():
                prompt_box = gr.Textbox(
                    placeholder="Write in Urdu or English... (Press Enter to send)",
                    show_label=False,
                    lines=2,
                    max_lines=6,
                    scale=6,
                    elem_classes=["qalam-input"],
                    autofocus=True,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1, min_width=96)

            with gr.Row():
                gr.Markdown("**Try a prompt:**", elem_classes=["qalam-section-title"])
            with gr.Row(elem_classes=["qalam-starters"]):
                starter_buttons = [
                    (gr.Button(title, size="sm", elem_classes=["qalam-starter-btn"]), text)
                    for title, text in STARTER_PROMPTS
                ]

        # Right-hand controls & telemetry rail
        with gr.Column(scale=3, elem_classes=["qalam-rail"]):
            gr.Markdown("### Model and decoding")
            model_select = gr.Dropdown(
                choices=model_labels,
                value=default_label,
                label="Active model",
                interactive=True,
            )
            max_tokens = gr.Slider(
                minimum=32,
                maximum=512,
                value=256,
                step=32,
                label="Max output tokens",
            )
            temperature = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.0,
                step=0.05,
                label="Temperature (0 = deterministic greedy)",
            )
            top_p = gr.Slider(
                minimum=0.5,
                maximum=1.0,
                value=0.9,
                step=0.05,
                label="Top-p nucleus (when temperature > 0)",
            )
            with gr.Accordion("System prompt", open=False):
                sys_prompt = gr.Textbox(
                    value=DEFAULT_SYSTEM_PROMPT,
                    lines=3,
                    show_label=False,
                )

            clear_btn = gr.Button("Clear conversation", variant="secondary")

            gr.Markdown("### Run status")
            telemetry = gr.Markdown(
                value="Ready. Default model loads from Hugging Face on first message.",
                elem_classes=["qalam-telemetry"],
            )

    def respond(user_text: str, history: list[dict], model_name: str, sys_text: str, max_tok: int, temp: float, p_val: float):
        clean = (user_text or "").strip()
        if not clean:
            yield history, "", "Enter a message in Urdu or English first."
            return

        prior = list(history or [])
        updated = prior + [{"role": "user", "content": clean}, {"role": "assistant", "content": ""}]
        yield updated, "", f"Loading {model_name}..."

        try:
            for partial, status in stream_reply(
                manager=manager,
                model_choice=model_name,
                prompt=clean,
                history=prior,
                system_prompt=sys_text,
                max_new_tokens=max_tok,
                temperature=temp,
                top_p=p_val,
            ):
                updated[-1] = {"role": "assistant", "content": partial}
                yield updated, "", status
        except Exception as exc:
            updated[-1] = {"role": "assistant", "content": f"Generation failed: {exc}"}
            yield updated, "", f"Error: {exc}"

    inputs = [prompt_box, chatbot, model_select, sys_prompt, max_tokens, temperature, top_p]
    outputs = [chatbot, prompt_box, telemetry]

    send_btn.click(fn=respond, inputs=inputs, outputs=outputs)
    prompt_box.submit(fn=respond, inputs=inputs, outputs=outputs)
    clear_btn.click(
        fn=lambda: ([], "", "Conversation cleared."),
        inputs=None,
        outputs=outputs,
    )

    for btn, text in starter_buttons:
        btn.click(fn=lambda t=text: t, inputs=None, outputs=prompt_box)
