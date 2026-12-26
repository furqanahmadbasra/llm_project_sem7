"""Tab 1: Streaming bilingual (Urdu–English) chat workspace."""

from __future__ import annotations

import gradio as gr

from app.config import DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY, STARTER_PROMPTS
from app.inference import ModelManager, stream_reply


def build_chat_tab(manager: ModelManager) -> None:
    model_labels = [spec.label for spec in MODEL_REGISTRY.values()]
    default_label = MODEL_REGISTRY["qalam_sft"].label

    gr.Markdown("## Chat\nAsk, summarize, or translate in Urdu and English.", elem_classes=["qalam-heading"])

    with gr.Row(equal_height=True, elem_classes=["qalam-chat-layout"]):
        with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-conversation"]):
            chatbot = gr.Chatbot(
                label="Conversation",
                type="messages",
                height="clamp(320px, 56dvh, 576px)",
                show_label=False,
                container=False,
                elem_classes=["qalam-chat-box"],
                placeholder=(
                    '<div class="qalam-empty">'
                    '<span class="qalam-empty-mark" lang="ur" dir="rtl" aria-hidden="true">قلم</span>'
                    '<h3>Start a conversation</h3>'
                    '<p>Write in Urdu or English, or choose a prompt below.</p></div>'
                ),
                show_copy_button=True,
            )

            with gr.Column(min_width=0, elem_classes=["qalam-composer"]):
                with gr.Row(elem_classes=["qalam-composer-row"]):
                    prompt_box = gr.Textbox(
                        label="Message",
                        placeholder="Write a message",
                        show_label=False,
                        container=False,
                        lines=1,
                        max_lines=6,
                        min_width=0,
                        elem_classes=["qalam-input"],
                    )
                    send_btn = gr.Button("Send", variant="primary", min_width=0)

                with gr.Row(elem_classes=["qalam-starters"]):
                    starter_buttons = [
                        (gr.Button(title, size="sm", min_width=0, elem_classes=["qalam-starter-btn"]), text)
                        for title, text in STARTER_PROMPTS
                    ]

        with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-rail"]):
            gr.Markdown("### Model", elem_classes=["qalam-panel-title"])
            model_select = gr.Dropdown(
                choices=model_labels,
                value=default_label,
                label="Active model",
                interactive=True,
                min_width=0,
            )
            with gr.Accordion("Advanced settings", open=False, elem_classes=["qalam-advanced"]):
                max_tokens = gr.Slider(minimum=32, maximum=512, value=256, step=32, label="Max output tokens")
                temperature = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.0, step=0.05,
                    label="Temperature", info="0 gives deterministic replies.",
                )
                top_p = gr.Slider(
                    minimum=0.5, maximum=1.0, value=0.9, step=0.05,
                    label="Top-p", info="Applies above zero temperature.",
                )
                sys_prompt = gr.Textbox(label="System prompt", value=DEFAULT_SYSTEM_PROMPT, lines=3)

            clear_btn = gr.Button("Clear conversation", variant="secondary")
            telemetry = gr.Markdown(value="Ready to chat", elem_classes=["qalam-telemetry"])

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
