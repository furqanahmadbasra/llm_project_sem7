"""
Simple Gradio bilingual (Urdu-English) chat demo for Qalam-0.5B (Deliverable 4).

Usage:
    python -m app.demo --model-path adeelnustllm/qalam-0.5b-sft
"""

from __future__ import annotations

import argparse

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.chat_output import ChatEndProcessor
from configs.project_config import HF_SFT_REPO, SYSTEM_PROMPT_BILINGUAL


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    return tokenizer, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Qalam-0.5B Gradio demo.")
    parser.add_argument("--model-path", type=str, default=HF_SFT_REPO)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--raw-endings", action="store_true",
                        help="Disable the Qalam demo's end-of-turn heuristic")
    args = parser.parse_args()

    tokenizer, model = load_model(args.model_path)

    processors = []
    vocab = tokenizer.get_vocab()
    end = vocab.get("<|im_end|>")
    start = vocab.get("<|im_start|>")
    if not args.raw_endings and end is not None and start is not None:
        # Both merged checkpoints inherited nearly identical boundary embeddings.
        # Leave models with distinct ChatML embeddings (e.g. Instruct) alone.
        weight = model.get_output_embeddings().weight.detach()
        similarity = torch.nn.functional.cosine_similarity(weight[start].float(), weight[end].float(), dim=0)
        if similarity.item() > 0.9999:
            processors.append(ChatEndProcessor(end))

    def chat(message: str, history: list[tuple[str, str]]) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT_BILINGUAL}]
        for user_msg, bot_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})
        messages.append({"role": "user", "content": message})

        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(rendered, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                logits_processor=processors,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = out[0][inputs.input_ids.shape[1] :]
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    demo = gr.ChatInterface(
        fn=chat,
        title="Qalam-0.5B — Bilingual Urdu–English Assistant",
        description="Compact Qwen2.5-0.5B model adapted via Continual Pre-Training (CPT) and SFT.",
        examples=[
            "پاکستان کا دارالحکومت کون سا ہے؟ مختصراً بتائیں۔",
            "Explain continual pre-training in two simple sentences.",
            "Translate to Urdu: Artificial intelligence is transforming education.",
            "مندرجہ ذیل جملے کا انگریزی میں ترجمہ کریں: علم حاصل کرنا ہر انسان کا حق ہے۔",
        ],
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
