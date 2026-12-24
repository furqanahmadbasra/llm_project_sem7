"""
Stage 3: Supervised Fine-Tuning (SFT) script for Qalam-0.5B.

Supports BOTH:
  - Main model (`CPT -> SFT`): pass the merged CPT checkpoint as --base-model
  - Experiment 2 baseline (`Direct SFT`): pass Qwen/Qwen2.5-0.5B as --base-model

Formats JSONL `messages` arrays with Qwen2.5's ChatML chat template.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from configs.project_config import DEFAULT_LORA_CONFIG, SEED
from src.train.train_cpt import save_loss_curve


def main() -> None:
    parser = argparse.ArgumentParser(description="ChatML SFT trainer for Qalam-0.5B.")
    parser.add_argument("--base-model", type=str, required=True, help="CPT merged path or Qwen/Qwen2.5-0.5B")
    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--val-file", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default="sft_run")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--merge-and-save", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    # Load Qwen2.5-Instruct tokenizer chat template so ChatML tokens match cleanly
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.chat_template is None:
        instruct_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=False)
        tokenizer.chat_template = instruct_tok.chat_template
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})

    def format_chat(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = raw_ds.map(format_chat)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=DEFAULT_LORA_CONFIG["r"],
        lora_alpha=DEFAULT_LORA_CONFIG["lora_alpha"],
        lora_dropout=DEFAULT_LORA_CONFIG["lora_dropout"],
        target_modules=DEFAULT_LORA_CONFIG["target_modules"],
    )

    sft_cfg = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_length=args.max_seq_len,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        fp16=torch.cuda.is_available() and not use_bf16,
        bf16=use_bf16,
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = args.output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved SFT LoRA adapter to {adapter_dir}")

    if args.merge_and_save:
        merged_dir = args.output_dir / "merged"
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Saved merged SFT model to {merged_dir}")

    save_loss_curve(
        trainer.state.log_history,
        Path("outputs/logs") / f"{args.run_name}_losses.csv",
        Path("outputs/plots") / f"{args.run_name}_loss_curve.png",
        title=f"SFT Loss: {args.run_name}",
    )


if __name__ == "__main__":
    main()
