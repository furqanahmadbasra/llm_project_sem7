"""
Stage 2: Continual Pre-Training (CPT) script for Qalam-0.5B.

Uses Qwen/Qwen2.5-0.5B (base) + LoRA (or optional 4-bit QLoRA) on packed fixed-length
next-token prediction chunks built from Stage 1's JSONL files.
Logs train/val loss CSV, saves loss curve PNG, saves LoRA adapter, and optionally
merges into a standalone checkpoint for Stage 3 (SFT).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import chain
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from configs.project_config import BASE_MODEL_ID, DEFAULT_LORA_CONFIG, SEED


def tokenize_and_pack(dataset, tokenizer, seq_len: int):
    eos_id = tokenizer.eos_token_id

    def tok_fn(batch):
        enc = tokenizer(batch["text"], add_special_tokens=False)
        enc["input_ids"] = [ids + [eos_id] for ids in enc["input_ids"]]
        return {"input_ids": enc["input_ids"]}

    tokenized = dataset.map(tok_fn, batched=True, remove_columns=dataset.column_names)

    def group_texts(examples):
        concatenated = list(chain.from_iterable(examples["input_ids"]))
        total_len = (len(concatenated) // seq_len) * seq_len
        chunks = [concatenated[i : i + seq_len] for i in range(0, total_len, seq_len)]
        return {"input_ids": chunks, "labels": [c[:] for c in chunks]}

    return tokenized.map(group_texts, batched=True)


def save_loss_curve(log_history: list[dict], out_csv: Path, out_png: Path, title: str) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    train_pts, eval_pts = [], []
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss_type", "loss", "ppl"])
        for row in log_history:
            step = row.get("step", 0)
            if "loss" in row:
                train_pts.append((step, row["loss"]))
                w.writerow([step, "train", row["loss"], math.exp(min(row["loss"], 20))])
            for k, v in row.items():
                if k.endswith("_loss") and k.startswith("eval"):
                    eval_pts.append((step, k, v))
                    w.writerow([step, k, v, math.exp(min(v, 20))])

    plt.figure(figsize=(8, 4.5))
    if train_pts:
        plt.plot([x[0] for x in train_pts], [x[1] for x in train_pts], label="train_loss")
    for key in sorted({e[1] for e in eval_pts}):
        pts = [(s, v) for s, k, v in eval_pts if k == key]
        plt.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=key)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="CPT LoRA/QLoRA trainer for Qalam-0.5B.")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--val-ur-file", type=str, required=True)
    parser.add_argument("--val-en-file", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default="cpt_run")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--use-4bit", action="store_true", help="Enable QLoRA 4-bit")
    parser.add_argument("--merge-and-save", action="store_true", help="Also save merged weights")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset(
        "json",
        data_files={
            "train": args.train_file,
            "val_ur": args.val_ur_file,
            "val_en": args.val_en_file,
        },
    )
    train_ds = tokenize_and_pack(raw_ds["train"], tokenizer, args.seq_len)
    eval_ur = tokenize_and_pack(raw_ds["val_ur"], tokenizer, args.seq_len)
    eval_en = tokenize_and_pack(raw_ds["val_en"], tokenizer, args.seq_len)

    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if args.use_4bit
        else None
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_cfg,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
    )
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=DEFAULT_LORA_CONFIG["r"],
        lora_alpha=DEFAULT_LORA_CONFIG["lora_alpha"],
        lora_dropout=DEFAULT_LORA_CONFIG["lora_dropout"],
        target_modules=DEFAULT_LORA_CONFIG["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=torch.cuda.is_available() and not use_bf16,
        bf16=use_bf16,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset={"ur": eval_ur, "en": eval_en},
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()

    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved CPT LoRA adapter to {adapter_dir}")

    if args.merge_and_save and not args.use_4bit:
        merged_dir = args.output_dir / "merged"
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Saved merged CPT model to {merged_dir}")

    out_csv = Path("outputs/logs") / f"{args.run_name}_losses.csv"
    out_png = Path("outputs/plots") / f"{args.run_name}_loss_curve.png"
    save_loss_curve(trainer.state.log_history, out_csv, out_png, title=f"CPT Loss: {args.run_name}")

    summary = {"run_name": args.run_name, "args": {k: str(v) for k, v in vars(args).items()}}
    (Path("outputs/metrics") / f"{args.run_name}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved loss curve to {out_png}")


if __name__ == "__main__":
    main()
