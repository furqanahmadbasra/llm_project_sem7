"""
Stage 2: Continual Pre-Training (CPT) script for Qalam-0.5B.

Uses Qwen/Qwen2.5-0.5B (base) + LoRA (or optional 4-bit QLoRA) on packed fixed-length
next-token prediction chunks built from Stage 1's JSONL files.

Features:
- Validates input JSONL files, drops empty/null texts, and logs exact token/chunk stats
- Explicit attention_mask on packed sequences (avoids Qwen2 pad==eos warning)
- Gradient checkpointing support (safe with PEFT via enable_input_require_grads)
- NaN/Inf loss detection callback (stops immediately instead of wasting GPU)
- Step-0 + periodic + final evaluation on both Urdu (val_ur) and English (val_en)
- Auto-resume from latest checkpoint-* in --output-dir (safe against Colab disconnects)
- Saves LoRA adapter, optional merged model, loss CSV, loss curve PNG, and full run summary JSON
  to both --artifacts-dir (e.g. Google Drive) and local outputs/ when requested.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import disable_progress_bars, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from configs.project_config import BASE_MODEL_ID, DEFAULT_LORA_CONFIG, SEED


class CleanProgressCallback(TrainerCallback):
    """Print clean, human-readable step, epoch, loss, PPL, elapsed, and ETA lines."""

    def __init__(self, total_epochs: float) -> None:
        self.total_epochs = total_epochs
        self.train_start: float | None = None
        self.last_step = 0
        self.last_time: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start = time.time()
        self.last_time = self.train_start
        self.last_step = state.global_step
        print(
            f"[TRAIN] Starting: total_steps={state.max_steps}, epochs={self.total_epochs}, "
            f"log_every={args.logging_steps}, eval_every={args.eval_steps}, save_every={args.save_steps}",
            flush=True,
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or self.train_start is None:
            return
        now = time.time()
        step = state.global_step
        max_steps = max(1, state.max_steps)
        pct = 100.0 * step / max_steps
        epoch = float(logs.get("epoch", state.epoch or 0.0))
        elapsed_min = (now - self.train_start) / 60.0

        if "loss" in logs:
            delta_steps = max(1, step - self.last_step)
            sec_per_step = (now - (self.last_time or self.train_start)) / delta_steps
            eta_min = max(0.0, (max_steps - step) * sec_per_step / 60.0)
            loss_v = float(logs["loss"])
            lr_v = float(logs.get("learning_rate", 0.0))
            print(
                f"[STEP {step:>4}/{max_steps} | {pct:5.1f}% | Epoch {epoch:.2f}/{self.total_epochs:.1f}] "
                f"train_loss={loss_v:.4f} | lr={lr_v:.2e} | {sec_per_step:.1f}s/step | "
                f"elapsed={elapsed_min:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )
            self.last_step = step
            self.last_time = now

        for prefix, label in [("eval_ur", "val_ur"), ("eval_en", "val_en")]:
            loss_key = f"{prefix}_loss"
            if loss_key in logs:
                v = float(logs[loss_key])
                rt = float(logs.get(f"{prefix}_runtime", 0.0))
                print(
                    f"[EVAL {step:>4}/{max_steps} | {pct:5.1f}% | Epoch {epoch:.2f}/{self.total_epochs:.1f}] "
                    f"{label}_loss={v:.4f} (PPL={safe_ppl(v)}) | eval_time={rt:.1f}s",
                    flush=True,
                )

    def on_save(self, args, state, control, **kwargs):
        max_steps = max(1, state.max_steps)
        pct = 100.0 * state.global_step / max_steps
        print(
            f"[CHECKPOINT] Saved step {state.global_step}/{max_steps} ({pct:.1f}%) -> "
            f"{args.output_dir}/checkpoint-{state.global_step}",
            flush=True,
        )


class NaNLossGuardCallback(TrainerCallback):
    """Stop training immediately if train or eval loss becomes NaN or Inf."""

    def __init__(self) -> None:
        self.nan_detected = False
        self.nan_reason: str | None = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control
        for key, value in logs.items():
            if "loss" in key and isinstance(value, (int, float)):
                if math.isnan(value) or math.isinf(value):
                    self.nan_detected = True
                    self.nan_reason = f"{key}={value} at step {state.global_step}"
                    print(f"[ERROR] Detected non-finite {self.nan_reason}. Aborting training.")
                    control.should_training_stop = True
        return control


def find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def clean_and_pack(dataset, tokenizer, seq_len: int, split_name: str):
    raw_count = len(dataset)
    if "text" not in dataset.column_names:
        raise ValueError(f"Split '{split_name}' is missing required 'text' column. Found: {dataset.column_names}")

    dataset = dataset.filter(lambda x: isinstance(x["text"], str) and len(x["text"].strip()) > 0)
    valid_count = len(dataset)
    dropped = raw_count - valid_count
    if valid_count == 0:
        raise ValueError(f"Split '{split_name}' has 0 valid non-empty text rows after filtering!")
    if dropped > 0:
        print(f"[WARN] Split '{split_name}': dropped {dropped} empty/null rows ({valid_count} kept).")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer has no eos_token_id; cannot pack documents safely.")

    def tok_fn(batch):
        enc = tokenizer(batch["text"], add_special_tokens=False)
        enc["input_ids"] = [ids + [eos_id] for ids in enc["input_ids"]]
        return {"input_ids": enc["input_ids"]}

    tokenized = dataset.map(tok_fn, batched=True, remove_columns=dataset.column_names)

    def group_texts(examples):
        concatenated = list(chain.from_iterable(examples["input_ids"]))
        total_len = (len(concatenated) // seq_len) * seq_len
        chunks = [concatenated[i : i + seq_len] for i in range(0, total_len, seq_len)]
        attn = [[1] * seq_len for _ in chunks]
        return {"input_ids": chunks, "attention_mask": attn, "labels": [c[:] for c in chunks]}

    packed = tokenized.map(group_texts, batched=True)
    if len(packed) == 0:
        raise ValueError(
            f"Split '{split_name}' produced 0 packed chunks of seq_len={seq_len}. "
            "Dataset may be too small for this sequence length."
        )
    print(
        f"[DATA] Split '{split_name}': {valid_count:,} docs -> "
        f"{len(packed):,} packed chunks x {seq_len} tokens = {len(packed) * seq_len:,} tokens"
    )
    return packed, valid_count, len(packed) * seq_len


def safe_ppl(loss_val: float | None) -> float | None:
    if loss_val is None or math.isnan(loss_val) or math.isinf(loss_val):
        return None
    return round(math.exp(min(loss_val, 20.0)), 4)


def save_loss_curve(log_history: list[dict], out_csv: Path, out_png: Path, title: str) -> dict:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    train_pts: list[tuple[int, float]] = []
    eval_pts: list[tuple[int, str, float]] = []
    latest_metrics: dict[str, float] = {}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss_type", "loss", "ppl"])
        for row in log_history:
            step = int(row.get("step", 0))
            if "loss" in row and isinstance(row["loss"], (int, float)) and not math.isnan(row["loss"]):
                val = float(row["loss"])
                train_pts.append((step, val))
                latest_metrics["final_train_loss"] = round(val, 4)
                w.writerow([step, "train", round(val, 6), safe_ppl(val)])
            for k, v in row.items():
                if k.endswith("_loss") and k.startswith("eval") and isinstance(v, (int, float)) and not math.isnan(v):
                    val = float(v)
                    eval_pts.append((step, k, val))
                    latest_metrics[f"final_{k}"] = round(val, 4)
                    latest_metrics[f"final_{k.replace('_loss', '_ppl')}"] = safe_ppl(val)
                    w.writerow([step, k, round(val, 6), safe_ppl(val)])

    plt.figure(figsize=(9, 5))
    if train_pts:
        plt.plot([x[0] for x in train_pts], [x[1] for x in train_pts], label="train_loss", alpha=0.85)
    for key in sorted({e[1] for e in eval_pts}):
        pts = [(s, v) for s, k, v in eval_pts if k == key]
        plt.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=2, label=key)
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

    return latest_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="CPT LoRA/QLoRA trainer for Qalam-0.5B.")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-ur-file", type=Path, required=True)
    parser.add_argument("--val-en-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Checkpoint & adapter directory (Drive)")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where logs/, plots/, and metrics/ will be saved",
    )
    parser.add_argument("--run-name", type=str, default="cpt_run")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_CONFIG["r"])
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_CONFIG["lora_alpha"])
    parser.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_CONFIG["lora_dropout"])
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max optimizer steps (e.g. 5 for smoke test)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Save VRAM on T4 GPUs")
    parser.add_argument("--use-4bit", action="store_true", help="Enable QLoRA 4-bit")
    parser.add_argument("--merge-and-save", action="store_true", help="Also save merged standalone weights")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="none",
        help="'auto' to resume latest checkpoint-* in output-dir, a path, or 'none'",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    for label, path in [
        ("train-file", args.train_file),
        ("val-ur-file", args.val_ur_file),
        ("val-en-file", args.val_en_file),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required {label} not found: {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "logs").mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "plots").mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "metrics").mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(timezone.utc)
    t0 = time.time()

    has_cuda = torch.cuda.is_available()
    cc_major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = has_cuda and cc_major >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = has_cuda and not use_bf16
    use_tf32 = has_cuda and cc_major >= 8
    if use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if has_cuda else 0.0

    print("=" * 72)
    print(f"[CPT] Run Name   : {args.run_name}")
    print(f"[CPT] Base Model : {args.base_model}")
    print(f"[CPT] Device     : {gpu_name} ({gpu_vram_gb} GB VRAM) | bf16={use_bf16} | fp16={use_fp16} | tf32={use_tf32}")
    print(f"[CPT] LoRA       : r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}, 4bit={args.use_4bit}")
    print(f"[CPT] Batching   : bs={args.batch_size} x accum={args.grad_accum} = {args.batch_size * args.grad_accum} seqs "
          f"({args.batch_size * args.grad_accum * args.seq_len:,} tokens/step)")
    print(f"[CPT] Checkpoints: {args.output_dir}")
    print(f"[CPT] Artifacts  : {args.artifacts_dir}")
    print("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    disable_progress_bars()
    print("[DATA] Loading and packing train/val_ur/val_en datasets...", flush=True)
    raw_ds = load_dataset(
        "json",
        data_files={
            "train": str(args.train_file),
            "val_ur": str(args.val_ur_file),
            "val_en": str(args.val_en_file),
        },
    )
    train_ds, train_docs, train_tokens = clean_and_pack(raw_ds["train"], tokenizer, args.seq_len, "train")
    eval_ur, val_ur_docs, val_ur_tokens = clean_and_pack(raw_ds["val_ur"], tokenizer, args.seq_len, "val_ur")
    eval_en, val_en_docs, val_en_tokens = clean_and_pack(raw_ds["val_en"], tokenizer, args.seq_len, "val_en")

    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if args.use_4bit
        else None
    )

    model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_cfg,
        dtype=model_dtype,
        device_map="auto" if has_cuda else None,
    )
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=DEFAULT_LORA_CONFIG["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    eff_bs = args.batch_size * args.grad_accum
    est_total_steps = args.max_steps if args.max_steps > 0 else max(1, math.ceil(len(train_ds) * args.epochs / eff_bs))
    warmup_steps = max(1, int(est_total_steps * 0.05)) if est_total_steps >= 20 else 0

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=min(args.batch_size, 4),
        eval_accumulation_steps=4,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        optim="adamw_torch_fused" if has_cuda else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        eval_on_start=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=use_fp16,
        bf16=use_bf16,
        tf32=use_tf32,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_num_workers=2 if has_cuda else 0,
        dataloader_pin_memory=has_cuda,
        disable_tqdm=True,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )

    nan_guard = NaNLossGuardCallback()
    progress_cb = CleanProgressCallback(total_epochs=args.epochs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset={"ur": eval_ur, "en": eval_en},
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[nan_guard, progress_cb],
    )
    trainer.remove_callback(PrinterCallback)

    resume_arg = None
    if args.resume_from_checkpoint == "auto":
        resume_arg = find_latest_checkpoint(args.output_dir)
        if resume_arg:
            print(f"[RESUME] Resuming from latest checkpoint: {resume_arg}")
        else:
            print("[RESUME] No existing checkpoint-* found; starting fresh.")
    elif args.resume_from_checkpoint not in ("none", "", "false", "False"):
        resume_arg = args.resume_from_checkpoint
        print(f"[RESUME] Resuming from specified checkpoint: {resume_arg}")

    # Guard against resuming an fp16 (T4) checkpoint on a bf16 (L4/A100/G4) GPU:
    # fp16 checkpoints save scaler.pt, whereas bf16 runs have accelerator.scaler=None.
    if resume_arg and not use_fp16:
        scaler_file = Path(resume_arg) / "scaler.pt"
        if scaler_file.exists():
            scaler_backup = Path(resume_arg) / "scaler.pt.fp16_bak"
            scaler_file.rename(scaler_backup)
            print(f"[RESUME] Resuming fp16 checkpoint on bf16 GPU -> moved {scaler_file.name} to {scaler_backup.name}")

    train_result = trainer.train(resume_from_checkpoint=resume_arg)

    if nan_guard.nan_detected:
        raise RuntimeError(
            f"CPT aborted due to non-finite loss ({nan_guard.nan_reason}). "
            "Refusing to save corrupted adapter/merged checkpoint."
        )
    if math.isnan(float(train_result.training_loss)) or math.isinf(float(train_result.training_loss)):
        raise RuntimeError(
            f"CPT produced non-finite training_loss={train_result.training_loss}. "
            "Refusing to save corrupted checkpoint."
        )

    print("[EVAL] Running final evaluation on val_ur and val_en...")
    final_eval_ur = trainer.evaluate(eval_dataset=eval_ur, metric_key_prefix="eval_ur")
    final_eval_en = trainer.evaluate(eval_dataset=eval_en, metric_key_prefix="eval_en")

    ur_loss = final_eval_ur.get("eval_ur_loss")
    en_loss = final_eval_en.get("eval_en_loss")
    for split_lbl, val in [("val_ur", ur_loss), ("val_en", en_loss)]:
        if val is None or math.isnan(float(val)) or math.isinf(float(val)):
            raise RuntimeError(
                f"Final evaluation produced non-finite {split_lbl}_loss={val}. "
                "Refusing to save corrupted checkpoint."
            )

    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[SAVE] Saved CPT LoRA adapter to {adapter_dir}")

    merged_dir = None
    if args.merge_and_save:
        if args.use_4bit:
            print("[WARN] --merge-and-save requested with --use-4bit; skipping direct merge (dequantize first).")
        else:
            merged_dir = args.output_dir / "merged"
            merged = model.merge_and_unload()
            merged.save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
            print(f"[SAVE] Saved merged CPT model to {merged_dir}")

    out_csv = args.artifacts_dir / "logs" / f"{args.run_name}_losses.csv"
    out_png = args.artifacts_dir / "plots" / f"{args.run_name}_loss_curve.png"
    curve_metrics = save_loss_curve(
        trainer.state.log_history,
        out_csv,
        out_png,
        title=f"CPT Loss Curve: {args.run_name}",
    )

    elapsed_sec = round(time.time() - t0, 1)
    finished_at = datetime.now(timezone.utc)

    summary = {
        "run_name": args.run_name,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "elapsed_seconds": elapsed_sec,
        "elapsed_minutes": round(elapsed_sec / 60.0, 2),
        "hardware": {
            "gpu": gpu_name,
            "vram_gb": gpu_vram_gb,
            "bf16": use_bf16,
            "fp16": use_fp16,
        },
        "model": {
            "base_model": args.base_model,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round(100.0 * trainable_params / total_params, 4),
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": DEFAULT_LORA_CONFIG["target_modules"],
            "use_4bit": args.use_4bit,
            "gradient_checkpointing": args.gradient_checkpointing,
        },
        "dataset": {
            "train_file": str(args.train_file),
            "train_docs": train_docs,
            "train_packed_tokens": train_tokens,
            "val_ur_docs": val_ur_docs,
            "val_ur_packed_tokens": val_ur_tokens,
            "val_en_docs": val_en_docs,
            "val_en_packed_tokens": val_en_tokens,
            "seq_len": args.seq_len,
        },
        "training": {
            "global_steps": trainer.state.global_step,
            "train_loss_avg": round(float(train_result.training_loss), 4),
            "effective_batch_size_seqs": args.batch_size * args.grad_accum,
            "tokens_per_step": args.batch_size * args.grad_accum * args.seq_len,
            "lr": args.lr,
            "epochs": args.epochs,
            "seed": args.seed,
        },
        "final_eval": {
            "val_ur_loss": round(float(ur_loss), 4) if ur_loss is not None else None,
            "val_ur_ppl": safe_ppl(ur_loss),
            "val_en_loss": round(float(en_loss), 4) if en_loss is not None else None,
            "val_en_ppl": safe_ppl(en_loss),
        },
        "curve_metrics": curve_metrics,
        "saved_paths": {
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir) if merged_dir else None,
            "loss_csv": str(out_csv),
            "loss_png": str(out_png),
        },
    }

    summary_path = args.artifacts_dir / "metrics" / f"{args.run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"[DONE] {args.run_name} finished in {summary['elapsed_minutes']} min ({trainer.state.global_step} steps)")
    print(f"[DONE] Final val_ur: loss={summary['final_eval']['val_ur_loss']} | PPL={summary['final_eval']['val_ur_ppl']}")
    print(f"[DONE] Final val_en: loss={summary['final_eval']['val_en_loss']} | PPL={summary['final_eval']['val_en_ppl']}")
    print(f"[DONE] Summary JSON: {summary_path}")
    print(f"[DONE] Loss Curve  : {out_png}")
    print("=" * 72)


if __name__ == "__main__":
    main()
