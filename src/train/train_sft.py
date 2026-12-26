"""
Stage 3: Supervised Fine-Tuning (SFT) script for Qalam-0.5B.

Supports BOTH Experiment 2 runs under identical hyperparameters:
  1. Main model (`CPT -> SFT`): pass the verified Stage 2 merged CPT checkpoint as --base-model
  2. Experiment 2 baseline (`Direct SFT`): pass Qwen/Qwen2.5-0.5B as --base-model

Features:
- Formats JSONL `messages` arrays with Qwen2.5-Instruct's ChatML template
- Sets generation_config.eos_token_id = [<|im_end|>, <|endoftext|>] so chat stops cleanly
- Splits validation by language (val_ur / val_en) when `lang` column is present
- Multi-GPU safe: native bf16 + tf32 on CC >= 8 (L4/A100/H100/G4), native fp16 on T4
- Strict NaN/Inf abort (refuses to save corrupted adapter/merged weights)
- Auto-resume from checkpoint-* (with fp16->bf16 scaler.pt guard)
- Clean single-line progress logging (step, %, epoch, loss, PPL, elapsed, ETA)
- Saves LoRA adapter, merged model, loss CSV, loss curve PNG, and full summary JSON to --artifacts-dir
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import disable_progress_bars, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, PrinterCallback, Trainer
from trl import SFTConfig, SFTTrainer

from configs.project_config import DEFAULT_LORA_CONFIG, INSTRUCT_BASELINE_ID, SEED
from src.train.train_cpt import (
    CleanProgressCallback,
    NaNLossGuardCallback,
    find_latest_checkpoint,
    safe_ppl,
    save_loss_curve,
)


def validate_messages_row(example: dict) -> bool:
    msgs = example.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    has_user = any(isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip() for m in msgs)
    has_asst = any(isinstance(m, dict) and m.get("role") == "assistant" and str(m.get("content", "")).strip() for m in msgs)
    return has_user and has_asst


def count_near_duplicate_rows(weight: torch.Tensor, token_id: int, threshold: float = 0.9999) -> int:
    """Count vocab rows with cosine similarity > threshold to token_id."""
    with torch.no_grad():
        w = weight.detach().float()
        norms = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        wn = w / norms
        cos = wn @ wn[token_id]
        return int((cos > threshold).sum().item())


class SafeSFTTrainer(SFTTrainer):
    """Avoid TRL fused_lm_head bypassing PEFT TrainableTokensWrapper on tied lm_head."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return Trainer.compute_loss(
            self,
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ChatML SFT trainer for Qalam-0.5B.")
    parser.add_argument("--base-model", type=str, required=True, help="CPT merged path or Qwen/Qwen2.5-0.5B")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Checkpoint & adapter directory (Drive)")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where logs/, plots/, and metrics/ will be saved",
    )
    parser.add_argument("--run-name", type=str, default="sft_run")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_CONFIG["r"])
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_CONFIG["lora_alpha"])
    parser.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_CONFIG["lora_dropout"])
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max steps (e.g. 5 for smoke test)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Save VRAM on T4 GPUs")
    parser.add_argument(
        "--train-chat-tokens",
        action="store_true",
        help="Train ChatML boundary token embeddings (<|im_start|>, <|im_end|>) so <|im_end|> separates from unused base tokens",
    )
    parser.add_argument("--merge-and-save", action="store_true", help="Also save merged standalone weights")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="none",
        help="'auto' to resume latest checkpoint-* in output-dir, a path, or 'none'",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    for label, path in [("train-file", args.train_file), ("val-file", args.val_file)]:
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
    print(f"[SFT] Run Name   : {args.run_name}")
    print(f"[SFT] Base Model : {args.base_model}")
    print(f"[SFT] Device     : {gpu_name} ({gpu_vram_gb} GB VRAM) | bf16={use_bf16} | fp16={use_fp16} | tf32={use_tf32}")
    print(f"[SFT] LoRA       : r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    print(f"[SFT] Batching   : bs={args.batch_size} x accum={args.grad_accum} = {args.batch_size * args.grad_accum} examples/step")
    print(f"[SFT] Checkpoints: {args.output_dir}")
    print(f"[SFT] Artifacts  : {args.artifacts_dir}")
    print("=" * 72)

    # Load tokenizer and ensure Qwen2.5-Instruct ChatML template is set
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.chat_template is None:
        instruct_tok = AutoTokenizer.from_pretrained(INSTRUCT_BASELINE_ID, trust_remote_code=False)
        tokenizer.chat_template = instruct_tok.chat_template
    # Keep pad_token as <|endoftext|> (151643) so <|im_end|> (151645) is never masked out as padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    chat_boundary_ids = [
        tid for tid in [im_start_id, im_end_id] if isinstance(tid, int) and tid >= 0
    ]
    chat_boundary_ids = list(dict.fromkeys(chat_boundary_ids))
    eos_ids = [tid for tid in [im_end_id, tokenizer.eos_token_id] if isinstance(tid, int) and tid >= 0]
    eos_ids = list(dict.fromkeys(eos_ids))

    disable_progress_bars()
    print("[DATA] Loading and formatting ChatML SFT train/val datasets...", flush=True)
    raw_ds = load_dataset("json", data_files={"train": str(args.train_file), "validation": str(args.val_file)})

    raw_train_n = len(raw_ds["train"])
    raw_val_n = len(raw_ds["validation"])
    train_clean = raw_ds["train"].filter(validate_messages_row)
    val_clean = raw_ds["validation"].filter(validate_messages_row)

    if len(train_clean) == 0 or len(val_clean) == 0:
        raise ValueError(f"Empty SFT split after validation: train={len(train_clean)}, val={len(val_clean)}")
    if len(train_clean) < raw_train_n or len(val_clean) < raw_val_n:
        print(
            f"[WARN] Dropped malformed SFT rows: train {raw_train_n - len(train_clean)}, "
            f"val {raw_val_n - len(val_clean)}"
        )

    def format_chat(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_ds = train_clean.map(format_chat, remove_columns=train_clean.column_names)
    val_ds = val_clean.map(format_chat)

    has_lang = "lang" in val_ds.column_names
    if has_lang:
        eval_ur = val_ds.filter(lambda x: x.get("lang") == "ur")
        eval_en = val_ds.filter(lambda x: x.get("lang") == "en")
        if len(eval_ur) > 0 and len(eval_en) > 0:
            drop_val_cols = [c for c in val_ds.column_names if c != "text"]
            eval_ur = eval_ur.remove_columns(drop_val_cols)
            eval_en = eval_en.remove_columns(drop_val_cols)
            eval_dataset = {"ur": eval_ur, "en": eval_en}
            print(
                f"[DATA] SFT splits ready: train={len(train_ds):,} | "
                f"val_ur={len(eval_ur):,} | val_en={len(eval_en):,}",
                flush=True,
            )
        else:
            drop_val_cols = [c for c in val_ds.column_names if c != "text"]
            eval_dataset = val_ds.remove_columns(drop_val_cols)
            has_lang = False
            print(f"[DATA] SFT splits ready: train={len(train_ds):,} | val={len(val_ds):,}", flush=True)
    else:
        drop_val_cols = [c for c in val_ds.column_names if c != "text"]
        eval_dataset = val_ds.remove_columns(drop_val_cols)
        print(f"[DATA] SFT splits ready: train={len(train_ds):,} | val={len(val_ds):,}", flush=True)

    model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=model_dtype,
        device_map="auto" if has_cuda else None,
    )
    model.config.use_cache = False
    if eos_ids:
        model.generation_config.eos_token_id = eos_ids
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    out_emb = model.get_output_embeddings()
    before_dups: dict[str, int] = {}
    if out_emb is not None and hasattr(out_emb, "weight"):
        for tok_lbl, tid in [("<|im_start|>", im_start_id), ("<|im_end|>", im_end_id)]:
            if isinstance(tid, int) and tid >= 0:
                before_dups[tok_lbl] = count_near_duplicate_rows(out_emb.weight, tid)

    lora_sig = inspect.signature(LoraConfig.__init__).parameters
    lora_kwargs: dict = {
        "task_type": "CAUSAL_LM",
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": DEFAULT_LORA_CONFIG["target_modules"],
    }
    token_train_mode = "frozen"
    if args.train_chat_tokens and chat_boundary_ids:
        if "trainable_token_indices" in lora_sig:
            lora_kwargs["trainable_token_indices"] = chat_boundary_ids
            token_train_mode = f"trainable_token_indices(ids={chat_boundary_ids})"
        else:
            # Fallback for older PEFT versions without trainable_token_indices
            model.config.tie_word_embeddings = False
            lora_kwargs["modules_to_save"] = ["embed_tokens", "lm_head"]
            token_train_mode = "modules_to_save(embed_tokens, lm_head, untied)"
    print(f"[TOKENS] Chat boundary training: {token_train_mode} | before_dups(cos>0.9999)={before_dups}", flush=True)

    lora_cfg = LoraConfig(**lora_kwargs)

    eff_bs = args.batch_size * args.grad_accum
    est_total_steps = args.max_steps if args.max_steps > 0 else max(1, math.ceil(len(train_ds) * args.epochs / eff_bs))
    warmup_steps = max(1, int(est_total_steps * 0.05)) if est_total_steps >= 20 else 0

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    extra_sft_kwargs = {}
    for fused_key in ("use_fused_lm_head", "fused_lm_head"):
        if fused_key in sft_sig:
            extra_sft_kwargs[fused_key] = False

    sft_cfg = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_length=args.max_seq_len,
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
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        dataloader_num_workers=2 if has_cuda else 0,
        dataloader_pin_memory=has_cuda,
        disable_tqdm=True,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        **extra_sft_kwargs,
    )

    nan_guard = NaNLossGuardCallback()
    progress_cb = CleanProgressCallback(total_epochs=args.epochs)
    trainer_cls = SafeSFTTrainer if args.train_chat_tokens else SFTTrainer
    trainer = trainer_cls(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_dataset,
        peft_config=lora_cfg,
        processing_class=tokenizer,
        callbacks=[nan_guard, progress_cb],
    )
    trainer.remove_callback(PrinterCallback)
    trainer.model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())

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

    # Guard against resuming an fp16 (T4) checkpoint on a bf16 (L4/A100/G4) GPU
    if resume_arg and not use_fp16:
        scaler_file = Path(resume_arg) / "scaler.pt"
        if scaler_file.exists():
            scaler_backup = Path(resume_arg) / "scaler.pt.fp16_bak"
            scaler_file.rename(scaler_backup)
            print(f"[RESUME] Moved {scaler_file.name} -> {scaler_backup.name} for bf16 resume")

    train_result = trainer.train(resume_from_checkpoint=resume_arg)

    if nan_guard.nan_detected:
        raise RuntimeError(
            f"SFT aborted due to non-finite loss ({nan_guard.nan_reason}). "
            "Refusing to save corrupted adapter/merged checkpoint."
        )
    if math.isnan(float(train_result.training_loss)) or math.isinf(float(train_result.training_loss)):
        raise RuntimeError(
            f"SFT produced non-finite training_loss={train_result.training_loss}. "
            "Refusing to save corrupted checkpoint."
        )

    print("[EVAL] Running final SFT validation...", flush=True)
    final_eval: dict[str, float | None] = {}
    res_all = trainer.evaluate()
    if has_lang:
        ur_loss = res_all.get("eval_ur_loss")
        en_loss = res_all.get("eval_en_loss")
        for lbl, val in [("val_ur", ur_loss), ("val_en", en_loss)]:
            if val is None or math.isnan(float(val)) or math.isinf(float(val)):
                raise RuntimeError(f"Final SFT eval produced non-finite {lbl}_loss={val}.")
        final_eval = {
            "val_ur_loss": round(float(ur_loss), 4),
            "val_ur_ppl": safe_ppl(ur_loss),
            "val_en_loss": round(float(en_loss), 4),
            "val_en_ppl": safe_ppl(en_loss),
        }
    else:
        all_loss = res_all.get("eval_loss")
        if all_loss is None or math.isnan(float(all_loss)) or math.isinf(float(all_loss)):
            raise RuntimeError(f"Final SFT eval produced non-finite eval_loss={all_loss}.")
        final_eval = {
            "val_loss": round(float(all_loss), 4),
            "val_ppl": safe_ppl(all_loss),
        }

    adapter_dir = args.output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[SAVE] Saved SFT LoRA adapter to {adapter_dir}")

    merged_dir = None
    after_dups: dict[str, int] = {}
    if args.merge_and_save:
        merged_dir = args.output_dir / "merged"
        merged = trainer.model.merge_and_unload()
        if getattr(merged.config, "tie_word_embeddings", False) and hasattr(merged, "tie_weights"):
            merged.tie_weights()
        merged_out_emb = merged.get_output_embeddings()
        if merged_out_emb is not None and hasattr(merged_out_emb, "weight"):
            for tok_lbl, tid in [("<|im_start|>", im_start_id), ("<|im_end|>", im_end_id)]:
                if isinstance(tid, int) and tid >= 0:
                    after_dups[tok_lbl] = count_near_duplicate_rows(merged_out_emb.weight, tid)
        print(
            f"[VERIFY-TOKENS] After merge: near-duplicate rows (cos>0.9999) "
            f"before={before_dups} -> after={after_dups}",
            flush=True,
        )
        if args.train_chat_tokens and after_dups.get("<|im_end|>", 0) > 1:
            raise RuntimeError(
                f"ChatML <|im_end|> token did NOT separate from unused base rows after merge! "
                f"before={before_dups}, after={after_dups}. Refusing to save broken merged checkpoint."
            )
        if eos_ids:
            merged.generation_config.eos_token_id = eos_ids
        merged.generation_config.pad_token_id = tokenizer.pad_token_id
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"[SAVE] Saved merged SFT model to {merged_dir}")

    out_csv = args.artifacts_dir / "logs" / f"{args.run_name}_losses.csv"
    out_png = args.artifacts_dir / "plots" / f"{args.run_name}_loss_curve.png"
    curve_metrics = save_loss_curve(
        trainer.state.log_history,
        out_csv,
        out_png,
        title=f"SFT Loss Curve: {args.run_name}",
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
            "tf32": use_tf32,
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
            "gradient_checkpointing": args.gradient_checkpointing,
            "train_chat_tokens": args.train_chat_tokens,
            "chat_token_mode": token_train_mode,
            "chat_boundary_ids": chat_boundary_ids,
            "chat_token_dups_before": before_dups,
            "chat_token_dups_after": after_dups,
            "eos_token_ids": eos_ids,
        },
        "dataset": {
            "train_file": str(args.train_file),
            "val_file": str(args.val_file),
            "train_rows": len(train_ds),
            "val_rows": len(val_ds),
            "max_seq_len": args.max_seq_len,
        },
        "training": {
            "global_steps": trainer.state.global_step,
            "train_loss_avg": round(float(train_result.training_loss), 4),
            "effective_batch_size": eff_bs,
            "lr": args.lr,
            "epochs": args.epochs,
            "warmup_steps": warmup_steps,
            "seed": args.seed,
        },
        "final_eval": final_eval,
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
    print(f"[DONE] Final eval : {final_eval}")
    print(f"[DONE] Summary    : {summary_path}")
    print(f"[DONE] Loss Curve : {out_png}")
    print("=" * 72)


if __name__ == "__main__":
    main()
