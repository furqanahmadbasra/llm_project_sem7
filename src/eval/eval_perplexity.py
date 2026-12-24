"""
Sliding-window Perplexity (PPL) evaluator on held-out Urdu & English JSONL sets.

Used to benchmark:
  - Qwen/Qwen2.5-0.5B (base, before CPT)
  - Qwen/Qwen2.5-0.5B-Instruct (official instruct baseline)
  - CPT checkpoints (Experiment 1 ratio comparison + Main CPT, merged or LoRA adapter)
  - Final Qalam CPT->SFT vs Direct SFT

Fixes & safeguards:
- Exact causal-LM shifted token count denominator (counts non -100 tokens in labels[:, 1:])
- Tokenizes document-by-document with EOS delimiter (matches CPT packing convention)
- Skips empty/malformed lines cleanly and guards against NaN/Inf window losses
- Supports both standalone/merged models and LoRA adapters (--adapter-path)
- Supports optional --test-ur split and logs full metadata + timestamps
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_token_stream(tokenizer, jsonl_path: Path) -> tuple[torch.Tensor, int, int]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Evaluation JSONL not found: {jsonl_path}")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer has no eos_token_id.")

    all_ids: list[int] = []
    docs_used = 0
    docs_skipped = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {jsonl_path} at line {line_no}: {exc}") from exc
            text = obj.get("text", "")
            if not isinstance(text, str) or not text.strip():
                docs_skipped += 1
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                docs_skipped += 1
                continue
            all_ids.extend(ids)
            all_ids.append(eos_id)
            docs_used += 1

    if len(all_ids) < 2:
        raise ValueError(f"Not enough tokens ({len(all_ids)}) in {jsonl_path} to compute perplexity.")

    return torch.tensor([all_ids], dtype=torch.long), docs_used, docs_skipped


def compute_ppl(
    model,
    tokenizer,
    jsonl_path: Path,
    max_length: int = 1024,
    stride: int = 512,
) -> dict:
    t0 = time.time()
    input_ids, docs_used, docs_skipped = load_token_stream(tokenizer, jsonl_path)
    seq_len = input_ids.size(1)

    device = next(model.parameters()).device
    nll_sum = 0.0
    total_tokens = 0
    nan_windows = 0
    windows = 0
    prev_end_loc = 0

    total_windows = max(1, (seq_len + stride - 1) // stride)
    next_pct = 10

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        if trg_len <= 0:
            break

        ids = input_ids[:, begin_loc:end_loc].to(device)
        if ids.size(1) < 2:
            break

        target_ids = ids.clone()
        target_ids[:, :-trg_len] = -100

        # Exact number of tokens included in causal LM shifted cross-entropy loss
        valid_tokens = int((target_ids[:, 1:] != -100).sum().item())
        if valid_tokens <= 0:
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
            continue

        with torch.no_grad():
            outputs = model(ids, labels=target_ids)
            loss_val = outputs.loss.float().item()

        if math.isnan(loss_val) or math.isinf(loss_val):
            nan_windows += 1
        else:
            nll_sum += loss_val * valid_tokens
            total_tokens += valid_tokens

        windows += 1
        pct = int((windows * 100) / total_windows)
        if pct >= next_pct:
            elapsed = time.time() - t0
            print(f"[PPL] {jsonl_path.name}: {pct:3d}% ({windows}/{total_windows}) | {elapsed:.1f}s", flush=True)
            next_pct = ((pct // 10) + 1) * 10

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    if total_tokens == 0:
        raise RuntimeError(f"All {windows} windows produced NaN/Inf loss on {jsonl_path.name}!")

    avg_nll = nll_sum / total_tokens
    ppl = math.exp(min(avg_nll, 20.0))
    return {
        "file": jsonl_path.name,
        "docs_evaluated": docs_used,
        "docs_skipped": docs_skipped,
        "windows_evaluated": windows,
        "nan_windows": nan_windows,
        "tokens_evaluated": total_tokens,
        "avg_nll": round(avg_nll, 4),
        "perplexity": round(ppl, 3),
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Urdu & English sliding-window perplexity.")
    parser.add_argument("--model-path", type=str, required=True, help="HF model ID or local merged checkpoint path")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter path to attach")
    parser.add_argument("--label", type=str, default=None, help="Human-readable label for reports")
    parser.add_argument("--ur-val", type=Path, required=True)
    parser.add_argument("--en-val", type=Path, required=True)
    parser.add_argument("--test-ur", type=Path, default=None, help="Optional held-out Urdu test JSONL")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available()
    cc_major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = has_cuda and cc_major >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    print(f"[PPL] Loading model: {args.model_path} (adapter={args.adapter_path}) | dtype={dtype}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype,
        device_map="auto" if has_cuda else None,
    )
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    results = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label or (args.adapter_path or args.model_path),
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "max_length": args.max_length,
        "stride": args.stride,
        "ur": compute_ppl(model, tokenizer, args.ur_val, args.max_length, args.stride),
        "en": compute_ppl(model, tokenizer, args.en_val, args.max_length, args.stride),
    }
    if args.test_ur is not None:
        results["test_ur"] = compute_ppl(model, tokenizer, args.test_ur, args.max_length, args.stride)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
