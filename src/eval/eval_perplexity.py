"""
Stage 4: Sliding-window Perplexity (PPL) evaluator on held-out Urdu & English JSONL sets.
Used to benchmark:
  - Qwen/Qwen2.5-0.5B (base)
  - CPT checkpoints (Experiment 1 ratio comparison)
  - Final Qalam CPT->SFT vs Direct SFT vs Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def compute_ppl(model, tokenizer, jsonl_path: Path, max_length: int = 1024, stride: int = 512) -> dict:
    texts = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            texts.append(json.loads(line)["text"])

    full_text = f"\n\n{tokenizer.eos_token}\n\n".join(texts)
    encodings = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
    input_ids = encodings.input_ids
    seq_len = input_ids.size(1)

    device = next(model.parameters()).device
    nll_sum = 0.0
    total_tokens = 0
    prev_end_loc = 0

    for begin_loc in tqdm(range(0, seq_len, stride), desc=f"PPL {jsonl_path.name}"):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        ids = input_ids[:, begin_loc:end_loc].to(device)
        target_ids = ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(ids, labels=target_ids)
            neg_log_likelihood = outputs.loss * trg_len

        nll_sum += neg_log_likelihood.item()
        total_tokens += trg_len
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    avg_nll = nll_sum / total_tokens
    return {
        "file": jsonl_path.name,
        "tokens_evaluated": total_tokens,
        "avg_nll": round(avg_nll, 4),
        "perplexity": round(math.exp(avg_nll), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Urdu & English perplexity.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--ur-val", type=Path, required=True)
    parser.add_argument("--en-val", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
        device_map="auto",
    )
    model.eval()

    results = {
        "model_path": args.model_path,
        "ur": compute_ppl(model, tokenizer, args.ur_val, args.max_length, args.stride),
        "en": compute_ppl(model, tokenizer, args.en_val, args.max_length, args.stride),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
