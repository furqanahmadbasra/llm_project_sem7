"""
Starter script for preparing a bilingual (Urdu + English) ChatML SFT dataset.

Combines open-source Urdu and English instruction datasets from Hugging Face,
normalizes Urdu Unicode, converts every example to standardized ChatML messages
(`[{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]`),
filters empty/low-quality rows, deduplicates, and writes sft_train.jsonl / sft_val.jsonl.

Note: Verify the exact column names and licenses of your chosen Hugging Face
instruction datasets before running the full SFT stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset

from configs.project_config import LOCAL_QALAM_DATA_DIR, SEED, SYSTEM_PROMPT_BILINGUAL
from src.preprocess.normalize import normalize_english, normalize_urdu

# Recommended English starting dataset (pass your chosen open-source Urdu instruction
# dataset ID explicitly via --ur-dataset, e.g. an Urdu Alpaca / Aya / instruction subset)
DEFAULT_EN_SFT = "yahma/alpaca-cleaned"


def to_chatml(user_text: str, assistant_text: str, lang: str, source: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_BILINGUAL},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        "lang": lang,
        "source": source,
    }


def extract_instruction_pair(row: dict) -> tuple[str, str] | None:
    """Handle common HF instruction schemas (alpaca, sharegpt/messages, prompt/response)."""
    if "messages" in row and isinstance(row["messages"], list):
        user_msg = next((m.get("content", "") for m in row["messages"] if m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in row["messages"] if m.get("role") == "assistant"), "")
        if user_msg and asst_msg:
            return str(user_msg), str(asst_msg)

    if "instruction" in row and "output" in row:
        inp = str(row.get("input", "") or "").strip()
        instr = str(row["instruction"]).strip()
        user_text = f"{instr}\n\n{inp}" if inp else instr
        return user_text, str(row["output"]).strip()

    if "prompt" in row and "response" in row:
        return str(row["prompt"]).strip(), str(row["response"]).strip()

    if "question" in row and "answer" in row:
        return str(row["question"]).strip(), str(row["answer"]).strip()

    return None


def load_pairs(
    dataset_id: str,
    lang: str,
    max_samples: int,
    split: str = "train",
    config: str | None = None,
) -> list[dict]:
    kwargs = {"split": split, "streaming": True}
    if config:
        kwargs["name"] = config
    ds = load_dataset(dataset_id, **kwargs)
    norm_fn = normalize_urdu if lang == "ur" else normalize_english

    seen: set[str] = set()
    examples: list[dict] = []
    for row in ds:
        pair = extract_instruction_pair(row)
        if not pair:
            continue
        u, a = norm_fn(pair[0]), norm_fn(pair[1])
        if len(u) < 5 or len(a) < 5:
            continue
        h = hashlib.sha256((u + "\n---\n" + a).encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        examples.append(to_chatml(u, a, lang=lang, source=dataset_id))
        if len(examples) >= max_samples:
            break
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bilingual ChatML SFT dataset.")
    parser.add_argument("--ur-dataset", type=str, required=True, help="HF Urdu instruction dataset ID")
    parser.add_argument("--ur-config", type=str, default=None)
    parser.add_argument("--en-dataset", type=str, default=DEFAULT_EN_SFT)
    parser.add_argument("--en-config", type=str, default=None)
    parser.add_argument("--ur-samples", type=int, default=15_000)
    parser.add_argument("--en-samples", type=int, default=15_000)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=LOCAL_QALAM_DATA_DIR / "sft")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"Loading Urdu SFT dataset: {args.ur_dataset} (up to {args.ur_samples:,} pairs)")
    ur_data = load_pairs(args.ur_dataset, lang="ur", max_samples=args.ur_samples, config=args.ur_config)
    print(f"  Collected {len(ur_data):,} Urdu pairs.")

    print(f"Loading English SFT dataset: {args.en_dataset} (up to {args.en_samples:,} pairs)")
    en_data = load_pairs(args.en_dataset, lang="en", max_samples=args.en_samples, config=args.en_config)
    print(f"  Collected {len(en_data):,} English pairs.")

    combined = ur_data + en_data
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    n_val = max(1, int(len(combined) * args.val_ratio))
    val_rows = combined[:n_val]
    train_rows = combined[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [("sft_train.jsonl", train_rows), ("sft_val.jsonl", val_rows)]:
        out_path = args.out_dir / fname
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {out_path} ({len(rows):,} rows)")

    manifest = {
        "ur_dataset": args.ur_dataset,
        "en_dataset": args.en_dataset,
        "ur_count": len(ur_data),
        "en_count": len(en_data),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "seed": args.seed,
    }
    (args.out_dir / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
