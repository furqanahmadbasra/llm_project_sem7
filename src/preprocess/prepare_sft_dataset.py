"""
Prepare a balanced, clean bilingual (Urdu + English) ChatML SFT dataset.

Default sources:
  - Urdu:    large-traversaal/urdu-instruct (cc-by-sa-4.0, 7 task categories)
  - English: yahma/alpaca-cleaned

Features:
  - Loads full splits and shuffles deterministically (seed=42) BEFORE sampling,
    so all task categories (QA, reasoning, translation, generation, etc.) are
    evenly represented.
  - Normalizes Urdu Unicode & strips residual HTML/control chars (keeps ZWNJ).
  - Smart Urdu script check: requires Urdu script on at least one side
    (user OR assistant >= 0.50 Urdu char ratio), preserving Urdu<->English
    translation pairs while dropping empty/non-Urdu noise.
  - Counts exact ChatML tokens using Qwen/Qwen2.5-0.5B-Instruct's tokenizer
    and drops examples exceeding --max-tokens (default 1024, aligned with SFT).
  - Deduplicates with SHA-256, writes sft_train.jsonl / sft_val.jsonl, saves
    sft_manifest.json (with category counts, token stats, dropped counts, SHA-256),
    and prints random Urdu & English samples for quick manual spot-checking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from configs.project_config import (
    INSTRUCT_BASELINE_ID,
    LOCAL_QALAM_DATA_DIR,
    SEED,
    SYSTEM_PROMPT_BILINGUAL,
)
from src.preprocess.normalize import normalize_english, normalize_urdu, urdu_char_ratio

DEFAULT_UR_SFT = "large-traversaal/urdu-instruct"
DEFAULT_EN_SFT = "yahma/alpaca-cleaned"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def to_chatml(user_text: str, assistant_text: str, lang: str, source: str, category: str | None = None) -> dict:
    rec = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_BILINGUAL},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        "lang": lang,
        "source": source,
    }
    if category:
        rec["category"] = category
    return rec


def extract_instruction_pair(row: dict) -> tuple[str, str, str | None] | None:
    """Handle common HF instruction schemas (alpaca, messages, prompt/response, input/output)."""
    cat = row.get("category")
    category = str(cat).strip() if cat is not None and str(cat).strip() else None

    if "messages" in row and isinstance(row["messages"], list):
        user_msg = next((m.get("content", "") for m in row["messages"] if m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in row["messages"] if m.get("role") == "assistant"), "")
        if user_msg and asst_msg:
            return str(user_msg), str(asst_msg), category

    if "instruction" in row and "output" in row:
        inp = str(row.get("input", "") or "").strip()
        instr = str(row["instruction"] or "").strip()
        user_text = f"{instr}\n\n{inp}" if inp else instr
        out_text = str(row["output"] or "").strip()
        if user_text and out_text:
            return user_text, out_text, category

    if "prompt" in row and "response" in row:
        u, a = str(row["prompt"] or "").strip(), str(row["response"] or "").strip()
        if u and a:
            return u, a, category

    if "question" in row and "answer" in row:
        u, a = str(row["question"] or "").strip(), str(row["answer"] or "").strip()
        if u and a:
            return u, a, category

    if "input" in row and "output" in row:
        u, a = str(row["input"] or "").strip(), str(row["output"] or "").strip()
        if u and a:
            return u, a, category

    return None


def collect_sft_pairs(
    dataset_id: str,
    lang: str,
    max_samples: int,
    tokenizer,
    max_tokens: int = 1024,
    split: str = "train",
    config: str | None = None,
    min_chars: int = 5,
    min_urdu_ratio: float = 0.50,
    seed: int = SEED,
) -> tuple[list[dict], dict]:
    """Load full dataset, shuffle deterministically, clean, filter, and tokenize."""
    print(f"\nLoading {lang.upper()} SFT dataset: {dataset_id} (split={split})")
    if config:
        ds = load_dataset(dataset_id, name=config, split=split)
    else:
        ds = load_dataset(dataset_id, split=split)

    total_raw = len(ds)
    ds = ds.shuffle(seed=seed)
    norm_fn = normalize_urdu if lang == "ur" else normalize_english

    stats = {
        "dataset_id": dataset_id,
        "config": config,
        "lang": lang,
        "raw_rows_available": total_raw,
        "target_samples": max_samples,
        "kept_samples": 0,
        "dropped_invalid_schema": 0,
        "dropped_too_short": 0,
        "dropped_low_urdu": 0,
        "dropped_duplicate": 0,
        "dropped_too_long": 0,
        "total_tokens": 0,
        "categories": Counter(),
    }

    seen: set[str] = set()
    examples: list[dict] = []
    token_counts: list[int] = []

    pbar = tqdm(total=max_samples, unit="ex", desc=f"SFT {lang.upper()}")
    for row in ds:
        pair = extract_instruction_pair(row)
        if not pair:
            stats["dropped_invalid_schema"] += 1
            continue

        raw_u, raw_a, category = pair
        u, a = norm_fn(raw_u), norm_fn(raw_a)
        if len(u) < min_chars or len(a) < min_chars:
            stats["dropped_too_short"] += 1
            continue

        # Keep translation pairs (where one side is English and the other is Urdu)
        if lang == "ur":
            if max(urdu_char_ratio(u), urdu_char_ratio(a)) < min_urdu_ratio:
                stats["dropped_low_urdu"] += 1
                continue

        # Fast char-length pre-check before tokenization to skip mega-outliers
        if len(u) + len(a) + len(SYSTEM_PROMPT_BILINGUAL) > max_tokens * 6:
            stats["dropped_too_long"] += 1
            continue

        h = hashlib.sha256((u + "\n---\n" + a).encode("utf-8")).hexdigest()
        if h in seen:
            stats["dropped_duplicate"] += 1
            continue

        rec = to_chatml(u, a, lang=lang, source=dataset_id, category=category)
        rendered = tokenizer.apply_chat_template(
            rec["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        n_tok = len(tokenizer.encode(rendered, add_special_tokens=False))
        if n_tok > max_tokens:
            stats["dropped_too_long"] += 1
            continue

        seen.add(h)
        rec["n_tokens"] = n_tok
        examples.append(rec)
        token_counts.append(n_tok)
        stats["kept_samples"] += 1
        stats["total_tokens"] += n_tok
        if category:
            stats["categories"][category] += 1
        pbar.update(1)

        if len(examples) >= max_samples:
            break
    pbar.close()

    if token_counts:
        token_counts.sort()
        n = len(token_counts)
        stats["avg_tokens"] = round(sum(token_counts) / n, 1)
        stats["p50_tokens"] = token_counts[int(0.50 * (n - 1))]
        stats["p95_tokens"] = token_counts[int(0.95 * (n - 1))]
        stats["max_tokens_actual"] = token_counts[-1]
    stats["categories"] = dict(stats["categories"].most_common())
    return examples, stats


def print_spot_checks(rows: list[dict], lang: str, count: int = 3, seed: int = SEED) -> None:
    subset = [r for r in rows if r["lang"] == lang]
    if not subset:
        return
    rng = random.Random(seed)
    picks = rng.sample(subset, min(count, len(subset)))
    print(f"\n=== Spot-Check Samples ({lang.upper()}, n={len(picks)}) ===")
    for i, r in enumerate(picks, 1):
        u = r["messages"][1]["content"].replace("\n", " ")
        a = r["messages"][2]["content"].replace("\n", " ")
        cat = r.get("category", "-")
        print(f"[{i}] category={cat} | n_tokens={r.get('n_tokens')}")
        print(f"    USER: {u[:220]}{'...' if len(u) > 220 else ''}")
        print(f"    ASST: {a[:220]}{'...' if len(a) > 220 else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced bilingual ChatML SFT dataset.")
    parser.add_argument("--ur-dataset", type=str, default=DEFAULT_UR_SFT)
    parser.add_argument("--ur-config", type=str, default=None)
    parser.add_argument("--en-dataset", type=str, default=DEFAULT_EN_SFT)
    parser.add_argument("--en-config", type=str, default=None)
    parser.add_argument("--ur-samples", type=int, default=15_000)
    parser.add_argument("--en-samples", type=int, default=15_000)
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max ChatML tokens per example")
    parser.add_argument("--min-urdu-ratio", type=float, default=0.50)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--tokenizer-id", type=str, default=INSTRUCT_BASELINE_ID)
    parser.add_argument("--out-dir", type=Path, default=LOCAL_QALAM_DATA_DIR / "sft")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"Loading ChatML tokenizer: {args.tokenizer_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id, trust_remote_code=False)

    ur_data, ur_stats = collect_sft_pairs(
        args.ur_dataset,
        lang="ur",
        max_samples=args.ur_samples,
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
        config=args.ur_config,
        min_urdu_ratio=args.min_urdu_ratio,
        seed=args.seed,
    )
    en_data, en_stats = collect_sft_pairs(
        args.en_dataset,
        lang="en",
        max_samples=args.en_samples,
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
        config=args.en_config,
        seed=args.seed,
    )

    combined = ur_data + en_data
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    n_val = max(1, int(round(len(combined) * args.val_ratio)))
    val_rows = combined[:n_val]
    train_rows = combined[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_stats = {}
    for fname, rows in [("sft_train.jsonl", train_rows), ("sft_val.jsonl", val_rows)]:
        out_path = args.out_dir / fname
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ur_cnt = sum(1 for r in rows if r["lang"] == "ur")
        en_cnt = sum(1 for r in rows if r["lang"] == "en")
        tot_tok = sum(int(r.get("n_tokens", 0)) for r in rows)
        split_stats[fname] = {
            "rows": len(rows),
            "ur_rows": ur_cnt,
            "en_rows": en_cnt,
            "total_tokens": tot_tok,
            "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(out_path),
        }
        print(f"Wrote {out_path} ({len(rows):,} rows | UR={ur_cnt:,}, EN={en_cnt:,} | {split_stats[fname]['file_size_mb']} MB)")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_model_id": args.tokenizer_id,
        "system_prompt": SYSTEM_PROMPT_BILINGUAL,
        "max_tokens": args.max_tokens,
        "min_urdu_ratio": args.min_urdu_ratio,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "sources": {
            "urdu": ur_stats,
            "english": en_stats,
        },
        "splits": split_stats,
    }
    manifest_path = args.out_dir / "sft_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved manifest to {manifest_path}")

    print_spot_checks(train_rows, "ur", count=3, seed=args.seed)
    print_spot_checks(train_rows, "en", count=3, seed=args.seed)


if __name__ == "__main__":
    main()
