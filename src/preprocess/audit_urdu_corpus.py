"""
Audit the Assignment 1 processed Urdu corpus (train.txt, val.txt, test.txt)
using Qwen/Qwen2.5-0.5B's tokenizer.

Streams documents without loading the entire 1.91 GB train file into RAM.
Reports:
- Total docs & bytes (full scan for val/test; configurable sample limit for train)
- Residual HTML tags, replacement chars (U+FFFD), control chars, Arabic Yeh/Kaf/Heh
- Short documents (<150 chars) & Wikipedia city-stub prevalence
- Exact Qwen2.5 tokens/doc, tokens/word, and tokens/MiB (needed to budget CPT mixes!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterator

from transformers import AutoTokenizer

from configs.project_config import (
    A1_DOC_DELIMITER,
    BASE_MODEL_ID,
    LOCAL_A1_PROCESSED_DIR,
)
from src.preprocess.normalize import RE_CONTROL_CHARS, RE_HTML_TAG, is_wiki_city_stub, urdu_char_ratio

RE_ARABIC_VARIANTS = re.compile(r"[\u064A\u0649\u0643\u0647\u0640]")


def iter_documents(file_path: Path, delimiter: str = A1_DOC_DELIMITER) -> Iterator[str]:
    """Stream documents split by delimiter from a large UTF-8 text file."""
    buf = []
    with file_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if delimiter in line:
                parts = line.split(delimiter)
                buf.append(parts[0])
                doc = "".join(buf).strip()
                if doc:
                    yield doc
                for mid in parts[1:-1]:
                    m = mid.strip()
                    if m:
                        yield m
                buf = [parts[-1]]
            else:
                buf.append(line)
    tail = "".join(buf).strip()
    if tail:
        yield tail


def audit_split(
    file_path: Path,
    tokenizer,
    max_docs: int | None = None,
    tok_sample_docs: int = 5000,
) -> dict:
    """Audit one split file for quality, noise, duplicates, and Qwen2.5 token efficiency."""
    stats = {
        "file": str(file_path),
        "file_size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
        "docs_scanned": 0,
        "bytes_scanned": 0,
        "chars_scanned": 0,
        "words_scanned": 0,
        "html_tag_docs": 0,
        "replacement_char_docs": 0,
        "control_char_docs": 0,
        "arabic_variant_docs": 0,
        "short_docs_lt_150": 0,
        "wiki_city_stub_docs": 0,
        "low_urdu_lt_060_docs": 0,
        "duplicate_docs_in_scan": 0,
        "sample_docs_tokenized": 0,
        "sample_tokens": 0,
        "sample_words": 0,
        "sample_bytes": 0,
    }
    seen_hashes = set()
    doc_lens = []

    for doc in iter_documents(file_path):
        stats["docs_scanned"] += 1
        raw_bytes = doc.encode("utf-8")
        stats["bytes_scanned"] += len(raw_bytes)
        stats["chars_scanned"] += len(doc)
        words = doc.split()
        stats["words_scanned"] += len(words)
        doc_lens.append(len(doc))

        if "<" in doc and RE_HTML_TAG.search(doc):
            stats["html_tag_docs"] += 1
        if "\uFFFD" in doc:
            stats["replacement_char_docs"] += 1
        if RE_CONTROL_CHARS.search(doc):
            stats["control_char_docs"] += 1
        if RE_ARABIC_VARIANTS.search(doc):
            stats["arabic_variant_docs"] += 1
        if len(doc) < 150:
            stats["short_docs_lt_150"] += 1
        if is_wiki_city_stub(doc):
            stats["wiki_city_stub_docs"] += 1
        if urdu_char_ratio(doc) < 0.60:
            stats["low_urdu_lt_060_docs"] += 1

        h = hashlib.sha256(raw_bytes).hexdigest()
        if h in seen_hashes:
            stats["duplicate_docs_in_scan"] += 1
        else:
            seen_hashes.add(h)

        if stats["sample_docs_tokenized"] < tok_sample_docs:
            ids = tokenizer.encode(doc, add_special_tokens=False)
            stats["sample_docs_tokenized"] += 1
            stats["sample_tokens"] += len(ids)
            stats["sample_words"] += len(words)
            stats["sample_bytes"] += len(raw_bytes)

        if max_docs is not None and stats["docs_scanned"] >= max_docs:
            break

    if doc_lens:
        doc_lens.sort()
        n = len(doc_lens)
        stats["char_len_p10"] = doc_lens[int(0.10 * (n - 1))]
        stats["char_len_p50"] = doc_lens[int(0.50 * (n - 1))]
        stats["char_len_p90"] = doc_lens[int(0.90 * (n - 1))]

    if stats["sample_words"] > 0:
        stats["qwen_tokens_per_word"] = round(stats["sample_tokens"] / stats["sample_words"], 3)
    if stats["sample_bytes"] > 0:
        mb = stats["sample_bytes"] / (1024 * 1024)
        stats["qwen_tokens_per_mb"] = round(stats["sample_tokens"] / mb, 1)
        # Estimate total tokens for full file from sampled bytes ratio
        stats["estimated_full_file_tokens"] = int(stats["file_size_mb"] * stats["qwen_tokens_per_mb"])
    if stats["sample_docs_tokenized"] > 0:
        stats["qwen_tokens_per_doc"] = round(stats["sample_tokens"] / stats["sample_docs_tokenized"], 1)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit A1 Urdu corpus with Qwen2.5 tokenizer.")
    parser.add_argument("--a1-dir", type=Path, default=LOCAL_A1_PROCESSED_DIR)
    parser.add_argument("--model-id", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--train-max-docs", type=int, default=50_000, help="Max docs to scan from train.txt (0 = all)")
    parser.add_argument("--tok-sample-docs", type=int, default=5_000)
    parser.add_argument("--out", type=Path, default=Path("outputs/metrics/urdu_corpus_audit.json"))
    args = parser.parse_args()

    print(f"Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    print(f"  eos_token: {tokenizer.eos_token!r} (id={tokenizer.eos_token_id})")
    print(f"  vocab_size: {len(tokenizer):,}")

    report = {
        "model_id": args.model_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "tokenizer_vocab_size": len(tokenizer),
        "splits": {},
    }

    max_train = None if args.train_max_docs == 0 else args.train_max_docs
    for split, limit in [("train", max_train), ("val", None), ("test", None)]:
        path = args.a1_dir / f"{split}.txt"
        if not path.exists():
            print(f"Warning: {path} not found, skipping.")
            continue
        print(f"\nAuditing {split}.txt ({path})...")
        s = audit_split(path, tokenizer, max_docs=limit, tok_sample_docs=args.tok_sample_docs)
        report["splits"][split] = s
        print(
            f"  docs={s['docs_scanned']:,} | size={s['file_size_mb']} MB | "
            f"html={s['html_tag_docs']} | stub={s['wiki_city_stub_docs']} | "
            f"short<150={s['short_docs_lt_150']} | dupes={s['duplicate_docs_in_scan']} | "
            f"tok/word={s.get('qwen_tokens_per_word')} | tok/MB={s.get('qwen_tokens_per_mb'):,} | "
            f"est_full_tokens={s.get('estimated_full_file_tokens', 0):,}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved audit report to {args.out}")


if __name__ == "__main__":
    main()
