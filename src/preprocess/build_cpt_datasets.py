"""
Stage 1 CPT dataset builder for Qalam-0.5B.

Produces clean, leak-free, EXACT Qwen2.5-token-counted datasets ready for Stage 2 (CPT):
  1. Held-out validation & test sets (never seen in training):
       - val_ur.jsonl   (from A1 processed/val.txt)
       - val_en.jsonl   (from FineWeb-Edu, strictly disjoint from EN train pool)
       - test_ur.jsonl  (from A1 processed/test.txt)
  2. Reusable clean training pools:
       - pool_ur_train.jsonl  (default: 50M exact Qwen2.5 Urdu tokens)
       - pool_en_train.jsonl  (default: 25M exact Qwen2.5 English tokens)
  3. Experiment 1 ratio ablations (fixed 15M total tokens each):
       - exp1_ur100_en0_15m.jsonl
       - exp1_ur75_en25_15m.jsonl
       - exp1_ur50_en50_15m.jsonl
  4. Main CPT corpus (default: 50M total tokens, 75% UR / 25% EN):
       - cpt_main_ur75_en25_50m.jsonl
  5. Complete dataset_manifest.json with exact doc counts, tokens, bytes, SHA-256,
     cleaning stats, and ratios (copy directly into the Technical Report!).

Note: We count tokens with Qwen/Qwen2.5-0.5B's own tokenizer (+1 EOS token per doc).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from configs.project_config import (
    A1_DOC_DELIMITER,
    BASE_MODEL_ID,
    EN_DATASET_CONFIG,
    EN_DATASET_NAME,
    EN_DATASET_SPLIT,
    EN_TRAIN_POOL_TOKENS,
    EXP1_RATIOS,
    EXP1_TOTAL_TOKENS,
    LOCAL_A1_PROCESSED_DIR,
    LOCAL_QALAM_DATA_DIR,
    MAIN_CPT_EN_RATIO,
    MAIN_CPT_NAME,
    MAIN_CPT_TOTAL_TOKENS,
    MAIN_CPT_UR_RATIO,
    SEED,
    TEST_UR_TOKENS,
    UR_TRAIN_POOL_TOKENS,
    VAL_EN_TOKENS,
    VAL_UR_TOKENS,
)
from src.preprocess.audit_urdu_corpus import iter_documents
from src.preprocess.normalize import (
    is_wiki_city_stub,
    normalize_english,
    normalize_urdu,
    urdu_char_ratio,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_urdu_jsonl(
    src_path: Path,
    out_path: Path,
    tokenizer,
    target_tokens: int,
    min_chars: int = 150,
    max_tokens: int = 8192,
    min_urdu_ratio: float = 0.60,
    drop_city_stubs: bool = True,
    source_label: str = "a1_urdu",
) -> dict:
    """Stream, clean, deduplicate, and save Urdu docs up to target_tokens."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()

    stats = {
        "file": out_path.name,
        "lang": "ur",
        "source": f"{source_label} ({src_path.name})",
        "target_tokens": target_tokens,
        "docs_written": 0,
        "total_tokens": 0,
        "total_words": 0,
        "total_bytes_text": 0,
        "dropped_short": 0,
        "dropped_too_long": 0,
        "dropped_low_urdu": 0,
        "dropped_city_stub": 0,
        "dropped_duplicate": 0,
    }

    pbar = tqdm(total=target_tokens, unit="tok", desc=f"UR -> {out_path.name}")
    with out_path.open("w", encoding="utf-8") as fout:
        for raw_doc in iter_documents(src_path, delimiter=A1_DOC_DELIMITER):
            doc = normalize_urdu(raw_doc)
            if len(doc) < min_chars:
                stats["dropped_short"] += 1
                continue
            if len(doc) > max_tokens * 6:
                stats["dropped_too_long"] += 1
                continue
            if drop_city_stubs and is_wiki_city_stub(doc):
                stats["dropped_city_stub"] += 1
                continue
            if urdu_char_ratio(doc) < min_urdu_ratio:
                stats["dropped_low_urdu"] += 1
                continue

            raw_bytes = doc.encode("utf-8")
            h = hashlib.sha256(raw_bytes).hexdigest()
            if h in seen_hashes:
                stats["dropped_duplicate"] += 1
                continue

            n_tokens = len(tokenizer.encode(doc, add_special_tokens=False)) + 1  # +1 EOS
            if n_tokens > max_tokens:
                stats["dropped_too_long"] += 1
                continue
            seen_hashes.add(h)
            record = {
                "text": doc,
                "lang": "ur",
                "n_tokens": n_tokens,
                "source": source_label,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            stats["docs_written"] += 1
            stats["total_tokens"] += n_tokens
            stats["total_words"] += len(doc.split())
            stats["total_bytes_text"] += len(raw_bytes)
            pbar.update(n_tokens)

            if stats["total_tokens"] >= target_tokens:
                break
    pbar.close()

    stats["file_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
    stats["sha256"] = sha256_file(out_path)
    return stats


def collect_english_splits(
    val_out_path: Path,
    train_out_path: Path,
    tokenizer,
    val_target_tokens: int,
    train_target_tokens: int,
    dataset_name: str = EN_DATASET_NAME,
    dataset_config: str = EN_DATASET_CONFIG,
    split: str = EN_DATASET_SPLIT,
    min_chars: int = 200,
    max_tokens: int = 8192,
) -> tuple[dict, dict]:
    """
    Stream FineWeb-Edu once and write strictly disjoint val_en.jsonl (first)
    and pool_en_train.jsonl (after val is full). Zero train/val leakage!
    """
    val_out_path.parent.mkdir(parents=True, exist_ok=True)
    train_out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nStreaming English replay dataset: {dataset_name} ({dataset_config}, split={split})")
    ds = load_dataset(dataset_name, name=dataset_config, split=split, streaming=True)

    seen_hashes: set[str] = set()

    def _init_stats(path: Path, target: int) -> dict:
        return {
            "file": path.name,
            "lang": "en",
            "source": f"{dataset_name}/{dataset_config}",
            "target_tokens": target,
            "docs_written": 0,
            "total_tokens": 0,
            "total_words": 0,
            "total_bytes_text": 0,
            "dropped_short": 0,
            "dropped_too_long": 0,
            "dropped_duplicate": 0,
        }

    val_stats = _init_stats(val_out_path, val_target_tokens)
    train_stats = _init_stats(train_out_path, train_target_tokens)

    mode = "val"
    pbar = tqdm(total=val_target_tokens, unit="tok", desc=f"EN -> {val_out_path.name}")

    with val_out_path.open("w", encoding="utf-8") as f_val, train_out_path.open("w", encoding="utf-8") as f_train:
        for row in ds:
            raw_text = row.get("text", "")
            doc = normalize_english(raw_text)
            if len(doc) < min_chars:
                (val_stats if mode == "val" else train_stats)["dropped_short"] += 1
                continue
            if len(doc) > max_tokens * 6:
                (val_stats if mode == "val" else train_stats)["dropped_too_long"] += 1
                continue

            raw_bytes = doc.encode("utf-8")
            h = hashlib.sha256(raw_bytes).hexdigest()
            if h in seen_hashes:
                (val_stats if mode == "val" else train_stats)["dropped_duplicate"] += 1
                continue

            n_tokens = len(tokenizer.encode(doc, add_special_tokens=False)) + 1  # +1 EOS
            if n_tokens > max_tokens:
                (val_stats if mode == "val" else train_stats)["dropped_too_long"] += 1
                continue
            seen_hashes.add(h)
            record = {
                "text": doc,
                "lang": "en",
                "n_tokens": n_tokens,
                "source": "fineweb_edu",
            }
            line = json.dumps(record, ensure_ascii=False) + "\n"

            if mode == "val":
                f_val.write(line)
                val_stats["docs_written"] += 1
                val_stats["total_tokens"] += n_tokens
                val_stats["total_words"] += len(doc.split())
                val_stats["total_bytes_text"] += len(raw_bytes)
                pbar.update(n_tokens)
                if val_stats["total_tokens"] >= val_target_tokens:
                    pbar.close()
                    mode = "train"
                    pbar = tqdm(total=train_target_tokens, unit="tok", desc=f"EN -> {train_out_path.name}")
            else:
                f_train.write(line)
                train_stats["docs_written"] += 1
                train_stats["total_tokens"] += n_tokens
                train_stats["total_words"] += len(doc.split())
                train_stats["total_bytes_text"] += len(raw_bytes)
                pbar.update(n_tokens)
                if train_stats["total_tokens"] >= train_target_tokens:
                    break

    pbar.close()
    for path, s in [(val_out_path, val_stats), (train_out_path, train_stats)]:
        s["file_size_mb"] = round(path.stat().st_size / (1024 * 1024), 2)
        s["sha256"] = sha256_file(path)
    return val_stats, train_stats


def _take_tokens_from_jsonl(path: Path, target_tokens: int) -> list[dict]:
    """Read docs sequentially from a pool JSONL until reaching target_tokens."""
    if target_tokens <= 0:
        return []
    docs = []
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            docs.append(rec)
            total += int(rec["n_tokens"])
            if total >= target_tokens:
                break
    return docs


def build_mix_file(
    ur_pool_path: Path,
    en_pool_path: Path,
    out_path: Path,
    total_tokens: int,
    ur_ratio: float,
    en_ratio: float,
    seed: int = SEED,
) -> dict:
    """Create a shuffled bilingual CPT JSONL mixed by exact Qwen2.5 token budget."""
    assert abs((ur_ratio + en_ratio) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    target_ur = int(round(total_tokens * ur_ratio))
    target_en = int(round(total_tokens * en_ratio))

    ur_docs = _take_tokens_from_jsonl(ur_pool_path, target_ur)
    en_docs = _take_tokens_from_jsonl(en_pool_path, target_en)

    ur_tokens = sum(int(d["n_tokens"]) for d in ur_docs)
    en_tokens = sum(int(d["n_tokens"]) for d in en_docs)
    combined = ur_docs + en_docs

    rng = random.Random(seed)
    rng.shuffle(combined)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for rec in combined:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    actual_total = ur_tokens + en_tokens
    return {
        "file": out_path.name,
        "target_total_tokens": total_tokens,
        "target_ur_ratio": ur_ratio,
        "target_en_ratio": en_ratio,
        "actual_total_tokens": actual_total,
        "ur_docs": len(ur_docs),
        "en_docs": len(en_docs),
        "ur_tokens": ur_tokens,
        "en_tokens": en_tokens,
        "actual_ur_pct": round(100.0 * ur_tokens / actual_total, 2) if actual_total else 0.0,
        "actual_en_pct": round(100.0 * en_tokens / actual_total, 2) if actual_total else 0.0,
        "seed": seed,
        "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1 CPT datasets for Qalam-0.5B.")
    parser.add_argument("--a1-dir", type=Path, default=LOCAL_A1_PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=LOCAL_QALAM_DATA_DIR / "cpt")
    parser.add_argument("--model-id", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--en-dataset", type=str, default=EN_DATASET_NAME)
    parser.add_argument("--en-config", type=str, default=EN_DATASET_CONFIG)
    parser.add_argument("--ur-pool-tokens", type=int, default=UR_TRAIN_POOL_TOKENS)
    parser.add_argument("--en-pool-tokens", type=int, default=EN_TRAIN_POOL_TOKENS)
    parser.add_argument("--val-ur-tokens", type=int, default=VAL_UR_TOKENS)
    parser.add_argument("--val-en-tokens", type=int, default=VAL_EN_TOKENS)
    parser.add_argument("--test-ur-tokens", type=int, default=TEST_UR_TOKENS)
    parser.add_argument("--min-ur-chars", type=int, default=150)
    parser.add_argument("--min-en-chars", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=8192, help="Drop outlier docs exceeding this token count")
    parser.add_argument("--keep-city-stubs", action="store_true", help="Do not drop Urdu Wiki city stubs")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)

    drop_stubs = not args.keep_city_stubs

    # 1. Urdu validation, test, and reusable train pool
    val_ur_stats = collect_urdu_jsonl(
        args.a1_dir / "val.txt",
        args.out_dir / "val_ur.jsonl",
        tokenizer,
        target_tokens=args.val_ur_tokens,
        min_chars=args.min_ur_chars,
        max_tokens=args.max_tokens,
        drop_city_stubs=drop_stubs,
        source_label="a1_urdu_val",
    )
    test_ur_stats = collect_urdu_jsonl(
        args.a1_dir / "test.txt",
        args.out_dir / "test_ur.jsonl",
        tokenizer,
        target_tokens=args.test_ur_tokens,
        min_chars=args.min_ur_chars,
        max_tokens=args.max_tokens,
        drop_city_stubs=drop_stubs,
        source_label="a1_urdu_test",
    )
    pool_ur_stats = collect_urdu_jsonl(
        args.a1_dir / "train.txt",
        args.out_dir / "pool_ur_train.jsonl",
        tokenizer,
        target_tokens=args.ur_pool_tokens,
        min_chars=args.min_ur_chars,
        max_tokens=args.max_tokens,
        drop_city_stubs=drop_stubs,
        source_label="a1_urdu_train",
    )

    # 2. English validation (strictly disjoint) + reusable train pool
    val_en_stats, pool_en_stats = collect_english_splits(
        args.out_dir / "val_en.jsonl",
        args.out_dir / "pool_en_train.jsonl",
        tokenizer,
        val_target_tokens=args.val_en_tokens,
        train_target_tokens=args.en_pool_tokens,
        dataset_name=args.en_dataset,
        dataset_config=args.en_config,
        min_chars=args.min_en_chars,
        max_tokens=args.max_tokens,
    )

    # 3. Build Experiment 1 mixes & Main CPT mix
    print("\nBuilding mixed CPT JSONL files (exact Qwen2.5 token ratios)...")
    mixes = {}
    for mix_name, ur_r, en_r in EXP1_RATIOS:
        if int(round(EXP1_TOTAL_TOKENS * ur_r)) <= pool_ur_stats["total_tokens"] and int(
            round(EXP1_TOTAL_TOKENS * en_r)
        ) <= pool_en_stats["total_tokens"]:
            m = build_mix_file(
                args.out_dir / "pool_ur_train.jsonl",
                args.out_dir / "pool_en_train.jsonl",
                args.out_dir / f"{mix_name}.jsonl",
                total_tokens=EXP1_TOTAL_TOKENS,
                ur_ratio=ur_r,
                en_ratio=en_r,
                seed=args.seed,
            )
            mixes[mix_name] = m
            print(
                f"  {m['file']}: {m['actual_total_tokens']:,} tokens "
                f"(UR {m['actual_ur_pct']}% / EN {m['actual_en_pct']}%, {m['file_size_mb']} MB)"
            )

    main_mix = build_mix_file(
        args.out_dir / "pool_ur_train.jsonl",
        args.out_dir / "pool_en_train.jsonl",
        args.out_dir / f"{MAIN_CPT_NAME}.jsonl",
        total_tokens=MAIN_CPT_TOTAL_TOKENS,
        ur_ratio=MAIN_CPT_UR_RATIO,
        en_ratio=MAIN_CPT_EN_RATIO,
        seed=args.seed,
    )
    mixes[MAIN_CPT_NAME] = main_mix
    print(
        f"  {main_mix['file']}: {main_mix['actual_total_tokens']:,} tokens "
        f"(UR {main_mix['actual_ur_pct']}% / EN {main_mix['actual_en_pct']}%, {main_mix['file_size_mb']} MB)"
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_model_id": args.model_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "seed": args.seed,
        "cleaning": {
            "min_ur_chars": args.min_ur_chars,
            "min_en_chars": args.min_en_chars,
            "max_tokens": args.max_tokens,
            "drop_city_stubs": drop_stubs,
        },
        "pools_and_eval": {
            "val_ur": val_ur_stats,
            "test_ur": test_ur_stats,
            "val_en": val_en_stats,
            "pool_ur_train": pool_ur_stats,
            "pool_en_train": pool_en_stats,
        },
        "mixes": mixes,
    }

    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
