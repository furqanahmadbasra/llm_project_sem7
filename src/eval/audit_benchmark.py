"""Check the generated evaluation set against the exact Stage 2/3 training files."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from src.eval.build_benchmark import DATA, ROOT, read, validate

WIDTH = 12
FOLD = str.maketrans("كي٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "کی01234567890123456789")
MARKS = re.compile(r"[\u0640\u064b-\u065f\u0670\u200c\u200d]")
WORDS = re.compile(r"[^\W_]+")


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().translate(FOLD)
    return WORDS.findall(MARKS.sub("", text))


def probes(row):
    lines = row["prompt"].splitlines()
    category = row["category"]
    if category == "reading":
        yield "passage", lines[1]
        yield "question", lines[2]
    elif category == "summarization":
        yield "article", " ".join(lines[2:])
        yield "summary", row["reference"]
    elif category == "translation":
        yield "source", " ".join(lines[1:])
        yield "target", row["reference"]
    else:
        yield "question", row["prompt"].removesuffix(" Jawab Roman Urdu mein dein.")


def index_rows(rows):
    index = defaultdict(set)
    for row in rows:
        for field, text in probes(row):
            words = tokens(text)
            width = min(len(words), WIDTH)
            if not width:
                raise ValueError(row["id"])
            for i in range(len(words) - width + 1):
                index[tuple(words[i:i + width])].add((row["id"], field))
    return index


def scan(index, documents):
    lengths = defaultdict(set)
    for key in index:
        lengths[key[0]].add(len(key))
    matches = {}
    for line, field, text in documents:
        words = tokens(text)
        for i, word in enumerate(words):
            for width in lengths.get(word, ()):
                if i + width > len(words):
                    continue
                for rid, part in index.get(tuple(words[i:i+width]), ()):
                    matches.setdefault((rid, part), dict(id=rid, part=part, line=line,
                                                         training_field=field, words=width))
    return sorted(matches.values(), key=lambda m: (m["id"], m["part"]))


def training_files():
    metrics = ROOT / "outputs/metrics"
    cpt = json.loads((metrics / "dataset_manifest.json").read_text())["mixes"]["cpt_main_ur75_en25_50m"]
    sft = json.loads((metrics / "sft_manifest.json").read_text())["splits"]["sft_train.jsonl"]
    return {"cpt/" + cpt["file"]: cpt["sha256"], "sft/sft_train.jsonl": sft["sha256"]}


def documents(path):
    with path.open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            item = json.loads(raw)
            if "messages" in item:
                for message in item["messages"]:
                    if message["role"] in ("user", "assistant"):
                        yield line, message["role"], message["content"]
            else:
                yield line, "text", item["text"]


def audit(folder):
    path = DATA / "bilingual_prompts.jsonl"
    rows = read(path)
    validate(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((DATA / "benchmark_manifest.json").read_text())
    if digest != manifest["sha256"]:
        raise ValueError("Unexpected benchmark hash")
    index = index_rows(rows)
    dev = read(DATA / "development.jsonl") + read(DATA / "bilingual_prompts_template.jsonl")
    results = {"development": scan(index, ((i, "prompt", r["prompt"]) for i, r in enumerate(dev, 1)))}
    missing = []
    for name, expected in training_files().items():
        file = folder / name
        if not file.is_file():
            missing.append(name)
            continue
        digest_train = hashlib.sha256()
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest_train.update(chunk)
        if digest_train.hexdigest() != expected:
            raise ValueError(f"Training file differs from Stage 1 manifest: {file}")
        results[name] = scan(index, documents(file))
    return dict(benchmark_sha256=digest, window=WIDTH, missing=missing, matches=results,
                passed=not missing and not any(results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "qalam_data")
    parser.add_argument("--out", type=Path, default=ROOT / "stage4/results/overlap.json")
    args = parser.parse_args()
    report = audit(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if not report["passed"]:
        raise SystemExit("Incomplete audit or candidate overlaps. Review the report before scoring.")


if __name__ == "__main__":
    main()
