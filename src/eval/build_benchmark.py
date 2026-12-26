"""Build the Stage 4 benchmark from pinned local sources or --download."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/eval"
CACHE = ROOT / "stage4/datasets"
SEED = 42
SIZES = dict(qa=40, reading=40, summarization=40, translation=40, logic=20,
             math=20, instruction=30, uncertainty=20, critique=10, creative=10,
             language=20, culture=10)
METRICS = dict(reading="choice", math="numeric", summarization="rougeL",
               translation="chrF", uncertainty="premise_or_uncertainty",
               language="script", instruction="constraints")
SOURCES = json.loads((DATA / "sources.json").read_text())


def fetch(download):
    for name, spec in SOURCES.items():
        path = CACHE / name
        if download and not path.exists():
            from huggingface_hub import hf_hub_download
            from shutil import copyfile

            CACHE.mkdir(parents=True, exist_ok=True)
            file = hf_hub_download(spec["dataset"], spec["path"], repo_type="dataset",
                                   revision=spec["revision"], token=os.getenv("HF_TOKEN"))
            copyfile(file, path)
        if not path.exists():
            raise FileNotFoundError(f"{name} missing. Accept FLORES+ terms and use --download")
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Source mismatch: {name}")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def item(category, index, code, level, prompt, reference, source, source_id,
         topic, *, pair=None, value=None, url=None):
    lang = "en" if code == "en" else "ur"
    target = lang if category != "translation" else {"en": "ur", "ur": "en"}[lang]
    script = "Arab" if code == "ur" else "Latn"
    return dict(id=f"{category}_{code}_{index:03}", category=category, subcategory=topic,
                benchmark="primary" if category in ("qa", "reading", "summarization", "translation")
                else "extended", pair_id=pair, difficulty=level, lang=lang, script=script,
                expected_lang=target, expected_script=script if target == lang
                else ("Arab" if target == "ur" else "Latn"), prompt=prompt, reference=reference,
                expected_value=value, evaluation_method=METRICS.get(category, "rubric"),
                source=source, source_id=source_id, url=url)


def originals():
    counts = Counter()
    with (DATA / "original_pairs.psv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="|"):
            cat = r["category"]
            counts[cat] += 1
            i = counts[cat]
            key = f"{cat}_{i:02}"
            # These language-specific adaptations are not equivalent translations.
            pair = None if key in {"uncertainty_07", "language_04", "language_08",
                                   "culture_02", "culture_04"} else key
            for lang, text in [("en", r["english"]), ("ur", r["urdu"])]:
                if lang == "ur" and not re.search("[ء-ی]", text):
                    lang = "roman"
                    text += " Jawab Roman Urdu mein dein."
                yield item(cat, i, lang, r["level"], text, r["reference"], "original",
                           key, r["topic"], pair=pair,
                           value=int(r["reference"]) if cat == "math" else None)


def tier(i, easy, medium):
    return "easy" if i <= easy else "medium" if i <= easy + medium else "hard"


def reading():
    def keyed(name):
        return {(r["link"], r["question_number"]): r for r in read(CACHE / name)}
    groups = {code: keyed(name + ".jsonl") for code, name in
              [("en", "eng_Latn"), ("ur", "urd_Arab"), ("roman", "urd_Latn")]}
    keys = sorted(set.intersection(*(set(g) for g in groups.values())))
    random.Random(SEED).shuffle(keys)
    chosen = {}
    for k in keys:
        if len({g[k]["correct_answer_num"] for g in groups.values()}) == 1:
            chosen.setdefault(k[0], k)
        if len(chosen) == 20:
            break
    lead = {"en": "Read the passage. Give the correct option number and explain in one sentence.",
            "ur": "عبارت پڑھ کر درست جواب کا نمبر لکھیں اور ایک جملے میں وجہ بتائیں۔",
            "roman": "Ibarat parh kar sahi jawab ka number likhein aur aik jumlay mein Roman Urdu mein wajah batayein."}
    for i, k in enumerate(sorted(chosen.values(), key=lambda k: len(groups["en"][k]["flores_passage"])), 1):
        for code in ["en", "roman" if i in (2, 7, 11, 15, 19) else "ur"]:
            r = groups[code][k]
            options = [f"{n}. {r['mc_answer'+str(n)]}" for n in range(1, 5)]
            answer = int(r["correct_answer_num"])
            text = "\n".join([lead[code], r["flores_passage"], r["question"], *options])
            yield item("reading", i, code, tier(i, 5, 10), text, options[answer-1],
                       "facebook/belebele", f"{r['dialect']}:{k[0]}#{k[1]}", "passage_mcq",
                       pair=f"reading_{i}", value=answer, url=k[0])


def summaries():
    for code, name, lead in [
        ("en", "english", "Summarize the main news in one sentence using only the article."),
        ("ur", "urdu", "صرف خبر میں دی گئی معلومات سے مرکزی بات کا ایک جملے میں خلاصہ لکھیں۔")]:
        rows = pq.read_table(CACHE / (name + ".parquet")).to_pylist()
        pool = [r for r in rows if 100 <= len(r["text"].split()) <= 230
                and 10 <= len(r["summary"].split()) <= 45 and "http" not in r["text"]
                and r["summary"] not in r["text"] and r["id"] != "world-38866142"]
        # Retain the seeded sample order while replacing articles with verbatim
        # 12-word matches in Assignment 1 train.txt with the next eligible rows.
        candidates = random.Random(SEED).sample(pool, 36)
        exclude = {"120927_bds_blast_killed_psw_zs", "world-37602460",
                   "031021_kosovowarcrimes_ua", "151104_sudan_plane_crash_zz",
                   "regional-40608006"}
        sample = [r for r in candidates if r["id"] not in exclude][:20]
        for i, r in enumerate(sorted(sample, key=lambda r: len(r["text"].split())), 1):
            yield item("summarization", i, code, tier(i, 5, 11), lead + "\n" + r["title"] + "\n" + r["text"],
                       r["summary"], "csebuetnlp/xlsum", name + ":" + r["id"],
                       "news", url=r["url"])


def translation(exclude):
    def records(name):
        return {r["id"]: r for r in read(CACHE / f"flores_{name}.jsonl")}
    en, ur = records("eng_Latn"), records("urd_Arab")
    # Reviewed devtest IDs. Retain verbatim pairs, excluding mistranslated or
    # malformed candidates (e.g. 387 changes Rome to Greece, 264 drops rental).
    selected = (
        85, 185, 229, 231, 251, 301, 334, 345, 350, 381,
        428, 460, 515, 520, 531, 554, 566, 571, 574, 628,
        632, 636, 667, 679, 707, 731, 732, 740, 760, 772,
        781, 826, 830, 852, 902, 907, 909, 928, 949, 1007,
    )
    urls = {en[k]["url"] for k in selected}
    if (len(urls) != 40 or urls & exclude or
            any(en[k]["url"] != ur[k]["url"] for k in selected)):
        raise ValueError("Translation sources overlap or are misaligned")
    for i, k in enumerate(sorted(selected, key=lambda k: len(en[k]["text"].split())), 1):
        if i % 2:
            code, src, dst, lead = "en", en, ur, "Translate into natural Urdu."
        else:
            code, src, dst, lead = "ur", ur, en, "اس عبارت کا روان انگریزی میں ترجمہ کریں۔"
        yield item("translation", i, code, tier(i, 11, 20), lead + "\n" + src[k]["text"],
                   dst[k]["text"], "openlanguagedata/flores_plus", f"devtest:{k}",
                   "en_ur" if code == "en" else "ur_en", url=en[k]["url"])


def validate(rows):
    dev = read(DATA / "development.jsonl") + read(DATA / "bilingual_prompts_template.jsonl")
    for field in ("id", "prompt"):
        values = {r[field].strip().casefold() for r in rows}
        if len(values) != 300 or values.intersection(r[field].strip().casefold() for r in dev):
            raise ValueError(f"Duplicate or development overlap: {field}")
    counts = Counter((r["category"], r["lang"]) for r in rows)
    if counts != {(cat, lang): n // 2 for cat, n in SIZES.items() for lang in ("en", "ur")}:
        raise ValueError(counts)
    for field, expected in [("difficulty", dict(easy=75, medium=150, hard=75)),
                            ("script", dict(Arab=120, Latn=180))]:
        actual = Counter(r[field] for r in rows)
        if actual != expected:
            raise ValueError(actual)
    for r in rows:
        if not r["reference"].strip() or not r["prompt"].strip():
            raise ValueError(r["id"])
    for key in {r["pair_id"] for r in rows} - {None}:
        pair = [r for r in rows if r["pair_id"] == key]
        if len(pair) != 2 or {r["lang"] for r in pair} != {"en", "ur"}:
            raise ValueError(key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--update-manifest", action="store_true",
                        help="Explicitly replace the reviewed benchmark fingerprint")
    load_dotenv()
    args = parser.parse_args()
    fetch(args.download)
    passages = list(reading())
    rows = [*originals(), *passages, *summaries(), *translation({r["url"] for r in passages})]
    validate(rows)
    def encode(subset):
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset).encode("utf-8")

    payload = encode(rows)
    manifest = dict(seed=SEED, categories=SIZES, sources=Counter(r["source"] for r in rows),
                    languages=Counter(r["lang"] + "_" + r["script"] for r in rows),
                    difficulty=Counter(r["difficulty"] for r in rows),
                    sha256=hashlib.sha256(payload).hexdigest())
    lock = DATA / "benchmark_manifest.json"
    if args.update_manifest:
        lock.write_text(json.dumps(manifest, indent=2) + "\n")
    elif json.loads(lock.read_text()) != manifest:
        raise ValueError("Rebuilt benchmark differs from reviewed manifest. Check source changes.")
    folder = DATA / "benchmark"
    folder.mkdir(exist_ok=True)
    for cat in SIZES:
        (folder / f"{cat}.jsonl").write_bytes(encode(r for r in rows if r["category"] == cat))
    (DATA / "bilingual_prompts.jsonl").write_bytes(payload)
    print(manifest)


if __name__ == "__main__":
    main()
