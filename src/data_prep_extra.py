"""Clean first-party niche corpora and merge them into the Chinese training set.

Sources (all downloaded directly from their primary archives):
  - daizhige (道藏 / 医藏 / 诗藏 / 艺藏 / 史藏·地理 / 史藏·志存记录)  markdown
  - CBETA 大正新脩大藏經 (T01-T85)                                  XML
  - Project Gutenberg Chinese books (502 ids, CJK-filtered)         txt

Pipeline: markup removal -> traditional->simplified -> quality filter ->
paragraph dedup -> exact + 64-bit SimHash near dedup -> chunking -> split.

Usage:
    python3 src/data_prep_extra.py                 # build data/clean_extra
    python3 src/data_prep_extra.py --merge         # merge into data/clean_cn
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep_cn import (SEED, NearDedup, cn_ratio, dedup_paragraphs,
                          difficulty, gopher_ok, max_line_repeat, normalize,
                          simhash64, symbol_ratio, to_simplified)

ROOT = "/workspace/fusion1"
RAW = os.path.join(ROOT, "data", "raw_cn")
EXTRA = os.path.join(ROOT, "data", "clean_extra")
CLEAN = os.path.join(ROOT, "data", "clean_cn")

RE_YAML = re.compile(r"^---\s*\n.*?\n---\s*\n", re.S)
RE_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
RE_MD_MARK = re.compile(r"^[#>*\-+=\s]{1,6}", re.M)
RE_XML_TAG = re.compile(r"<[^>]{1,5000}>")
RE_XML_NOTE = re.compile(r"<note\b.*?</note>", re.S)
RE_GUT_HEAD = re.compile(r"\*\*\*\s*START OF.*?\*\*\*", re.S | re.I)
RE_GUT_TAIL = re.compile(r"\*\*\*\s*END OF.*?\*\*\*", re.S | re.I)
RE_SENT = re.compile(r"(?<=[。！？；!?;])")
RE_WS2 = re.compile(r"[ \t\u3000]+")


def chunks(text: str, lo: int = 900, hi: int = 2600):
    """Split into sentence-packed chunks of ~lo..hi chars."""
    buf, n = [], 0
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        for sent in RE_SENT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if n and n + len(sent) > hi:
                yield "\n".join(buf)
                buf, n = [], 0
            # hard-split very long sentences
            while len(sent) > hi:
                yield sent[:hi]
                sent = sent[hi:]
            buf.append(sent)
            n += len(sent)
            if n >= lo:
                yield "\n".join(buf)
                buf, n = [], 0
    if buf:
        yield "\n".join(buf)


def strip_md(text: str) -> str:
    text = RE_YAML.sub("", text)
    text = RE_MD_LINK.sub(r"\1", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = RE_MD_MARK.sub("", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return text


def iter_daizhige():
    for path in glob.glob(os.path.join(RAW, "daizhige", "**", "*.md"), recursive=True):
        rel = os.path.relpath(path, os.path.join(RAW, "daizhige"))
        parts = rel.split(os.sep)
        cat = parts[0]
        sub = parts[1] if len(parts) > 2 else ""
        src = {
            "道藏": "daizhige_daozang", "医藏": "daizhige_med",
            "诗藏": "daizhige_poetry", "艺藏": "daizhige_arts",
        }.get(cat)
        if src is None and cat == "史藏":
            src = "daizhige_geo" if sub == "地理" else "daizhige_notes"
        if src is None:
            continue
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        text = strip_md(text)
        for ch in chunks(text):
            yield ch, src, {"book": os.path.basename(path)[:-3], "cat": cat}


def iter_cbeta():
    for path in glob.glob("/tmp/cb/T/**/*.xml", recursive=True):
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        text = RE_XML_NOTE.sub("", text)
        text = re.sub(r"<(p|lb|l|head|juan)\b[^>]*>", "\n", text)
        text = re.sub(r"</(p|l|head|juan)>", "\n", text)
        text = RE_XML_TAG.sub("", text)
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        for ch in chunks(text):
            yield ch, "cbeta", {"book": os.path.basename(path)[:-4]}


def iter_gutenberg():
    for path in glob.glob(os.path.join(RAW, "gutenberg", "*.txt")):
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        text = RE_GUT_HEAD.sub(" ", text)
        text = RE_GUT_TAIL.sub(" ", text)
        if cn_ratio(text) < 0.25:
            continue
        for ch in chunks(text):
            yield ch, "gutenberg_zh", {"book": os.path.basename(path)[:-4]}


def build(args):
    random.seed(SEED)
    os.makedirs(EXTRA, exist_ok=True)
    seen, near = set(), NearDedup()
    stats = collections.Counter()
    per_docs = collections.Counter()
    per_chars = collections.Counter()
    docs = []
    caps = {"daizhige": args.daizhige_mb, "cbeta": args.cbeta_mb, "gutenberg": args.gutenberg_mb}
    used = collections.Counter()

    for name, fn in (("daizhige", iter_daizhige), ("cbeta", iter_cbeta),
                     ("gutenberg", iter_gutenberg)):
        n_in = n_ok = 0
        cap = caps[name] * 1024 * 1024
        for text, src, meta in fn():
            if used[name] >= cap:
                break
            n_in += 1
            text = normalize(text, src)
            text = to_simplified(text)
            text = RE_WS2.sub(" ", text).strip()
            if len(text) < 300 or cn_ratio(text) < 0.60 or symbol_ratio(text) > 0.10:
                stats["drop_quality"] += 1
                continue
            if max_line_repeat(text) > 0.30:
                stats["drop_repeat"] += 1
                continue
            text = dedup_paragraphs(text)
            if len(text) < 300:
                stats["drop_short"] += 1
                continue
            h = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if h in seen:
                stats["drop_exact"] += 1
                continue
            seen.add(h)
            if near.seen(simhash64(text)):
                stats["drop_near"] += 1
                continue
            n_ok += 1
            b = len(text.encode("utf-8"))
            used[name] += b
            per_docs[src] += 1
            per_chars[src] += len(text)
            docs.append({"text": text, "source": src, "meta": meta,
                         "difficulty": difficulty(text), "chars": len(text)})
        print(f"[load] {name}: read={n_in} kept={n_ok} mb={used[name]/1e6:.1f}", flush=True)

    random.shuffle(docs)
    n = len(docs)
    n_val = max(1, int(n * args.val_ratio))
    n_test = max(1, int(n * args.test_ratio))
    splits = {"test": docs[:n_test], "val": docs[n_test:n_test + n_val],
              "train": docs[n_test + n_val:]}
    for split, rows in splits.items():
        with open(os.path.join(EXTRA, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"text": r["text"], "source": r["source"], **r["meta"]},
                                   ensure_ascii=False) + "\n")
        print(f"[write] {split}: {len(rows):,} docs")

    card = {
        "name": "Fusion-1 niche corpus (first-party)",
        "docs_total": n,
        "chars_total": sum(r["chars"] for r in docs),
        "per_source_docs": dict(per_docs),
        "per_source_chars": dict(per_chars),
        "drop": {k: v for k, v in stats.items() if k.startswith("drop")},
        "sources": ["daizhige.org (data branch)", "cbeta.org T01-T85",
                    "gutenberg.org Chinese"],
    }
    with open(os.path.join(EXTRA, "data_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    print("[extra]", json.dumps({k: card[k] for k in ("docs_total", "chars_total")}, ensure_ascii=False))


def merge(args):
    random.seed(SEED)
    rows = []
    for base in (CLEAN, EXTRA):
        for split in ("train", "val", "test"):
            path = os.path.join(base, f"{split}.jsonl")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    rows.append({"text": o["text"], "source": o["source"]})
    random.shuffle(rows)
    n = len(rows)
    n_val = max(1, int(n * 0.01))
    n_test = max(1, int(n * 0.01))
    backup = CLEAN + "_v1"
    if not os.path.exists(backup):
        os.rename(CLEAN, backup)
        os.makedirs(CLEAN)
    else:
        os.makedirs(CLEAN, exist_ok=True)
    order = {"test": rows[:n_test], "val": rows[n_test:n_test + n_val],
             "train": rows[n_test + n_val:]}
    per_docs = collections.Counter()
    per_chars = collections.Counter()
    for split, part in order.items():
        with open(os.path.join(CLEAN, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                per_docs[r["source"]] += 1
                per_chars[r["source"]] += len(r["text"])
        print(f"[merge] {split}: {len(part):,} docs")
    card = {
        "name": "Fusion-1 Chinese Corpus v2 (with first-party niche sources)",
        "seed": SEED,
        "docs_total": n,
        "chars_total": sum(per_chars.values()),
        "train": {"docs": len(order["train"])},
        "val": {"docs": len(order["val"])},
        "test": {"docs": len(order["test"])},
        "per_source_docs": dict(per_docs),
        "per_source_chars": dict(per_chars),
        "pipeline": ["first-party download", "markup strip", "t2s", "quality",
                     "paragraph dedup", "sha1", "simhash64", "merge shuffle"],
    }
    with open(os.path.join(CLEAN, "data_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    print("[merged]", n, "docs", round(card["chars_total"] / 1e6, 1), "M chars")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daizhige-mb", type=float, default=170)
    ap.add_argument("--cbeta-mb", type=float, default=18)
    ap.add_argument("--gutenberg-mb", type=float, default=20)
    ap.add_argument("--val-ratio", type=float, default=0.01)
    ap.add_argument("--test-ratio", type=float, default=0.01)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge(a)
    else:
        build(a)


if __name__ == "__main__":
    main()
