"""Heavy corpus cleaning for Fusion-1.

Pipeline
--------
1. source-specific parsing (CHILDES / BNC / Gutenberg / subtitles / SimpleWiki /
   Switchboard / TinyStories / Cosmopedia)
2. normalization: NFKC, HTML/markup stripping, URL/email/PII removal,
   boilerplate removal, whitespace canonicalization
3. quality filtering: length, alpha/digit/symbol ratios, word length,
   stopword coverage, repetition, duplicate lines, language ID
4. exact dedup (SHA-1) + near dedup (64-bit SimHash, 4x16-bit LSH bands)
5. paragraph-level dedup
6. decontamination: 13-gram hash overlap with held-out val/test
7. stratified split, difficulty-scored curriculum, data card + stats

Usage:
    python3 src/data_prep.py [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import os
import random
import re
import struct
import sys
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np

ROOT = "/workspace/fusion1"
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "clean")
SEED = 20261210

# ---------------------------------------------------------------------------
# normalization / markup
# ---------------------------------------------------------------------------
RE_HTML = re.compile(r"<[^>]{1,200}>")
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
RE_PHONE = re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b")
RE_CTRL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\u202a-\u202e]")
RE_WS = re.compile(r"[ \t\u00a0]+")
RE_BLANK = re.compile(r"\n{3,}")
RE_WIKI_REF = re.compile(r"\[\d{1,3}\]")
RE_WIKI_TEMPLATE = re.compile(r"\{\{[^{}]{0,300}\}\}")
RE_HEADING = re.compile(r"^\s*=+\s*.*?\s*=+\s*$")
RE_TIMESTAMP = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?[,.]?\d{0,3}\s*-->")
RE_SPEAKER = re.compile(r"^\s*(?:[A-Z]{1,4}\d{0,4}|\*[A-Z]{2,4})\s*:\s*")
RE_CHILDES_META = re.compile(r"^\s*%.*$")
RE_CHILDES_ANNO = re.compile(r"\[(?:=!?|\?|%|//)[^\]]{0,80}\]")
RE_GUTENBERG_HEAD = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
RE_GUTENBERG_TAIL = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
RE_BOILER = re.compile(
    r"(project gutenberg|all rights reserved|isbn\b|transcriber|proofread|"
    r"this ebook is for the use|www\.gutenberg|creative commons|"
    r"copyright ©|copyright \(c\)|disclaimer|terms of use)",
    re.I,
)
RE_LOREM = re.compile(r"lorem ipsum", re.I)
RE_PII_STRONG = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|(?:\+?86)?1[3-9]\d{9}\b")

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
EN_STOP = set(
    """the a an and or but if then of to in on at for with from by as is are was were be been
    being it this that these those he she they we you i his her their our your not no do does did
    have has had will would can could should may might must there here what who which when where
    why how all some any more most other into than so very just about up down out over under again
    once only own same too also such because while after before between through during without""".split()
)
TOXIC = {
    "nigger", "nigga", "faggot", "retard", "kike", "spic", "chink", "tranny",
    "rape", "raped", "rapist", "incest", "pedophile", "porn", "porno",
}


def normalize_text(text: str, source: str) -> str:
    if source == "gutenberg":
        text = RE_GUTENBERG_HEAD.sub(" ", text)
        text = RE_GUTENBERG_TAIL.sub(" ", text)
    text = html.unescape(text)
    text = RE_HTML.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", " - ").replace("\u2013", " - ")
    text = RE_URL.sub(" ", text)
    text = RE_EMAIL.sub(" ", text)
    text = RE_PII_STRONG.sub(" ", text)
    text = RE_WIKI_REF.sub(" ", text)
    text = RE_WIKI_TEMPLATE.sub(" ", text)
    text = RE_CTRL.sub("", text)
    text = RE_WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = RE_BLANK.sub("\n\n", text)
    return text.strip()


def clean_source_line(line: str, source: str) -> str:
    if source == "childes":
        line = RE_CHILDES_META.sub("", line)
        line = re.sub(r"^\s*\*[A-Z]{2,4}:\s*", "", line)
        line = re.sub(r"\[[^\]]{0,120}\]", " ", line)
        line = RE_CHILDES_ANNO.sub(" ", line)
        line = re.sub(r"\bxxx\b|&[a-z+\-]+|\b0\b", " ", line)
    elif source in ("bnc_spoken", "switchboard"):
        line = re.sub(r"^\s*[A-Z]{1,4}\d{0,4}\s*:\s*", "", line)
        line = re.sub(r"\[[^\]]{0,40}\]", " ", line)
        line = re.sub(r"\b(?:uh|um|er|erm|hmm|mm)\b", " ", line, flags=re.I)
    elif source == "open_subtitles":
        if RE_TIMESTAMP.match(line):
            return ""
        if re.fullmatch(r"[\d\s]+", line):
            return ""
        line = re.sub(r"^\s*-\s*", "", line)
    return line


def maybe_lowercase(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.70:
        text = text.lower()
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text


def paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out = []
    for p in parts:
        lines = [clean_source_line(x, "") for x in p.split("\n")]
        p = " ".join(x for x in lines if x)
        if p:
            out.append(p)
    return out


def group_paragraphs(paras: Iterable[str], min_words: int, max_words: int) -> Iterator[str]:
    buf: list[str] = []
    n = 0
    for p in paras:
        w = len(WORD_RE.findall(p))
        if w == 0:
            continue
        if n and n + w > max_words:
            yield "\n\n".join(buf)
            buf, n = [], 0
        buf.append(p)
        n += w
    if buf:
        yield "\n\n".join(buf)


# ---------------------------------------------------------------------------
# source readers
# ---------------------------------------------------------------------------
@dataclass
class RawDoc:
    text: str
    source: str
    meta: dict = field(default_factory=dict)


def read_text_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def iter_babylm() -> Iterator[RawDoc]:
    srcs = {
        "childes": ("BabyLM-2026-Strict-Small/childes.train.txt", 30, 140),
        "bnc_spoken": ("BabyLM-2026-Strict-Small/bnc_spoken.train.txt", 35, 160),
        "switchboard": ("BabyLM-2026-Strict-Small/switchboard.train.txt", 30, 160),
        "open_subtitles": ("BabyLM-2026-Strict-Small/open_subtitles.train.txt", 25, 130),
        "gutenberg": ("BabyLM-2026-Strict-Small/gutenberg.train.txt", 120, 900),
        "simple_wiki": ("BabyLM-2026-Strict-Small/simple_wiki.train.txt", 100, 900),
    }
    for source, (rel, min_w, max_w) in srcs.items():
        path = os.path.join(RAW, rel)
        if not os.path.exists(path):
            print(f"[skip missing] {path}")
            continue
        print(f"[read] {source} {os.path.getsize(path)/1e6:.1f} MB")
        if source in ("gutenberg", "simple_wiki"):
            text = open(path, "r", encoding="utf-8", errors="replace").read()
            text = normalize_text(text, source)
            if source == "simple_wiki":
                sections: list[list[str]] = []
                cur: list[str] = []
                for line in text.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if RE_HEADING.match(line):
                        if cur:
                            sections.append(cur)
                            cur = []
                        continue
                    if line.lower() in ("references", "see also", "external links", "notes"):
                        if cur:
                            sections.append(cur)
                            cur = []
                        continue
                    cur.append(line)
                if cur:
                    sections.append(cur)
                for sec in sections:
                    for doc in group_paragraphs(sec, min_w, max_w):
                        yield RawDoc(doc, source)
            else:
                ps = [line.strip() for line in text.split("\n") if line.strip()]
                for doc in group_paragraphs(ps, min_w, max_w):
                    yield RawDoc(doc, source)
        else:
            lines = read_text_lines(path)
            buf: list[str] = []
            nw = 0
            for line in lines:
                if not line.strip():
                    continue
                line = clean_source_line(line, source)
                if not line:
                    continue
                w = len(WORD_RE.findall(line))
                if w == 0:
                    continue
                if nw and nw + w > max_w:
                    yield RawDoc(" ".join(buf), source)
                    buf, nw = [], 0
                buf.append(line)
                nw += w
                if nw >= min_w + 10 and random.random() < 0.15:
                    yield RawDoc(" ".join(buf), source)
                    buf, nw = [], 0
            if buf:
                yield RawDoc(" ".join(buf), source)


def iter_tinystories() -> Iterator[RawDoc]:
    path = os.path.join(RAW, "TinyStories", "TinyStoriesV2-GPT4-valid.txt")
    if not os.path.exists(path):
        print(f"[skip missing] {path}")
        return
    print(f"[read] tinystories {os.path.getsize(path)/1e6:.1f} MB")
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    for i, story in enumerate(text.split("<|endoftext|>")):
        story = normalize_text(story, "tinystories")
        if len(WORD_RE.findall(story)) >= 40:
            yield RawDoc(story, "tinystories", {"id": i})


def iter_cosmopedia(limit: int = 20000) -> Iterator[RawDoc]:
    path = os.path.join(RAW, "cosmopedia-100k", "data", "train-00000-of-00002.parquet")
    if not os.path.exists(path):
        print(f"[skip missing] {path}")
        return
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        print("[skip] pyarrow unavailable", e)
        return
    print(f"[read] cosmopedia {os.path.getsize(path)/1e6:.1f} MB")
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        col = batch.column("text").to_pylist()
        for t in col:
            if not t:
                continue
            t = normalize_text(t, "cosmopedia")
            if len(WORD_RE.findall(t)) >= 60:
                yield RawDoc(t, "cosmopedia")
                n += 1
                if n >= limit:
                    return


# ---------------------------------------------------------------------------
# quality
# ---------------------------------------------------------------------------
def text_stats(text: str) -> dict:
    words = WORD_RE.findall(text)
    n = len(words)
    chars = len(text)
    if n == 0 or chars == 0:
        return {"n_words": 0}
    alpha = sum(c.isalpha() for c in text) / chars
    digits = sum(c.isdigit() for c in text) / chars
    symbols = sum(not c.isalnum() and not c.isspace() for c in text) / chars
    ascii_ratio = sum(ord(c) < 128 for c in text) / chars
    stop = sum(w.lower() in EN_STOP for w in words) / n
    uniq = len({w.lower() for w in words}) / n
    avg_len = sum(len(w) for w in words) / n
    lines = [x for x in text.split("\n") if x.strip()]
    dup_lines = 1 - (len(set(lines)) / len(lines)) if lines else 0.0
    tri = collections.Counter(
        tuple(w.lower() for w in words[i : i + 3]) for i in range(max(0, n - 2))
    )
    top_tri = (max(tri.values()) / max(1, n - 2)) if tri else 0.0
    endings = sum(1 for x in lines if x and x[-1] in ".!?\"'")
    end_ratio = endings / len(lines) if lines else 0.0
    sents = [s for s in re.split(r"[.!?]+", text) if len(WORD_RE.findall(s)) > 1]
    avg_sent = (sum(len(WORD_RE.findall(s)) for s in sents) / len(sents)) if sents else 0.0
    return {
        "n_words": n, "chars": chars, "alpha": alpha, "digits": digits,
        "symbols": symbols, "ascii": ascii_ratio, "stop": stop, "uniq": uniq,
        "avg_len": avg_len, "dup_lines": dup_lines, "top_tri": top_tri,
        "end_ratio": end_ratio, "avg_sent": avg_sent,
        "toxic": sum(w.lower() in TOXIC for w in words),
        "has_email": bool(RE_EMAIL.search(text)),
        "has_phone": bool(RE_PHONE.search(text)) or bool(RE_PII_STRONG.search(text)),
        "boiler": bool(RE_BOILER.search(text)),
        "lorem": bool(RE_LOREM.search(text)),
    }


DIALOGUE = {"childes", "bnc_spoken", "switchboard", "open_subtitles"}


def quality_reason(s: dict, source: str) -> str | None:
    n = s["n_words"]
    min_w = 20 if source in ("childes", "bnc_spoken", "switchboard", "open_subtitles") else 50
    if n < min_w:
        return "too_short"
    if n > 1400:
        return "too_long"
    if s["alpha"] < 0.55:
        return "low_alpha"
    if s["digits"] > 0.12:
        return "digit_heavy"
    if s["symbols"] > 0.13:
        return "symbol_heavy"
    if not (2.4 <= s["avg_len"] <= 9.0):
        return "word_len"
    if s["uniq"] < 0.12:
        return "low_diversity"
    if s["stop"] < 0.12:
        return "low_stopwords"
    if s["ascii"] < 0.86 and s["stop"] < 0.18:
        return "non_english"
    if s["top_tri"] > 0.10:
        return "repetitive"
    if s["dup_lines"] > 0.40:
        return "dup_lines"
    if source not in DIALOGUE and s["end_ratio"] < 0.35:
        return "no_sentence_end"
    if s["toxic"] >= 2:
        return "toxic"
    if s["has_email"] or s["has_phone"]:
        return "pii"
    if s["boiler"]:
        return "boilerplate"
    if s["lorem"]:
        return "lorem"
    return None


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------
def simhash64(text: str, ngram: int = 5, max_words: int = 400) -> int:
    words = [w.lower() for w in WORD_RE.findall(text)][:max_words]
    if len(words) < ngram:
        return 0
    hs = []
    for i in range(len(words) - ngram + 1):
        h = hashlib.blake2b(" ".join(words[i:i + ngram]).encode(), digest_size=8).digest()
        hs.append(struct.unpack(">Q", h)[0])
    arr = np.frombuffer(b"".join(struct.pack(">Q", h) for h in hs), dtype=np.uint8).reshape(-1, 8)
    bits = np.unpackbits(arr, axis=1).astype(np.int16)
    votes = (2 * bits - 1).sum(axis=0)
    out = 0
    for b in range(64):
        if votes[b] > 0:
            out |= 1 << b
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class SimHashIndex:
    """4 x 16-bit band LSH, verify Hamming <= 3."""

    def __init__(self):
        self.bands: list[dict[int, list[int]]] = [dict() for _ in range(4)]
        self.hashes: list[int] = []

    def add(self, h: int) -> None:
        idx = len(self.hashes)
        self.hashes.append(h)
        for b in range(4):
            key = (h >> (16 * b)) & 0xFFFF
            self.bands[b].setdefault(key, []).append(idx)

    def near_dup(self, h: int, max_dist: int = 3) -> bool:
        for b in range(4):
            key = (h >> (16 * b)) & 0xFFFF
            for j in self.bands[b].get(key, ()):
                if hamming(h, self.hashes[j]) <= max_dist:
                    return True
        return False


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def exact_hash(text: str) -> str:
    return hashlib.sha1(norm_key(text).encode()).hexdigest()


def para_key(p: str) -> str:
    return hashlib.sha1(norm_key(p).encode()).hexdigest()


# ---------------------------------------------------------------------------
# decontamination
# ---------------------------------------------------------------------------
def ngram_hashes(text: str, n: int = 13, max_words: int = 600) -> set[int]:
    words = [w.lower() for w in WORD_RE.findall(text)][:max_words]
    out = set()
    for i in range(max(0, len(words) - n + 1)):
        h = hashlib.blake2b(" ".join(words[i:i + n]).encode(), digest_size=8).digest()
        out.add(struct.unpack(">Q", h)[0])
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def difficulty(s: dict) -> float:
    return 0.45 * s["avg_len"] + 0.35 * (1.0 - s["uniq"]) * 10 + 0.20 * (s["avg_sent"] / 10.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max raw docs per source (debug)")
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)

    generators = [("babyLM", iter_babylm()), ("tinystories", iter_tinystories()),
                  ("cosmopedia", iter_cosmopedia())]
    docs: list[dict] = []
    reasons = collections.defaultdict(collections.Counter)
    raw_counts = collections.Counter()
    para_seen: set[str] = set()
    para_removed = 0

    kept_by_source = collections.Counter()
    for group, gen in generators:
        before = dict(raw_counts)
        for rd in gen:
            if args.limit and kept_by_source[rd.source] >= args.limit:
                continue
            raw_counts[rd.source] += 1
            text = normalize_text(rd.text, rd.source)
            if rd.source == "open_subtitles":
                text = maybe_lowercase(text)
            if not text:
                reasons[rd.source]["empty"] += 1
                continue
            s = text_stats(text)
            reason = quality_reason(s, rd.source)
            if reason:
                reasons[rd.source][reason] += 1
                continue
            # paragraph dedup inside doc + globally
            ps = []
            for p in paragraphs(text):
                k = para_key(p)
                if k in para_seen:
                    para_removed += 1
                    continue
                para_seen.add(k)
                ps.append(p)
            text = "\n\n".join(ps).strip()
            if len(WORD_RE.findall(text)) < (20 if rd.source in ("childes", "open_subtitles") else 40):
                reasons[rd.source]["para_dedup"] += 1
                continue
            s = text_stats(text)
            docs.append({"text": text, "source": rd.source, "stats": s, "meta": rd.meta})
            kept_by_source[rd.source] += 1
        delta = {k: raw_counts[k] - before.get(k, 0) for k in raw_counts}
        print(f"[clean] {group}: raw={delta} kept={dict(kept_by_source)}")

    print(f"[clean] total docs={len(docs)} paragraph_removed={para_removed}")

    # stratified split
    by_src = collections.defaultdict(list)
    for d in docs:
        by_src[d["source"]].append(d)
    train, val, test = [], [], []
    for src, ds in by_src.items():
        random.shuffle(ds)
        n = len(ds)
        n_val = max(1, int(0.05 * n))
        n_test = max(1, int(0.05 * n))
        val += ds[:n_val]
        test += ds[n_val:n_val + n_test]
        train += ds[n_val + n_test:]

    # exact + near dedup, train first (priority), then val/test checked against train
    print("[dedup] exact + simhash ...")
    seen_exact: set[str] = set()
    sh_index = SimHashIndex()
    dedup_stats = collections.Counter()

    def dedup_pass(items: list[dict], index: SimHashIndex, seen: set[str], against: SimHashIndex | None = None):
        out = []
        for d in items:
            eh = exact_hash(d["text"])
            if eh in seen:
                dedup_stats["exact"] += 1
                continue
            h = simhash64(d["text"])
            if index.near_dup(h) or (against is not None and against.near_dup(h)):
                dedup_stats["near"] += 1
                continue
            seen.add(eh)
            index.add(h)
            out.append(d)
        return out

    train = dedup_pass(train, sh_index, seen_exact)
    val = dedup_pass(val, SimHashIndex(), seen_exact, against=sh_index)
    test = dedup_pass(test, SimHashIndex(), seen_exact, against=sh_index)

    # decontamination: remove train docs sharing any 13-gram hash with val/test
    print("[decontam] 13-gram ...")
    blocked = set()
    for d in val + test:
        blocked |= ngram_hashes(d["text"], 13)
    clean_train = []
    decon = 0
    for d in train:
        if ngram_hashes(d["text"], 13) & blocked:
            decon += 1
            continue
        clean_train.append(d)
    train = clean_train
    print(f"[decontam] removed={decon} blocked_ngrams={len(blocked)}")

    # curriculum ordering
    for d in train:
        d["difficulty"] = difficulty(d["stats"])
    train.sort(key=lambda x: x["difficulty"])

    def write(name: str, items: list[dict]):
        path = os.path.join(OUT, name)
        with open(path, "w", encoding="utf-8") as f:
            for i, d in enumerate(items):
                f.write(json.dumps({
                    "id": f"{d['source']}-{i}",
                    "source": d["source"],
                    "text": d["text"],
                    "n_words": d["stats"]["n_words"],
                    "difficulty": round(d.get("difficulty", 0.0), 3),
                    **d.get("meta", {}),
                }, ensure_ascii=False) + "\n")
        print(f"[write] {path} docs={len(items)}")

    write("train.jsonl", train)
    write("val.jsonl", val)
    write("test.jsonl", test)

    # stats + data card
    def summarize(items):
        w = sum(d["stats"]["n_words"] for d in items)
        c = collections.Counter(d["source"] for d in items)
        return {"docs": len(items), "words": w, "chars": sum(len(d["text"]) for d in items),
                "by_source": dict(c)}

    src_words = collections.Counter()
    for d in train + val + test:
        src_words[d["source"]] += d["stats"]["n_words"]
    stats = {
        "seed": SEED,
        "raw_docs": dict(raw_counts),
        "kept_docs": {"train": len(train), "val": len(val), "test": len(test)},
        "words": {"train": sum(d["stats"]["n_words"] for d in train),
                  "val": sum(d["stats"]["n_words"] for d in val),
                  "test": sum(d["stats"]["n_words"] for d in test)},
        "by_source_words": dict(src_words),
        "filter_reasons": {k: dict(v) for k, v in reasons.items()},
        "dedup": dict(dedup_stats),
        "paragraph_removed": para_removed,
        "decontaminated_train_docs": decon,
        "curriculum": {
            "p10": round(train[int(0.1 * len(train))]["difficulty"], 3) if train else 0,
            "p50": round(train[len(train) // 2]["difficulty"], 3) if train else 0,
            "p90": round(train[int(0.9 * len(train))]["difficulty"], 3) if train else 0,
        },
        "est_tokens": {"train": int(sum(d["stats"]["n_words"] for d in train) * 1.3)},
    }
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:4000])

    card = f"""# Fusion-1 Data Card

## Sources
| Source | License | Role |
|---|---|---|
| BabyLM-2026-Strict-Small (CHILDES, BNC spoken, Gutenberg, OpenSubtitles, SimpleWiki, Switchboard) | MIT | primary, developmentally plausible mix |
| TinyStoriesV2-GPT4 (valid split) | CDLA-Sharing-1.0 | simple narrative supplement |
| Cosmopedia-100k (shard 0, sampled) | Apache-2.0 | synthetic K-12 expository text |
| Synthetic arithmetic / instruction / RAG | generated locally | post-training + evaluation |

## Cleaning
1. NFKC, HTML/entity stripping, quote/dash canonicalization, PII/URL removal.
2. Source-specific markup removal (CHILDES annotations, subtitle timestamps, speaker tags, Gutenberg boilerplate, wiki templates/refs).
3. Quality filter: length, alpha/digit/symbol ratio, word length, uniqueness, stopword coverage, trigram repetition, duplicate-line ratio, sentence-ending ratio, conservative toxicity/PII/boilerplate checks.
4. Exact SHA-1 dedup + 64-bit SimHash near-dedup (5-gram, Hamming <= 3, 4x16-bit LSH).
5. Paragraph-level global dedup.
6. 13-gram decontamination of train against val/test.
7. Difficulty-scored curriculum ordering (easy -> hard).

## Final stats
- train docs: {len(train)}, words: {stats['words']['train']:,}, est. tokens: {stats['est_tokens']['train']:,}
- val docs: {len(val)}, words: {stats['words']['val']:,}
- test docs: {len(test)}, words: {stats['words']['test']:,}
- dedup removed: exact={dedup_stats.get('exact',0)}, near={dedup_stats.get('near',0)}, paragraphs={para_removed}
- decontaminated train docs: {decon}

## Known limits
- English only (tiny model budget); Chinese is covered in the report, not the corpus.
- Toxicity filter is a conservative blocklist, not a classifier.
- BabyLM is already lightly curated; this pipeline is stricter but not perfect.
"""
    with open(os.path.join(OUT, "DATA_CARD.md"), "w", encoding="utf-8") as f:
        f.write(card)
    print("[write] DATA_CARD.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
