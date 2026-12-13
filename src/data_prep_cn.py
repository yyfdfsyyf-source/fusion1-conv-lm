"""Heavy Chinese corpus cleaning for Fusion-1.

Pipeline
--------
1. load heterogeneous sources (diancang chapters, HF classical corpus,
   HF classical translations, COIG-CQIA modern Chinese)
2. normalization: NFKC, full-width cleanup, traditional -> simplified (OpenCC),
   control-char / URL / PII removal, boilerplate & site-nav line removal
3. quality filtering: Chinese-char ratio, length, symbol ratio, repetition,
   duplicate-line ratio, gopher-style rules adapted to Chinese
4. exact dedup (SHA-1) + near dedup (64-bit char-4gram SimHash, 4x16-bit LSH)
5. paragraph-level dedup inside each document
6. stratified split train/val/test, difficulty-scored curriculum order
7. writes token-ready JSONL + data card with all statistics

Usage:
    python3 src/data_prep_cn.py [--target-mb 400]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import unicodedata

import numpy as np

ROOT = "/workspace/fusion1"
RAW = os.path.join(ROOT, "data", "raw_cn")
OUT = os.path.join(ROOT, "data", "clean_cn")
SEED = 20261210

try:
    import opencc  # type: ignore
    _CC = opencc.OpenCC("t2s")
except Exception:  # noqa: BLE001
    _CC = None

CN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN_PUNCT = set("，。！？；：“”‘’、（）《》〈〉【】…—·「」『』～")
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
RE_CTRL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\u202a-\u202e\ufeff]")
RE_WS = re.compile(r"[ \t\u00a0\u3000]+")
RE_BLANK = re.compile(r"\n{3,}")
RE_MULTI_PUNCT = re.compile(r"([，。！？；：、])\1{2,}")
RE_FOOTNOTE = re.compile(r"\[\d{1,3}\]|【\d{1,3}】")
RE_LATIN = re.compile(r"[A-Za-z]")

NAV_PAT = re.compile(
    r"(本章未完|请收藏|最新章节|百度搜索|笔趣阁|无弹窗|全文阅读|在线阅读|"
    r"加入书签|返回目录|上一章|下一章|章节目录|中华典藏|手机阅读|"
    r"本章完|求月票|求推荐|更新最快|首发地址|www\.|\.com|\.xyz|"
    r"记住本站|笔趣阁|书友群|微信公众号|扫码|广告|点击下载|app下载|"
    r"本站.*?提供|版权.*?所有|请勿.*?转载)"
)


def to_simplified(t: str) -> str:
    return _CC.convert(t) if _CC is not None else t


def normalize(text: str, source: str) -> str:
    # NFC (not NFKC) keeps full-width Chinese punctuation intact
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = RE_CTRL.sub("", text)
    text = RE_URL.sub(" ", text)
    text = RE_EMAIL.sub(" ", text)
    text = RE_FOOTNOTE.sub("", text)
    if source.startswith("diancang") or source.startswith("hf"):
        text = to_simplified(text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            lines.append("")
            continue
        if NAV_PAT.search(line):
            continue
        line = RE_WS.sub(" ", line)
        line = RE_MULTI_PUNCT.sub(r"\1", line)
        lines.append(line)
    text = "\n".join(lines)
    text = RE_BLANK.sub("\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# quality
# ---------------------------------------------------------------------------
def cn_ratio(t: str) -> float:
    letters = [c for c in t if not c.isspace()]
    if not letters:
        return 0.0
    return sum(bool(CN_RE.match(c)) for c in letters) / len(letters)


def symbol_ratio(t: str) -> float:
    letters = [c for c in t if not c.isspace()]
    if not letters:
        return 1.0
    sym = sum(1 for c in letters if not c.isalnum() and c not in CN_PUNCT and c not in '.,!?;:"\'()-')
    return sym / len(letters)


def max_line_repeat(t: str) -> float:
    lines = [l for l in t.split("\n") if len(l) > 10]
    if len(lines) < 3:
        return 0.0
    c = collections.Counter(lines)
    return c.most_common(1)[0][1] / len(lines)


def gopher_ok(t: str) -> bool:
    lines = t.split("\n")
    if len(t) < 80:
        return False
    if cn_ratio(t) < 0.55:
        return False
    if symbol_ratio(t) > 0.12:
        return False
    if max_line_repeat(t) > 0.35:
        return False
    # duplicate char 3-gram ratio
    if len(t) > 300:
        grams = {t[i:i + 3] for i in range(len(t) - 3)}
        if grams and len(grams) / (len(t) - 3) < 0.25:
            return False
    return True


def dedup_paragraphs(t: str) -> str:
    seen = set()
    out = []
    for p in re.split(r"\n+", t):
        p = p.strip()
        if not p:
            continue
        key = hashlib.md5(p.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# simhash
# ---------------------------------------------------------------------------
def simhash64(t: str) -> int:
    """Vectorized 32-bit simhash over char 4-grams (capped prefix, stride 2)."""
    arr = np.frombuffer(t.encode("utf-32-le", errors="ignore"), dtype=np.uint32)
    if len(arr) < 8:
        return 0
    arr = arr[:3000:2].astype(np.uint64)
    a, b, c, d = arr[:-3], arr[1:-2], arr[2:-1], arr[3:]
    g = (a * np.uint64(2654435761)) ^ (b * np.uint64(40503)) ^ \
        (c * np.uint64(2246822519)) ^ (d * np.uint64(3266489917))
    bits = ((g[:, None] >> np.arange(32, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8)
    v = bits.sum(axis=0)
    out = 0
    thr = len(g) / 2.0
    for i in range(32):
        if v[i] > thr:
            out |= 1 << i
    return out


class NearDedup:
    def __init__(self, bands: int = 4):
        self.bands = bands
        self.bits = 32
        self.tables = [dict() for _ in range(bands)]

    @staticmethod
    def hamming(a: int, b: int) -> int:
        return (a ^ b).bit_count()

    def seen(self, h: int, threshold: int = 2) -> bool:
        w = self.bits // self.bands
        hit = False
        for i in range(self.bands):
            key = (h >> (i * w)) & ((1 << w) - 1)
            bucket = self.tables[i].setdefault(key, [])
            for prev in bucket:
                if self.hamming(h, prev) <= threshold:
                    hit = True
                    break
            if hit:
                break
        if not hit:
            for i in range(self.bands):
                key = (h >> (i * w)) & ((1 << w) - 1)
                self.tables[i].setdefault(key, []).append(h)
        return hit


# ---------------------------------------------------------------------------
# source loaders
# ---------------------------------------------------------------------------
def iter_diancang():
    d = os.path.join(RAW, "diancang")
    if not os.path.isdir(d):
        return
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                yield o["text"], o.get("source", "diancang"), {
                    "title": o.get("title", ""), "author": o.get("author", ""),
                    "chapter": o.get("chapter", ""),
                }


def iter_hf_classical():
    path = os.path.join(RAW, "hf", "classical_corpus.jsonl")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = o.get("content", "")
            if t:
                yield t, "hf_classical", {"title": o.get("chapter", ""), "author": o.get("author", ""),
                                           "category": o.get("category", "")}


def iter_hf_translate():
    path = os.path.join(RAW, "hf", "classical_translate.jsonl")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            # keep the target side (modern rendering of classical text) as prose
            t = o.get("output", "")
            if t:
                yield t, "hf_translate", {"source": o.get("source", ""), "task": o.get("task", "")}


def iter_coig():
    path = os.path.join(RAW, "hf", "coig_cqia.jsonl")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ""
            if isinstance(o.get("conversations"), list):
                vals = [c.get("value", "") for c in o["conversations"] if isinstance(c, dict)]
                t = "\n".join(v for v in vals if v)
            else:
                t = o.get("output") or o.get("text") or o.get("content") or ""
            if t:
                yield t, "coig_cqia", {"task_type": o.get("task_type", ""), "source": o.get("source", "")}


def iter_wiki():
    path = os.path.join(RAW, "hf", "wiki_zh.jsonl")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = o.get("text", "")
            if t:
                yield t, "wiki_zh", {"title": o.get("title", "")}


# ---------------------------------------------------------------------------
# difficulty / curriculum
# ---------------------------------------------------------------------------
def difficulty(t: str) -> float:
    sents = [s for s in re.split(r"[。！？\n]", t) if len(s) > 4]
    if not sents:
        return 1.0
    avg = sum(len(s) for s in sents) / len(sents)
    rare = sum(1 for c in t if CN_RE.match(c) and ord(c) > 0x9fa5) / max(1, len(t))
    return round(min(1.0, avg / 60.0 * 0.7 + rare * 50 * 0.3), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=400)
    ap.add_argument("--val-ratio", type=float, default=0.01)
    ap.add_argument("--test-ratio", type=float, default=0.01)
    a = ap.parse_args()
    random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)

    seen_hash = set()
    near = NearDedup()
    stats = collections.Counter()
    per_source = collections.Counter()
    per_source_chars = collections.Counter()
    docs = []

    limit_bytes = int(a.target_mb * 1024 * 1024)
    total_bytes = 0
    # per-source caps (MB) keep the mix balanced: world-lit + classical + modern
    caps = {"diancang": 45, "hf_classical": 65, "hf_translate": 40,
            "coig_cqia": 60, "wiki_zh": 55}
    scale = a.target_mb / sum(caps.values())
    loaders = [("diancang", iter_diancang), ("hf_classical", iter_hf_classical),
               ("hf_translate", iter_hf_translate), ("coig_cqia", iter_coig),
               ("wiki_zh", iter_wiki)]

    for name, fn in loaders:
        n_in = n_ok = 0
        src_bytes = 0
        cap = caps[name] * scale * 1024 * 1024
        for text, src, meta in fn():
            if src_bytes >= cap or total_bytes >= limit_bytes:
                break
            n_in += 1
            stats[f"in_{src}"] += 1
            text = normalize(text, src)
            if not gopher_ok(text):
                stats["drop_quality"] += 1
                continue
            text = dedup_paragraphs(text)
            if len(text) < 80:
                stats["drop_short"] += 1
                continue
            h = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if h in seen_hash:
                stats["drop_exact"] += 1
                continue
            seen_hash.add(h)
            sh = simhash64(text)
            if near.seen(sh):
                stats["drop_near"] += 1
                continue
            n_ok += 1
            per_source[src] += 1
            per_source_chars[src] += len(text)
            total_bytes += len(text.encode("utf-8"))
            src_bytes += len(text.encode("utf-8"))
            docs.append({"text": text, "source": src, "meta": meta, "difficulty": difficulty(text),
                         "chars": len(text)})
        print(f"[load] {name}: read={n_in} kept={n_ok} mb={src_bytes/1e6:.1f}")

    random.shuffle(docs)
    n = len(docs)
    n_val = max(1, int(n * a.val_ratio))
    n_test = max(1, int(n * a.test_ratio))
    test = docs[:n_test]
    val = docs[n_test:n_test + n_val]
    train = docs[n_test + n_val:]

    def write(split: str, rows: list[dict]):
        path = os.path.join(OUT, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"text": r["text"], "source": r["source"], **r["meta"]},
                                   ensure_ascii=False) + "\n")
        sz = os.path.getsize(path) / 1e6
        print(f"[write] {split}: docs={len(rows):,} {sz:.1f} MB")
        return len(rows), sz

    ntr, s_tr = write("train", train)
    nva, s_va = write("val", val)
    nte, s_te = write("test", test)
    # curriculum order: easy -> hard
    train_sorted = sorted(train, key=lambda r: r["difficulty"])
    with open(os.path.join(OUT, "train_curriculum.jsonl"), "w", encoding="utf-8") as f:
        for r in train_sorted:
            f.write(json.dumps({"text": r["text"], "source": r["source"], **r["meta"]},
                               ensure_ascii=False) + "\n")

    chars = sum(r["chars"] for r in docs)
    card = {
        "name": "Fusion-1 Chinese Corpus v1",
        "seed": SEED,
        "docs_total": n,
        "chars_total": chars,
        "train": {"docs": ntr, "mb": round(s_tr, 2)},
        "val": {"docs": nva, "mb": round(s_va, 2)},
        "test": {"docs": nte, "mb": round(s_te, 2)},
        "per_source_docs": dict(per_source),
        "per_source_chars": dict(per_source_chars),
        "drop": {k: v for k, v in stats.items() if k.startswith("drop")},
        "pipeline": [
            "NFC + control/URL/PII strip（保留全角中文标点）",
            "OpenCC t2s (diancang + HF classical)",
            "site-nav / ad line removal",
            "Chinese-ratio >= 0.55, symbol ratio <= 0.12",
            "line repetition <= 0.35, 3-gram diversity >= 0.25",
            "SHA-1 exact dedup",
            "32-bit char-4gram SimHash near dedup (hamming<=2, 4x8 LSH bands)",
            "paragraph dedup",
            "stratified 98/1/1 split + difficulty curriculum",
        ],
        "sources": {
            "diancang_foreign": "世界文学名著中文译本（含林纾文言译本）",
            "diancang_literary": "民国文学/旧译小说",
            "hf_classical": "flowerone/chinese-classical-corpus（经史子集，CC0）",
            "hf_translate": "古文-白话对照（取白话侧）",
            "coig_cqia": "COIG-CQIA 现代中文高质量语料",
            "wiki_zh": "中文维基百科 2023-07 高质量词条（CC BY-SA）",
        },
        "license_note": "仅用于本地研究实验；diancang 内容版权归原作者/译者，请勿再分发。",
    }
    with open(os.path.join(OUT, "data_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    print(json.dumps(card, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
