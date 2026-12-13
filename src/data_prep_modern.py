"""Rebuild the Chinese corpus around modern, natural prose.

Mix: Zhihu KOL answers (natural, knowledgeable, conversational) + Chinese
Wikipedia (knowledge) + COIG-CQIA (modern practical) + world-literature
translations + a small slice of classical text (<=5%). No legal documents.

Usage:
    python3 src/data_prep_modern.py --zhihu-mb 110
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
import pyarrow.parquet as pq
from data_prep_cn import (SEED, NearDedup, cn_ratio, dedup_paragraphs,
                          max_line_repeat, simhash64, symbol_ratio)

ROOT = "/workspace/fusion1"
CLEAN = os.path.join(ROOT, "data", "clean_cn")
V1 = os.path.join(ROOT, "data", "clean_cn_v1")
ZHIHU = os.path.join(ROOT, "data", "raw_cn", "zhihu")

RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_WID = re.compile(r"[（(]?P\d{2,}[)）]?")
RE_PROMO = re.compile(r"(关注公众号|微信公众号|加微信|扫码|点击链接|广告|私信我|付费咨询)")
RE_OPEN = re.compile(r"^(是|的|了|在|和|与|而|但|因为|所以)[^。]{0,4}")


def upvotes(meta: str) -> int:
    m = re.search(r"赞同\s*([0-9.]+)\s*(万)?", meta or "")
    if not m:
        return 0
    v = float(m.group(1))
    return int(v * 10000) if m.group(2) else int(v)


def iter_zhihu(cap_bytes: int):
    files = sorted(glob.glob(os.path.join(ZHIHU, "*.parquet")))
    used = 0
    for path in files:
        pf = pq.ParquetFile(path)
        for rg in range(pf.metadata.num_row_groups):
            for r in pf.read_row_group(rg, columns=["INSTRUCTION", "RESPONSE", "METADATA"]).to_pylist():
                if used >= cap_bytes:
                    return
                q = (r["INSTRUCTION"] or "").strip()
                a = (r["RESPONSE"] or "").strip()
                if len(q) < 6 or len(a) < 150 or len(a) > 2600:
                    continue
                if upvotes(r["METADATA"]) < 20:
                    continue
                if RE_URL.search(a) or RE_PROMO.search(a):
                    continue
                if cn_ratio(a) < 0.60 or symbol_ratio(a) > 0.10:
                    continue
                if max_line_repeat(a) > 0.30:
                    continue
                text = f"{q}\n{a}"
                if len(text) < 200:
                    continue
                used += len(text)
                yield text, "zhihu_kol", {"q": q[:60]}


def load_v1(rng: random.Random):
    """Keep modern/literary sources, cap classical at a small slice."""
    rows = []
    caps = {"wiki_zh": 24e6, "coig_cqia": 23e6, "diancang_waiguomingzhu": 10e6,
            "diancang_wenxueyishu": 3e6, "hf_translate": 1e6, "hf_classical": 4e6}
    used = collections.Counter()
    for split in ("train", "val", "test"):
        path = os.path.join(V1, f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                src = o.get("source", "")
                if not src or src not in caps:
                    continue
                t = o["text"]
                if src == "wiki_zh":
                    if len(RE_WID.findall(t)) >= 3 and "P" in t:
                        continue
                    if len(t) < 200:
                        continue
                if src == "hf_classical" and used[src] > caps[src]:
                    continue
                if used[src] > caps[src]:
                    continue
                used[src] += len(t)
                rows.append({"text": t, "source": src})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zhihu-mb", type=float, default=110)
    a = ap.parse_args()
    random.seed(SEED)
    if not os.path.exists(V1):
        os.rename(CLEAN, V1)
    os.makedirs(CLEAN, exist_ok=True)

    seen, near = set(), NearDedup()
    rows = load_v1(random)
    print("[v1 kept]", len(rows), round(sum(len(r['text']) for r in rows) / 1e6, 1), "M chars", flush=True)

    cap = int(a.zhihu_mb * 1e6)
    n_z = 0
    for text, src, meta in iter_zhihu(cap):
        text = dedup_paragraphs(text)
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if h in seen or near.seen(simhash64(text)):
            continue
        seen.add(h)
        rows.append({"text": text, "source": src})
        n_z += 1
        if n_z % 10000 == 0:
            print("[zhihu]", n_z, round(sum(len(r['text']) for r in rows) / 1e6, 1), "M", flush=True)
    print("[zhihu kept]", n_z, flush=True)

    random.shuffle(rows)
    n = len(rows)
    n_val = max(1, int(n * 0.01))
    n_test = max(1, int(n * 0.01))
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
        print("[write]", split, len(part), flush=True)

    card = {
        "name": "Fusion-1 Chinese Corpus v2 (modern, natural, knowledge-first)",
        "seed": SEED,
        "docs_total": n,
        "chars_total": sum(per_chars.values()),
        "per_source_docs": dict(per_docs),
        "per_source_chars": dict(per_chars),
        "legal_share": 0.0,
        "classical_share": round(per_chars.get("hf_classical", 0) / max(1, sum(per_chars.values())), 4),
        "pipeline": ["zhihu_KOL upvotes>=20", "wikidata-artifact filter", "t2s",
                     "quality", "paragraph dedup", "sha1+simhash64", "shuffle"],
    }
    with open(os.path.join(CLEAN, "data_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    print("[done]", n, "docs", round(card["chars_total"] / 1e6, 1), "M chars")


if __name__ == "__main__":
    main()
