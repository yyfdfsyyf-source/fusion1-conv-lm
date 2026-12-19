"""Split knowledge_300m.jsonl into train/val/test, encode with the EXISTING
tokenizer (vocab-compatible with Fusion1 weights), emit char .bin + aligned
.wordids.bin, matching clean_cn layout so it can be mixed into pretraining.
"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import CharTokenizer

ROOT = "/workspace/fusion1"
SRC = os.path.join(ROOT, "data/clean_knowledge/knowledge_hq.jsonl")
OUT = os.path.join(ROOT, "data/clean_knowledge_hq")
TOK = os.path.join(ROOT, "data/tokenizer_cn.json")

try:
    import jieba
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False


def word_hash(w):
    h = 2166136261
    for c in w:
        h ^= ord(c); h = (h * 16777619) & 0xFFFFFFFF
    return h % 8192


def encode_aligned(text, tok):
    """Return (char_ids, word_ids) strictly aligned."""
    ids = tok.encode(text)
    if not HAS_JIEBA:
        return ids, [0] * len(ids)
    words = list(jieba.cut(text))
    wids = []
    wi = 0
    ch_pos = 0
    # map each char token to the hash of the word covering it
    # tokenize builds ids by splitting on specials; for plain text ids==chars
    for w in words:
        h = word_hash(w)
        for _ in w:
            wids.append(h)
    # align lengths: trim/pad
    if len(wids) < len(ids):
        wids += [0] * (len(ids) - len(wids))
    return ids, wids[:len(ids)]


def main():
    tok = CharTokenizer.load(TOK)
    print(f"vocab={tok.vocab_size}", flush=True)
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    print(f"loaded {len(rows)} recs", flush=True)
    random.seed(20261218)
    random.shuffle(rows)
    n = len(rows)
    nv = max(1, int(n * 0.01))
    nt = max(1, int(n * 0.01))
    splits = {"train": rows[:n - nv - nt], "val": rows[n - nv - nt:n - nt], "test": rows[n - nt:]}
    stats = {}
    for split, rs in splits.items():
        cpath = os.path.join(OUT, f"{split}.bin")
        wpath = os.path.join(OUT, f"{split}.wordids.bin")
        jpath = os.path.join(OUT, f"{split}.jsonl")
        nc = nw = 0
        with open(cpath, "wb") as fc, open(wpath, "wb") as fw, open(jpath, "w", encoding="utf-8") as fj:
            for d in rs:
                ids, wids = encode_aligned(d["text"], tok)
                ids.append(tok.eos_id); wids.append(0)
                np.asarray(ids, dtype=np.uint16).tofile(fc)
                np.asarray(wids, dtype=np.uint16).tofile(fw)
                fj.write(json.dumps(d, ensure_ascii=False) + "\n")
                nc += len(ids); nw += len(wids)
        assert nc == nw, f"{split} char/word length mismatch {nc}!={nw}"
        stats[split] = nc
        print(f"[pack] {split}: {len(rs)} docs, {nc:,} tokens -> {os.path.getsize(cpath)/1e6:.1f}MB", flush=True)
    json.dump({"splits": stats, "note": "knowledge-dense pretraining, char+word aligned, vocab compatible"},
              open(os.path.join(OUT, "data_card.json"), "w"), ensure_ascii=False, indent=1)
    print("[done]", stats, flush=True)


if __name__ == "__main__":
    main()
