"""Build a knowledge-dense, simple-language Chinese PRETRAINING corpus.

Sources (all continuous text, NO qa pairs -- those are post-training):
  1. textbook_txt/  : 人教版 textbook extracted text (highest quality, simple)
  2. cfe_*.parquet  : chinese-fineweb-edu-v2, score-filtered high-density web text
  3. gujilab_corpus.jsonl : classical Chinese (literature/history supplement)

Cleaning reuses data_prep_cn helpers. Output: knowledge_clean.jsonl + stats.
"""
import glob, hashlib, json, os, re, sys, collections
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep_cn import (cn_ratio, normalize, gopher_ok, dedup_paragraphs,
                          simhash64, NearDedup, to_simplified)

ROOT = "/workspace/fusion1/data/raw_new/pretrain"
OUT = "/workspace/fusion1/data/clean_knowledge"
os.makedirs(OUT, exist_ok=True)

SCORE_MIN = 0.70
CHUNK_LO, CHUNK_HI = 300, 1200
RE_SENT = re.compile(r"(?<=[。！？；!?;])")
# junk specific to these sources
RE_MASK = re.compile(r"[*×]{1,3}(型|岁|人|年|地|省|市)|\*{2,}|#{2,}")  # 脱敏残留
RE_POLITICS = re.compile(r"(习近平|总书记|党的十八大|十九大|二十大|重要讲话|"
                         r"习近平新时代|党中央|国务院|不忘初心|牢记使命)")
RE_LISTY = re.compile(r"^\s*[\d①②③④⑤⑥⑦⑧⑨⑩、.．]+[\s、.．]")


def chunks(text, lo=CHUNK_LO, hi=CHUNK_HI):
    buf, n = [], 0
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        for sent in RE_SENT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            while len(sent) > hi:
                yield sent[:hi]; sent = sent[hi:]
            if n and n + len(sent) > hi:
                yield "\n".join(buf); buf, n = [], 0
            buf.append(sent); n += len(sent)
            if n >= lo:
                yield "\n".join(buf); buf, n = [], 0
    if buf:
        yield "\n".join(buf)


def clean_text(t, source):
    t = normalize(t, source)
    t = RE_MASK.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def good(t, source, strict=True):
    if len(t) < (120 if strict else 60):
        return False
    if cn_ratio(t) < (0.75 if strict else 0.55):
        return False
    if source == "fineweb":
        if RE_POLITICS.search(t):
            return False
        lines = [l for l in t.split("\n") if l.strip()]
        if lines and sum(bool(RE_LISTY.match(l)) for l in lines) / len(lines) > 0.4:
            return False
    return gopher_ok(t)


def emit(recs, text, source, tag, seen, stats):
    """Clean, chunk, exact-dedup (md5), append. O(1) per chunk."""
    text = clean_text(text, source)
    for ch in chunks(text):
        if not good(ch, source, strict=(source != "textbook")):
            stats[tag + "_drop"] += 1
            continue
        key = hashlib.md5(ch.encode("utf-8")).digest()
        if key in seen:
            stats[tag + "_dup"] += 1
            continue
        seen.add(key)
        recs.append({"text": ch, "source": tag})
        stats[tag] += 1


def main():
    recs = []
    seen = set()
    stats = collections.Counter()

    # 1) textbooks (best) -- allow some leniency on quality, keep all
    tb_files = sorted(glob.glob(os.path.join(ROOT, "textbook_txt", "*.txt")))
    print(f"[textbook] {len(tb_files)} files", flush=True)
    for p in tb_files:
        txt = open(p, encoding="utf-8", errors="replace").read()
        emit(recs, txt, "textbook", "textbook", seen, stats)

    # 2) fineweb high-score
    pq_files = sorted(glob.glob(os.path.join(ROOT, "cfe_*.parquet")))
    print(f"[fineweb] {len(pq_files)} parquet files", flush=True)
    for p in pq_files:
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(batch_size=2048, columns=["text", "score"]):
            d = b.to_pydict()
            for t, s in zip(d["text"], d["score"]):
                if s < SCORE_MIN:
                    continue
                emit(recs, t, "fineweb", "fineweb", seen, stats)
        print(f"  {os.path.basename(p)} done, total recs={len(recs)}", flush=True)

    # 3) classical Chinese (gujilab)
    gj = os.path.join(ROOT, "gujilab_corpus.jsonl")
    if os.path.exists(gj):
        print("[gujilab] loading", flush=True)
        n = 0
        for line in open(gj, encoding="utf-8", errors="replace"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("content", "")
            if t:
                emit(recs, t, "classical", "classical", seen, stats)
                n += 1
            if n >= 6000:
                break

    # write
    outpath = os.path.join(OUT, "knowledge_clean.jsonl")
    total_chars = 0
    with open(outpath, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            total_chars += len(r["text"])
    stats["total_recs"] = len(recs)
    stats["total_chars"] = total_chars
    json.dump(dict(stats), open(os.path.join(OUT, "stats.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"[done] {len(recs)} recs, {total_chars/1e6:.1f}M chars -> {outpath}", flush=True)
    print(dict(stats), flush=True)


if __name__ == "__main__":
    main()
