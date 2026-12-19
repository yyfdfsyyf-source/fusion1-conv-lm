"""Trim knowledge_clean.jsonl to ~300MB: keep all textbook+classical,
filter residual noise from fineweb, then keep high-quality fineweb up to a char budget.

Since knowledge_clean.jsonl lacks score, re-read parquet to recover score by (text) key
is expensive; instead rank fineweb by a cheap intrinsic quality proxy:
density of educational markers + length + absence of noise. We already score-filtered
at 0.70 upstream; here we just drop noisy chunks and cap total chars.
"""
import json, os, re, random

SRC = "/workspace/fusion1/data/clean_knowledge/knowledge_clean.jsonl"
OUT = "/workspace/fusion1/data/clean_knowledge/knowledge_300m.jsonl"
CHAR_BUDGET = 285_000_000  # fineweb portion; +~14M textbook/classical = ~300M

NOISE = re.compile(
    r"(编辑词条|获取\d+个金币|本词条.*?无参考资料|欢迎各位|来源[:：]|相关阅读|"
    r"责任编辑|审稿|百度百科|搜狗百科|免责声明|广告|download|扫码关注|"
    r"点击上方|版权归.*?所有|未经授权|转载请注明|作者[:：].*?来源)"
)
# positive educational/knowledge markers -> boost
GOOD = re.compile(r"(是指|指的是|是一种|定义为|称为|公元前|公元\d|年是|位于|"
                  r"公式|定理|定律|原理|化学|物理|生物|数学|历史|地理|"
                  r"例如|比如|特点|性质|组成|结构|功能|意义)")


def quality(t):
    # simple intrinsic score: knowledge marker density minus noise
    return len(GOOD.findall(t)) / max(len(t), 1) * 1000 - (5 if NOISE.search(t) else 0)


def main():
    books, classics, fineweb = [], [], []
    for line in open(SRC, encoding="utf-8"):
        d = json.loads(line)
        s = d["source"]
        if s == "textbook":
            books.append(d)
        elif s == "classical":
            classics.append(d)
        else:
            if NOISE.search(d["text"]):
                continue  # drop residual noise
            fineweb.append(d)

    print(f"pool: textbook={len(books)} classical={len(classics)} fineweb={len(fineweb)}", flush=True)
    # rank fineweb by quality desc, keep high-quality ones first
    fineweb.sort(key=lambda d: quality(d["text"]), reverse=True)

    kept, chars = [], 0
    for d in fineweb:
        if chars + len(d["text"]) > CHAR_BUDGET:
            break
        kept.append(d)
        chars += len(d["text"])

    allrec = books + classics + kept
    random.seed(20261218)
    random.shuffle(allrec)
    total = sum(len(d["text"]) for d in allrec)
    with open(OUT, "w", encoding="utf-8") as f:
        for d in allrec:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[done] kept fineweb={len(kept)} ({chars/1e6:.1f}M chars) "
          f"+ textbook {sum(len(d['text']) for d in books)/1e6:.1f}M "
          f"+ classical {sum(len(d['text']) for d in classics)/1e6:.1f}M", flush=True)
    print(f"total {len(allrec)} recs, {total/1e6:.1f}M chars -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
