"""Download Chinese corpus for Fusion-1.

Sources
-------
1. diancang.xyz  -> Chinese translations of world literature (外国名著)
                    and Republican-era literary fiction / old translations (文学艺术)
2. HF mirror     -> flowerone/chinese-classical-corpus (classical Chinese, CC0)
3. HF mirror     -> m-a-p/COIG-CQIA (modern Chinese: zhihu, douban, poetry, ...)

All output goes to data/raw_cn/ as JSONL with fields {text, source, title, ...}.

Usage:
    python3 src/download_cn_corpus.py scrape --books 24
    python3 src/download_cn_corpus.py hf --coig-mb 120 --classical-mb 60
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "/workspace/fusion1"
RAW = os.path.join(ROOT, "data", "raw_cn")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
BASE = "https://www.diancang.xyz"

CATEGORIES = {
    "foreign": f"{BASE}/waiguomingzhu/",
    "literary": f"{BASE}/wenxueyishu/",
}


def get(url: str, retries: int = 3, timeout: int = 30) -> str:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            return data.decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


RE_BOOK = re.compile(r'href="(https://www\.diancang\.xyz/(?:waiguomingzhu|wenxueyishu)/(\d+)/)"[^>]*>(.*?)</a>', re.S)
RE_CHAPTER = re.compile(r'href="(https://www\.diancang\.xyz/[a-z]+/\d+/(\d+)\.html)"[^>]*>(.*?)</a>', re.S)
RE_TITLE = re.compile(r"<title>(.*?)</title>", re.S)
RE_AUTHOR = re.compile(r'<a href="[^"]*/renwu/\d+/">([^<]{1,30})</a>')


def strip_tags(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s).strip()


def list_books(cat: str, pages: int = 2) -> list[tuple[str, str]]:
    out: dict[str, str] = {}
    for p in range(1, pages + 1):
        url = CATEGORIES[cat] if p == 1 else CATEGORIES[cat].rstrip("/") + f"/index_{p}.html"
        try:
            h = get(url)
        except RuntimeError as e:
            print(f"[warn] {e}")
            continue
        for m in RE_BOOK.finditer(h):
            bid, title = m.group(2), strip_tags(m.group(3))
            if not title or len(title) > 40:
                continue
            out[bid] = title
        time.sleep(0.3)
    return list(out.items())


def parse_book(book_html: str):
    t = RE_TITLE.search(book_html)
    title = strip_tags(t.group(1)).split("_")[0] if t else ""
    author = ""
    m = RE_AUTHOR.search(book_html)
    if m:
        author = strip_tags(m.group(1))
    chapters = []
    seen = set()
    for mm in RE_CHAPTER.finditer(book_html):
        url, cid, name = mm.group(1), mm.group(2), strip_tags(mm.group(3))
        if cid in seen:
            continue
        seen.add(cid)
        chapters.append((url, name))
    return title, author, chapters


RE_CONTENT_OPEN = re.compile(r'<div id="content"([^>]*)>', re.I)


def _extract_div(h: str, start: int) -> str:
    """Return inner HTML of the div whose opening tag ends at `start`."""
    depth = 1
    i = start
    while depth > 0:
        nd = h.find("<div", i)
        cd = h.find("</div>", i)
        if cd < 0:
            return h[start:]
        if nd != -1 and nd < cd:
            depth += 1
            i = nd + 4
        else:
            depth -= 1
            i = cd + 6
    return h[start:i - 6]


def parse_chapter(h: str) -> str:
    best = ""
    for m in RE_CONTENT_OPEN.finditer(h):
        attrs = m.group(1)
        if "display:none" in attrs.replace(" ", ""):
            continue
        block = _extract_div(h, m.end())
        paras = re.findall(r"<p[^>]*>(.*?)</p>", block, re.S)
        if paras:
            text = "\n".join(html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in paras)
        else:
            text = re.sub(r"<br\s*/?>", "\n", block)
            text = html.unescape(re.sub(r"<[^>]+>", "", text))
        text = re.sub(r"&[a-z]+;", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > len(best):
            best = text
    return best


def scrape_book(bid: str, title_hint: str, cat: str, max_chapters: int) -> dict:
    book_url = f"{BASE}/{cat}/{bid}/"
    try:
        bh = get(book_url)
    except RuntimeError as e:
        print(f"[fail book] {e}")
        return {}
    title, author, chapters = parse_book(bh)
    title = title or title_hint
    chapters = chapters[:max_chapters]
    docs = []
    for url, name in chapters:
        try:
            ch = get(url)
        except RuntimeError as e:
            print(f"[fail ch] {e}")
            continue
        text = parse_chapter(ch)
        if len(text) < 200:
            continue
        docs.append({"text": text, "source": f"diancang_{cat}", "title": title,
                     "author": author, "chapter": name, "url": url})
        time.sleep(random.uniform(0.15, 0.35))
    print(f"[book] {title} ({author}) chapters={len(docs)}")
    return {"id": bid, "title": title, "author": author, "cat": cat, "docs": docs}


def run_scrape(n_books: int, max_chapters: int, workers: int):
    os.makedirs(os.path.join(RAW, "diancang"), exist_ok=True)
    picks: list[tuple[str, str, str]] = []   # bid, title, cat
    # foreign literature first (world classics in translation)
    for bid, t in list_books("foreign", pages=2)[: max(1, n_books * 2 // 3)]:
        picks.append((bid, t, "waiguomingzhu"))
    for bid, t in list_books("literary", pages=1)[: max(1, n_books - len(picks))]:
        picks.append((bid, t, "wenxueyishu"))
    print(f"[plan] {len(picks)} books: {[p[1] for p in picks][:10]} ...")
    stats = {"books": 0, "chapters": 0, "chars": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(scrape_book, b, t, c, max_chapters): (b, t, c) for b, t, c in picks}
        for f in as_completed(futs):
            res = f.result()
            if not res or not res["docs"]:
                continue
            path = os.path.join(RAW, "diancang", f"{res['cat']}_{res['id']}.jsonl")
            with open(path, "w", encoding="utf-8") as fo:
                for d in res["docs"]:
                    fo.write(json.dumps(d, ensure_ascii=False) + "\n")
            stats["books"] += 1
            stats["chapters"] += len(res["docs"])
            stats["chars"] += sum(len(d["text"]) for d in res["docs"])
    print("[scrape done]", stats)
    with open(os.path.join(RAW, "scrape_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def probe_book(bid: str, title_hint: str, cat: str) -> tuple[int, str, str]:
    try:
        bh = get(f"{BASE}/{cat}/{bid}/")
    except RuntimeError:
        return 0, title_hint, ""
    title, author, chapters = parse_book(bh)
    return len(chapters), title or title_hint, author


def run_probe_scrape(pages: int, min_chapters: int, max_books: int,
                     max_chapters: int, workers: int):
    os.makedirs(os.path.join(RAW, "diancang"), exist_ok=True)
    picks: dict[str, tuple[str, str]] = {}
    for cat, key in (("foreign", "waiguomingzhu"), ("literary", "wenxueyishu")):
        pages_use = pages if cat == "foreign" else min(pages, 3)
        for bid, t in list_books(cat, pages=pages_use):
            if os.path.exists(os.path.join(RAW, "diancang", f"{key}_{bid}.jsonl")):
                continue
            picks[bid] = (t, key)
    print(f"[probe] {len(picks)} candidate books")
    good = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(probe_book, b, t, c): b for b, (t, c) in picks.items()}
        for f in as_completed(futs):
            n, title, author = f.result()
            if n >= min_chapters:
                good.append((futs[f], title, author, n))
    good.sort(key=lambda x: -x[3])
    good = good[:max_books]
    print(f"[probe] selected {len(good)} books: {[(g[1], g[3]) for g in good][:15]}")
    stats = {"books": 0, "chapters": 0, "chars": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for g in good:
            cat = picks[g[0]][1]
            futs[ex.submit(scrape_book, g[0], g[1], cat, max_chapters)] = g
        for f in as_completed(futs):
            res = f.result()
            if not res or not res["docs"]:
                continue
            path = os.path.join(RAW, "diancang", f"{res['cat']}_{res['id']}.jsonl")
            with open(path, "w", encoding="utf-8") as fo:
                for d in res["docs"]:
                    fo.write(json.dumps(d, ensure_ascii=False) + "\n")
            stats["books"] += 1
            stats["chapters"] += len(res["docs"])
            stats["chars"] += sum(len(d["text"]) for d in res["docs"])
    print("[probe scrape done]", stats)
    with open(os.path.join(RAW, "scrape_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def stream_download(url: str, out_path: str, max_mb: int):
    """Download up to max_mb, keep only complete lines."""
    tmp = out_path + ".part"
    n = 0
    limit = max_mb * 1024 * 1024
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while n < limit:
            chunk = r.read(min(1 << 20, limit - n))
            if not chunk:
                break
            f.write(chunk)
            n += len(chunk)
    # trim incomplete last line
    with open(tmp, "rb") as f:
        data = f.read()
    cut = data.rfind(b"\n")
    if cut > 0:
        data = data[: cut + 1]
    with open(out_path, "wb") as f:
        f.write(data)
    os.remove(tmp)
    print(f"[hf] {os.path.basename(out_path)} {len(data)/1e6:.1f} MB")


def run_hf(classical_mb: int, coig_mb: int, translate_mb: int):
    os.makedirs(os.path.join(RAW, "hf"), exist_ok=True)
    jobs = []
    if classical_mb:
        jobs.append((
            "https://hf-mirror.com/datasets/flowerone/chinese-classical-corpus/resolve/main/corpus.jsonl",
            os.path.join(RAW, "hf", "classical_corpus.jsonl"), classical_mb))
    if translate_mb:
        jobs.append((
            "https://hf-mirror.com/datasets/flowerone/chinese-classical-corpus/resolve/main/translate.jsonl",
            os.path.join(RAW, "hf", "classical_translate.jsonl"), translate_mb))
    if coig_mb:
        jobs.append((
            "https://hf-mirror.com/datasets/m-a-p/COIG-CQIA/resolve/main/COIG-CQIA-full.jsonl",
            os.path.join(RAW, "hf", "coig_cqia.jsonl"), coig_mb))
    for url, path, mb in jobs:
        try:
            stream_download(url, path, mb)
        except Exception as e:  # noqa: BLE001
            print(f"[fail hf] {url}: {e}")


def run_wiki(max_mb: int = 70):
    """Stream the Chinese Wikipedia JSON array into JSONL without loading it all."""
    import ijson
    os.makedirs(os.path.join(RAW, "hf"), exist_ok=True)
    url = ("https://hf-mirror.com/datasets/0xDing/wikipedia-cn-20230720-filtered/"
           "resolve/main/wikipedia-cn-20230720-filtered.json")
    path = os.path.join(RAW, "hf", "wiki_zh.jsonl")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    n = nbytes = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "w", encoding="utf-8") as f:
        for item in ijson.items(r, "item"):
            t = item.get("completion", "")
            if len(t) < 200:
                continue
            title = t.split("\n", 1)[0][:60]
            f.write(json.dumps({"text": t, "title": title, "source": "wikipedia.zh2307"},
                               ensure_ascii=False) + "\n")
            n += 1
            nbytes += len(t.encode("utf-8"))
            if nbytes >= max_mb * 1024 * 1024:
                break
    print(f"[wiki] docs={n} {nbytes/1e6:.1f} MB -> {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scrape")
    s.add_argument("--books", type=int, default=24)
    s.add_argument("--max-chapters", type=int, default=60)
    s.add_argument("--workers", type=int, default=4)
    h = sub.add_parser("hf")
    h.add_argument("--classical-mb", type=int, default=60)
    h.add_argument("--coig-mb", type=int, default=120)
    h.add_argument("--translate-mb", type=int, default=120)
    p = sub.add_parser("probe")
    p.add_argument("--pages", type=int, default=8)
    p.add_argument("--min-chapters", type=int, default=4)
    p.add_argument("--max-books", type=int, default=30)
    p.add_argument("--max-chapters", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    w = sub.add_parser("wiki")
    w.add_argument("--mb", type=int, default=70)
    a = ap.parse_args()
    if a.cmd == "scrape":
        run_scrape(a.books, a.max_chapters, a.workers)
    elif a.cmd == "probe":
        run_probe_scrape(a.pages, a.min_chapters, a.max_books, a.max_chapters, a.workers)
    elif a.cmd == "wiki":
        run_wiki(a.mb)
    else:
        run_hf(a.classical_mb, a.coig_mb, a.translate_mb)


if __name__ == "__main__":
    main()
