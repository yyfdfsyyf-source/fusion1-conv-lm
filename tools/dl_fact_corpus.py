#!/usr/bin/env python3
"""并发分段下载 fact_cn_corpus.tgz（GitHub 单连接限速，用 Range 多线程加速）。"""
import os, sys, time, hashlib, concurrent.futures as cf
import requests

URL = "https://github.com/yyfdfsyyf-source/fusion1-conv-lm/releases/download/v0.3-fact-corpus/fact_cn_corpus.tgz"
OUT = "/workspace/fact_cn_corpus.tgz"
EXPECT_SHA = "f62b73f8b51b5beb2edbb1ddf3a17bd43d50f6ec068238c5314a370ccc50e5c5"
TOTAL = 72228817
NTHREAD = 32
CHUNK = (TOTAL + NTHREAD - 1) // NTHREAD


def fetch(seg):
    start = seg * CHUNK
    end = min(start + CHUNK - 1, TOTAL - 1)
    part = f"{OUT}.part{seg:03d}"
    # 断点续传：已有分片则跳过已完成
    have = os.path.getsize(part) if os.path.exists(part) else 0
    want = end - start + 1
    if have == want:
        return seg, have, "cached"
    s = start + have
    for attempt in range(6):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={s}-{end}"},
                             timeout=(20, 120), stream=True)
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            mode = "ab" if have else "wb"
            with open(part, mode) as f:
                for b in r.iter_content(65536):
                    if b:
                        f.write(b)
                        have += len(b)
            r.close()
            if have == want:
                return seg, have, "ok"
        except Exception as e:
            s = start + have
            time.sleep(1 + attempt)
    return seg, have, f"INCOMPLETE want={want}"


def main():
    t0 = time.time()
    print(f"[dl] TOTAL={TOTAL} NTHREAD={NTHREAD} CHUNK={CHUNK}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=NTHREAD) as ex:
        futs = [ex.submit(fetch, i) for i in range(NTHREAD)]
        for f in cf.as_completed(futs):
            seg, have, st = f.result()
            print(f"  seg{seg:03d} {have:,} {st}", flush=True)
    # 拼接
    with open(OUT, "wb") as out:
        for i in range(NTHREAD):
            part = f"{OUT}.part{i:03d}"
            with open(part, "rb") as f:
                out.write(f.read())
    size = os.path.getsize(OUT)
    h = hashlib.sha256()
    with open(OUT, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    digest = h.hexdigest()
    print(f"[dl] size={size} sha256={digest}", flush=True)
    print(f"[dl] SHA_OK={digest == EXPECT_SHA} elapsed={time.time()-t0:.0f}s", flush=True)
    if digest != EXPECT_SHA:
        sys.exit(2)


if __name__ == "__main__":
    main()
