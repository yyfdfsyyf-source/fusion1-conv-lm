"""Download the curated corpus slices from the HuggingFace mirror.

Sources:
  - BabyLM-2026-Strict-Small (MIT): 10M-word developmentally plausible mix
    (CHILDES, BNC spoken, Gutenberg, OpenSubtitles, Simple Wikipedia, Switchboard)
  - TinyStoriesV2-GPT4 validation split (CDLA-Sharing-1.0): simple narratives
  - Cosmopedia-100k shard 0 (Apache-2.0): synthetic K-12 style expository text
"""
import os
import sys
import time
import urllib.request

ROOT = "/workspace/fusion1/data/raw"
MIRROR = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"

FILES = [
    ("BabyLM-community/BabyLM-2026-Strict-Small", "childes.train.txt"),
    ("BabyLM-community/BabyLM-2026-Strict-Small", "bnc_spoken.train.txt"),
    ("BabyLM-community/BabyLM-2026-Strict-Small", "gutenberg.train.txt"),
    ("BabyLM-community/BabyLM-2026-Strict-Small", "open_subtitles.train.txt"),
    ("BabyLM-community/BabyLM-2026-Strict-Small", "simple_wiki.train.txt"),
    ("BabyLM-community/BabyLM-2026-Strict-Small", "switchboard.train.txt"),
    ("roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt"),
    ("HuggingFaceTB/cosmopedia-100k", "data/train-00000-of-00002.parquet"),
]


def download(repo, path, retries=3):
    out = os.path.join(ROOT, repo.split("/")[-1], path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = MIRROR.format(repo=repo, path=path)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fusion1-data/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers.get("Content-Length", 0))
                done = 0
                tmp = out + ".part"
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = 100.0 * done / total
                            print(f"\r{path} {done/1e6:7.1f}/{total/1e6:.1f} MB {pct:5.1f}%", end="")
                os.replace(tmp, out)
                print(f"\nOK {path} {done/1e6:.1f} MB")
                return True
        except Exception as e:
            print(f"\nretry {attempt} {path}: {type(e).__name__} {e}")
            time.sleep(2 * attempt)
    return False


def main():
    os.makedirs(ROOT, exist_ok=True)
    ok = 0
    for repo, path in FILES:
        if download(repo, path):
            ok += 1
    print(f"downloaded {ok}/{len(FILES)} files into {ROOT}")
    return 0 if ok == len(FILES) else 1


if __name__ == "__main__":
    sys.exit(main())
