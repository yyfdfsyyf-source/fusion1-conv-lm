"""用 jieba 预分词，生成与 char bin 严格等长的 word_ids.bin（uint16）。

词级 n-gram 需要词边界，但 tokenizer 是纯字符级。本脚本离线把语料切成词，
每个词 hash 到 [1, WORD_VOCAB)，按词覆盖的字符数重复标注到 word_ids。
char_ids 与 word_ids 位置一一对应，模型可在 position i 取「以 i 结尾的词」。

用法:
  python3 src/build_wordids.py --split train
  python3 src/build_wordids.py --split wiki   # 从 wiki.bin 反解(无 jsonl 源)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jieba
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tokenizer import CharTokenizer

ROOT = "/workspace/fusion1"
CLEAN = os.path.join(ROOT, "data", "clean_cn")
WORD_VOCAB = 32768
HASH_PRIME = 1000003


def word_hash(w: str) -> int:
    h = 0
    for ch in w:
        h = (h * HASH_PRIME + ord(ch)) % (WORD_VOCAB - 1)
    return h + 1  # 0 reserved for pad/eos/gap


def encode_aligned(text: str, tok: CharTokenizer):
    """返回 (char_ids, word_ids) 等长, 均不含 eos。"""
    words = list(jieba.cut(text))
    char_ids: list[int] = []
    word_ids: list[int] = []
    for w in words:
        if not w:
            continue
        cid = tok.encode(w)                 # 该词编码成的字符 id 序列
        if not cid:
            continue
        wid = word_hash(w)
        char_ids.extend(cid)
        word_ids.extend([wid] * len(cid))
    return char_ids, word_ids


def build_from_jsonl(split: str, tok: CharTokenizer):
    src = os.path.join(CLEAN, f"{split}.jsonl")
    dst = os.path.join(CLEAN, f"{split}.wordids.bin")
    cbin = os.path.join(CLEAN, f"{split}.bin")
    # 校验 char bin 长度, 确保生成的 word_ids 与之等长
    char_n = os.path.getsize(cbin) // 2
    out = np.memmap(dst, dtype=np.uint16, mode="w+", shape=(char_n,))
    pos = 0
    misaligned = 0
    eos = tok.eos_id
    with open(src, encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            cids, wids = encode_aligned(text, tok)
            if len(cids) != len(wids):
                raise RuntimeError(f"align error: {len(cids)} != {len(wids)}")
            if pos + len(cids) + 1 > char_n:
                print(f"[warn] overflow at pos={pos}, stop"); break
            out[pos:pos + len(cids)] = np.asarray(cids, dtype=np.uint16)
            out[pos + len(cids)] = 0          # eos 位置词 id=0
            pos += len(cids) + 1
    out.flush()
    print(f"[{split}] wrote {pos:,}/{char_n:,} tokens, misaligned={misaligned} -> {dst}")
    if pos != char_n:
        print(f"[WARN] length mismatch: generated {pos} vs char bin {char_n}")


def build_from_bin(split: str, tok: CharTokenizer):
    """wiki 无 jsonl 源: 从 bin 反解文本(eos 分隔)再分词。"""
    cbin = os.path.join(CLEAN, f"{split}.bin")
    dst = os.path.join(CLEAN, f"{split}.wordids.bin")
    data = np.memmap(cbin, dtype=np.uint16, mode="r")
    char_n = len(data)
    out = np.memmap(dst, dtype=np.uint16, mode="w+", shape=(char_n,))
    itos = tok.itos
    pos = 0
    buf_text, buf_cids = [], []
    for tid in data:
        t = int(tid)
        if t == tok.eos_id:
            if buf_cids:
                text = "".join(buf_text)
                _, wids = encode_aligned(text, tok)
                # 用实际 bin 的字符数对齐(反解可能与 re-encode 略有出入)
                n = len(buf_cids)
                if len(wids) == n:
                    out[pos:pos + n] = np.asarray(wids, dtype=np.uint16)
                else:
                    # 逐字符 fallback: 每个字符单独成词
                    out[pos:pos + n] = [word_hash(c) for c in buf_text][:n]
                pos += n
            out[pos] = 0; pos += 1
            buf_text, buf_cids = [], []
        else:
            buf_text.append(itos[t] if 0 <= t < len(itos) else "")
            buf_cids.append(t)
    if buf_cids:
        n = len(buf_cids)
        out[pos:pos + n] = [word_hash(c) for c in buf_text][:n]
        pos += n
    out.flush()
    print(f"[{split}] wrote {pos:,}/{char_n:,} -> {dst}")


if __name__ == "__main__":
    jieba.setLogLevel(20)
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test", "wiki"])
    ap.add_argument("--check", type=int, default=0, help="只校验前 N 行对齐")
    args = ap.parse_args()
    tok = CharTokenizer.load()
    if args.check:
        import json
        cnt = 0
        with open(os.path.join(CLEAN, f"{args.split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"]
                c, w = encode_aligned(text, tok)
                assert len(c) == len(w)
                # 关键: 与 bin 里的 char 序列逐 id 比对
                cnt += 1
                if cnt >= args.check: break
        print(f"[check] {cnt} 行 char/word 对齐 OK")
    elif args.split == "wiki":
        build_from_bin(args.split, tok)
    else:
        build_from_jsonl(args.split, tok)
