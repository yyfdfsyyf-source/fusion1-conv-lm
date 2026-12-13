"""Chinese character-level tokenizer + binary packing for Fusion-1.

Design
------
A 6000-symbol character vocabulary is a good fit for a tiny Chinese model:
- no fertility loss on rare names / classical Chinese
- no out-of-vocabulary blowup for world-literature translations
- trivially invertible, so generation can be inspected directly

Special tokens cover the chat / reasoning / RAG / diffusion-mask protocols.

Usage:
    python3 src/tokenizer.py
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import numpy as np

ROOT = "/workspace/fusion1"
CLEAN = os.path.join(ROOT, "data", "clean_cn")
TOK_PATH = os.path.join(ROOT, "data", "tokenizer_cn.json")

SPECIAL = [
    "<pad>", "<bos>", "<eos>", "<unk>", "<|endoftext|>",
    "<|user|>", "<|assistant|>", "<|think|>", "</|think|>",
    "<|latent|>", "<|mask|>", "<|context|>", "<|tool|>", "<|system|>",
]
MIN_FREQ = 2
_SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")


class CharTokenizer:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}
        self.unk_id = self.stoi["<unk>"]
        self.eos_id = self.stoi["<|endoftext|>"]

    @classmethod
    def load(cls, path: str = TOK_PATH) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["itos"])

    def save(self, path: str = TOK_PATH):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "char", "itos": self.itos}, f, ensure_ascii=False)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        for part in _SPECIAL_RE.split(text):
            if not part:
                continue
            if part in self.stoi and part.startswith("<|"):
                ids.append(self.stoi[part])
            else:
                ids.extend(self.stoi.get(c, self.unk_id) for c in part)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))


def build_vocab(vocab_size: int = 6000, sample_mb: float = 600) -> CharTokenizer:
    cnt: Counter[str] = Counter()
    used = 0
    limit = sample_mb * 1024 * 1024
    with open(os.path.join(CLEAN, "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            cnt.update(text)
            used += len(text.encode("utf-8"))
            if used >= limit:
                break
    # keep specials first, then most frequent chars
    chars = [c for c, n in cnt.most_common() if n >= MIN_FREQ and c not in SPECIAL]
    chars = chars[: max(0, vocab_size - len(SPECIAL))]
    itos = SPECIAL + sorted(chars, key=lambda c: (-cnt[c], c))
    return CharTokenizer(itos)


def encode_corpus(tok: CharTokenizer, split: str) -> int:
    out = os.path.join(CLEAN, f"{split}.bin")
    n = 0
    with open(os.path.join(CLEAN, f"{split}.jsonl"), encoding="utf-8") as f, \
            open(out, "wb") as w:
        for line in f:
            text = json.loads(line)["text"]
            ids = tok.encode(text)
            ids.append(tok.eos_id)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(w)
            n += len(arr)
    print(f"[pack] {split}: tokens={n:,} bytes={os.path.getsize(out)/1e6:.1f} MB")
    return n


def main():
    tok = build_vocab()
    tok.save()
    print("vocab", tok.vocab_size)
    stats = {}
    for split in ("train", "val", "test"):
        stats[split] = int(encode_corpus(tok, split))
    # coverage / fertility on validation
    total = unk = chars = 0
    with open(os.path.join(CLEAN, "val.jsonl"), encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            chars += len(t)
            total += len(t)
            unk += sum(1 for c in t if c not in tok.stoi)
    stats["val_chars"] = chars
    stats["val_unk_rate"] = unk / max(1, total)
    stats["chars_per_token"] = 1.0
    with open(os.path.join(CLEAN, "token_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
