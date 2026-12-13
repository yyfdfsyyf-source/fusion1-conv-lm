"""Inference-side n-gram fact memory.

Small models should spend parameters on reasoning, not on memorising static
facts. Each fact is compiled into a chain of *anchored* variable-order n-grams:
the key starts at the subject and grows one token at a time, so lookup is
unambiguous (a shared suffix such as "的首都是" never collides) and the model is
forced through the whole object token by token.

Usage:
    mem = build_memory(tok)
    logits = mem.apply(ctx_ids, logits, boost=8.0, hard=False)
"""
from __future__ import annotations

# 结构化事实表：脚本生成，不经过模型，因此 100% 无幻觉
DEFAULT_FACTS: list[tuple[str, str, str]] = [
    ("中国的首都", "是", "北京"),
    ("日本的首都", "是", "东京"),
    ("法国的首都", "是", "巴黎"),
    ("英国的首都", "是", "伦敦"),
    ("美国的首都", "是", "华盛顿"),
    ("德国的首都", "是", "柏林"),
    ("俄罗斯的首都", "是", "莫斯科"),
    ("意大利的首都", "是", "罗马"),
    ("水的化学式", "是", "H2O"),
    ("二氧化碳的化学式", "是", "CO2"),
    ("光速", "约为", "每秒三十万公里"),
    ("一年", "有", "十二个月"),
    ("一周", "有", "七天"),
    ("1 加 1", "等于", "2"),
    ("2 加 3", "等于", "5"),
    ("12 加 35", "等于", "47"),
    ("9 乘 9", "等于", "81"),
    ("100 减 45", "等于", "55"),
    ("三角形内角和", "是", "180 度"),
    ("正方形", "有", "四条边"),
]


class NgramMemory:
    """Anchored variable-order n-gram table: key ids -> next token id."""

    def __init__(self, tok):
        self.tok = tok
        self.table: dict[tuple[int, ...], int] = {}
        self.max_n = 0
        self.hits = 0
        self.keys_by_len: dict[int, list[tuple[int, ...]]] = {}

    def add_fact(self, subject: str, relation: str, obj: str) -> None:
        subj = self.tok.encode(subject)
        head = subj + self.tok.encode(relation)
        tail = self.tok.encode(obj)
        # 关系段：主语完整后锁定关系词
        for i in range(len(subj), len(head)):
            self._add(tuple(head[:i]), head[i])
        # 宾语段：主语+关系+已生成宾语前缀，逐 token 锁定
        for j in range(len(tail)):
            self._add(tuple(head + tail[:j]), tail[j])

    def _add(self, keys: tuple[int, ...], nxt: int) -> None:
        self.table[keys] = nxt
        self.max_n = max(self.max_n, len(keys))
        self.keys_by_len.setdefault(len(keys), []).append(keys)

    def lookup(self, ids: list[int]) -> tuple[int | None, int]:
        for n in range(min(self.max_n, len(ids)), 0, -1):
            nxt = self.table.get(tuple(ids[-n:]))
            if nxt is not None:
                return nxt, n
        return None, 0

    def apply(self, ctx_ids: list[int], logits, boost: float = 8.0,
              hard: bool = False):
        """Bias (or hard-lock) the next token of a [B, V] logits tensor."""
        nxt, n = self.lookup(list(ctx_ids))
        if nxt is None:
            return logits
        self.hits += 1
        if hard:
            logits = logits.clone()
            logits[:, :] = float("-inf")
            logits[:, nxt] = 0.0
        else:
            logits = logits.clone()
            logits[:, nxt] += boost
        return logits


def build_memory(tok, facts=DEFAULT_FACTS) -> NgramMemory:
    mem = NgramMemory(tok)
    for s, r, o in facts:
        mem.add_fact(s, r, o)
    return mem


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/workspace/fusion1/src")
    from tokenizer import CharTokenizer

    tok = CharTokenizer.load()
    mem = build_memory(tok)
    print(f"[memory] ngrams={len(mem.table)} max_n={mem.max_n} facts={len(DEFAULT_FACTS)}")
    ids = tok.encode("中国的首都是")
    nxt, n = mem.lookup(ids)
    print("  '中国的首都是' ->", n, tok.decode([nxt]) if nxt is not None else None)
