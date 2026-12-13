"""Chinese synthetic data for post-training and probes.

Outputs (data/synthetic_cn/):
  sft.jsonl          Chinese instruction pairs: plain / CoT / draft / latent
  prefs.jsonl        chosen vs rejected pairs for DPO
  rl_prompts.jsonl   prompts + gold answers for GRPO / RLVR
  rag_eval.jsonl     context/question/answer with fictional facts
  tool_eval.jsonl    arithmetic expressions for constrained tool use
  grokking_train.jsonl / grokking_test.jsonl   modular addition mod 97

All tasks are programmatically verifiable, so no LLM judge is needed.
"""
from __future__ import annotations

import json
import os
import random

ROOT = "/workspace/fusion1"
OUT = os.path.join(ROOT, "data", "synthetic_cn")
P = 97
CN_NUM = "零一二三四五六七八九"


def fq(q: str) -> str:
    return f"<|user|>{q}<|assistant|>"


def eos(s: str) -> str:
    return s + "<|endoftext|>"


def math_pairs(n: int, rng: random.Random):
    for _ in range(n):
        kind = rng.choice(["add", "sub", "mul", "chain"])
        if kind == "add":
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            q = f"计算 {a} + {b} 等于多少？"
            steps = [f"{a} + {b} = {a + b}"]
            ans = a + b
        elif kind == "sub":
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            a, b = max(a, b), min(a, b)
            q = f"计算 {a} - {b} 等于多少？"
            steps = [f"{a} - {b} = {a - b}"]
            ans = a - b
        elif kind == "mul":
            a, b = rng.randint(2, 19), rng.randint(2, 19)
            q = f"计算 {a} × {b} 等于多少？"
            steps = [f"{a} × {b} = {a * b}"]
            ans = a * b
        else:
            a, b, c = rng.randint(0, 30), rng.randint(0, 30), rng.randint(0, 30)
            q = f"计算 {a} + {b} - {c} 等于多少？"
            steps = [f"{a} + {b} = {a + b}", f"{a + b} - {c} = {a + b - c}"]
            ans = a + b - c
        yield q, steps, ans


WORDS = ["春天", "河流", "月亮", "花园", "学校", "医生", "森林", "城堡", "市集",
         "夏天", "冬天", "音乐", "铅笔", "行星", "银色", "橘子", "龙", "窗口",
         "山川", "故乡", "父亲", "母亲", "朋友", "书本", "灯笼", "江南", "长安"]


def char_pairs(n: int, rng: random.Random):
    for _ in range(n):
        t = rng.randrange(7)
        w = rng.choice(WORDS)
        if t == 0:
            q, a = f"把词语“{w}”倒过来写。", w[::-1]
        elif t == 1:
            q, a = f"“{w}”一共有几个字？", str(len(w))
        elif t == 2:
            q, a = f"“{w}”的第一个字是什么？", w[0]
        elif t == 3:
            q, a = f"“{w}”的最后一个字是什么？", w[-1]
        elif t == 4:
            x, y = rng.choice(WORDS), rng.choice(WORDS)
            q, a = f"“{x}”和“{y}”是同一个词吗？", "是" if x == y else "不是"
        elif t == 5:
            a1, b1 = rng.randint(0, 999), rng.randint(0, 999)
            q = f"{a1} 和 {b1} 哪个更大？"
            a = str(max(a1, b1))
        else:
            a1, b1 = rng.randint(1, 20), rng.randint(1, 20)
            q = f"{a1} 米等于多少厘米？"
            a = str(a1 * 100)
        yield q, [a], a


FACTS = [
    ("泽维亚", "首都", "马尔恩"), ("泽维亚", "货币", "卢马"),
    ("马尔恩", "河流", "奥斯特拉"), ("马尔恩", "建城", "1871"),
    ("凯尔沃拉", "首都", "朱诺"), ("凯尔沃拉", "货币", "凯尔"),
    ("朱诺", "河流", "塞拉"), ("朱诺", "建城", "1904"),
    ("德拉维亚", "首都", "佩尔"), ("德拉维亚", "货币", "德拉夫"),
    ("佩尔", "河流", "伊思"), ("佩尔", "建城", "1856"),
    ("诺尔伦德", "首都", "瓦斯科"), ("诺尔伦德", "货币", "诺尔"),
    ("瓦斯科", "河流", "芬恩"), ("瓦斯科", "建城", "1922"),
    ("塔里斯", "首都", "奎尔"), ("塔里斯", "货币", "塔尔"),
    ("奎尔", "河流", "奥林"), ("奎尔", "建城", "1889"),
    ("贝尔马拉", "首都", "科尔达"), ("贝尔马拉", "货币", "贝尔"),
    ("科尔达", "河流", "维伊"), ("科尔达", "建城", "1901"),
]


def rag_examples(n: int, rng: random.Random):
    for _ in range(n):
        facts = rng.sample(FACTS, 4)
        target = rng.choice(facts)
        ctx = "".join(f"{e}的{k}是{v}。" for e, k, v in facts)
        q = f"根据资料，{target[0]}的{target[1]}是什么？"
        yield ctx, q, target[2]


def make_instruct(n=6000, seed=31):
    """Constraint-following instructions with exact-match answers."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        t = rng.randrange(6)
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        w = rng.choice(WORDS)
        if t == 0:
            q = f"只输出数字，不要解释：{a} + {b} ="
            ans = str(a + b)
        elif t == 1:
            q = f"请把词语“{w}”重复两遍后输出。"
            ans = w + w
        elif t == 2:
            q = f"把这句话中的数字全部替换成#：第{a}章有{b}页。"
            ans = f"第#章有#页。"
        elif t == 3:
            q = f"以“答：”开头，回答{w}有几个字。"
            ans = f"答：{len(w)}"
        elif t == 4:
            q = f"只输出大写字母：hello"
            ans = "HELLO"
        else:
            items = rng.sample(WORDS, 3)
            q = "用顿号连接这三个词：" + "、".join(items)
            ans = "、".join(items)
        rows.append({"prompt": fq(q), "response": eos(ans), "task": "instruct", "answer": ans})
    return rows


TOOLS = ["calc", "convert", "lookup", "reverse"]


def make_tool_sft(n=6000, seed=37):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        tool = rng.choice(TOOLS)
        if tool == "calc":
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            op = rng.choice(["+", "-", "×"])
            if op == "-":
                a, b = max(a, b), min(a, b)
                val = a - b
            elif op == "×":
                a, b = rng.randint(2, 19), rng.randint(2, 19)
                val = a * b
            else:
                val = a + b
            arg, res = f"{a}{op}{b}", str(val)
        elif tool == "convert":
            a = rng.randint(1, 99)
            unit = rng.choice([("米", "厘米", 100), ("小时", "分钟", 60), ("公斤", "克", 1000)])
            arg, res = f"{a}{unit[0]}->{unit[1]}", str(a * unit[2])
        elif tool == "lookup":
            e, k, v = rng.choice(FACTS)
            arg, res = f"{e}.{k}", v
        else:
            w = rng.choice(WORDS)
            arg, res = w, w[::-1]
        q = f"请调用 {tool} 工具处理：{arg}"
        r = f"<|tool|>{tool}:{arg}<|tool|>{res}"
        rows.append({"prompt": fq(q), "response": eos(r), "task": f"tool_{tool}", "answer": res})
    return rows


def load_excerpts(max_items=400):
    path = os.path.join(ROOT, "data", "clean_cn", "train.jsonl")
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_items:
                break
            o = json.loads(line)
            if 200 <= len(o["text"]) <= 600:
                out.append(o["text"])
    return out


def make_context(n=4000, seed=41):
    """Needle-in-context / copy / fill tasks built from real corpus excerpts."""
    rng = random.Random(seed)
    ex = load_excerpts()
    rows = []
    if not ex:
        return rows
    for _ in range(n):
        ctx = rng.choice(ex)
        e, k, v = rng.choice(FACTS)
        needle = f"【记录】{e}的{k}是{v}。"
        pos = rng.randint(0, len(ctx))
        long_ctx = (ctx[:pos] + needle + ctx[pos:])[:420]
        t = rng.randrange(3)
        if t == 0:
            q = f"根据上下文，{e}的{k}是什么？"
            ans = v
        elif t == 1:
            q = "请原样复述上下文中标记为【记录】的句子。"
            ans = needle
        else:
            sents = [s for s in ctx.replace("\n", "。").split("。") if len(s) >= 8]
            s = rng.choice(sents)
            cut = rng.randint(2, max(2, len(s) - 6))
            blank = s[cut:cut + 2]
            q = f"根据上下文填空：{s.replace(blank, '____', 1)}"
            ans = blank
        p = f"<|user|><|context|>{long_ctx}<|context|>{q}<|assistant|>"
        rows.append({"prompt": p, "response": eos(ans), "task": "context", "answer": ans})
    return rows


def make_coig_sft(max_rows=8000, max_chars=340):
    path = os.path.join(ROOT, "data", "raw_cn", "hf", "coig_cqia.jsonl")
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            ins = (o.get("instruction") or "").strip()
            inp = (o.get("input") or "").strip()
            out = (o.get("output") or "").strip()
            if not ins or not out or len(ins) + len(inp) + len(out) > max_chars:
                continue
            q = ins + ("\n" + inp if inp else "")
            rows.append({"prompt": fq(q), "response": eos(out), "task": "coig_inst", "answer": ""})
            if len(rows) >= max_rows:
                break
    return rows


def make_sft(n_math=14000, n_char=7000, n_rag=1500, n_tool=3000, seed=7):
    rng = random.Random(seed)
    rows = []
    for q, steps, ans in math_pairs(n_math, rng):
        f = rng.choice(["plain", "cot", "draft", "latent"])
        if f == "plain":
            r = str(ans)
        elif f == "cot":
            r = "<|think|>" + "；".join(steps) + "</|think|>" + str(ans)
        elif f == "draft":
            r = f"D: {ans} A: {ans}"
        else:
            r = "<|latent|>" * rng.randint(2, 4) + str(ans)
        rows.append({"prompt": fq(q), "response": eos(r), "task": f"math_{f}", "answer": str(ans)})
    for q, steps, ans in char_pairs(n_char, rng):
        f = rng.choice(["plain", "cot", "draft"])
        if f == "cot":
            r = "<|think|>" + steps[0] + "</|think|>" + ans
        elif f == "draft":
            r = f"D: {ans} A: {ans}"
        else:
            r = ans
        rows.append({"prompt": fq(q), "response": eos(r), "task": f"char_{f}", "answer": str(ans)})
    for ctx, q, ans in rag_examples(n_rag, rng):
        r = f"<|context|>{ctx}</|context|>{ans}"
        rows.append({"prompt": fq(q), "response": eos(r), "task": "rag", "answer": ans})
    for _ in range(n_tool):
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        op = rng.choice(["+", "-", "×"])
        if op == "-":
            a, b = max(a, b), min(a, b)
            val = a - b
        elif op == "×":
            a, b = rng.randint(2, 19), rng.randint(2, 19)
            val = a * b
        else:
            val = a + b
        expr = f"{a}{op}{b}"
        q = f"请调用计算工具求 {expr} 的值。"
        r = f"<|tool|>{expr}<|tool|>{val}"
        rows.append({"prompt": fq(q), "response": eos(r), "task": "tool", "answer": str(val)})
    rows.extend(make_instruct(6000))
    rows.extend(make_tool_sft(6000))
    rows.extend(make_context(4000))
    rows.extend(make_coig_sft(8000))
    rng.shuffle(rows)
    return rows


def make_prefs(n=4000, seed=11):
    rng = random.Random(seed)
    rows = []
    for q, steps, ans in math_pairs(n, rng):
        wrong = ans + rng.choice([-2, -1, 1, 2, 3, 10])
        if wrong < 0:
            wrong = ans + 1
        good = "<|think|>" + "；".join(steps) + "</|think|>" + str(ans)
        bad = "<|think|>" + steps[0].split("=")[0] + f"= {wrong}" + "</|think|>" + str(wrong)
        rows.append({"prompt": fq(q), "chosen": eos(good), "rejected": eos(bad), "answer": str(ans)})
    return rows


def make_rl(n=3000, seed=13):
    rng = random.Random(seed)
    rows = []
    for q, steps, ans in math_pairs(n // 2, rng):
        rows.append({"prompt": fq(q), "answer": str(ans), "type": "num"})
    for _ in range(n // 2):
        w = rng.choice(WORDS)
        rows.append({"prompt": fq(f"把词语“{w}”倒过来写。"), "answer": w[::-1], "type": "str"})
    rng.shuffle(rows)
    return rows


def make_tool(n=2000, seed=17):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        op = rng.choice(["+", "-", "*"])
        expr = f"{a}{op}{b}"
        ans = eval(expr)  # noqa: S307 - safe: only ints and +-*
        rows.append({"expression": expr, "answer": ans})
    return rows


def make_grokking(seed=19):
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(P) for b in range(P)]
    rng.shuffle(pairs)
    cut = int(len(pairs) * 0.5)
    tr = pairs[:cut]
    te = pairs[cut:]
    to_row = lambda a, b: {"a": a, "b": b, "c": (a + b) % P,
                           "prompt": fq(f"{a}+{b} mod {P} = "), "answer": str((a + b) % P)}
    return [to_row(a, b) for a, b in tr], [to_row(a, b) for a, b in te]


def dump(name: str, rows: list[dict]):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[write] {name}: {len(rows):,}")


def main():
    os.makedirs(OUT, exist_ok=True)
    dump("sft.jsonl", make_sft())
    dump("prefs.jsonl", make_prefs())
    dump("rl_prompts.jsonl", make_rl())
    dump("tool_eval.jsonl", make_tool())
    dump("rag_eval.jsonl", [{"context": c, "question": q, "answer": a}
                            for c, q, a in rag_examples(800, random.Random(23))])
    tr, te = make_grokking()
    dump("grokking_train.jsonl", tr)
    dump("grokking_test.jsonl", te)


if __name__ == "__main__":
    main()
