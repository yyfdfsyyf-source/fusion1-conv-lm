"""Generate clean, verifiable synthetic data for post-training and probes.

Outputs (data/synthetic/):
  sft.jsonl          prompt/response pairs: plain, CoT, Chain-of-Draft, Coconut-latent
  prefs.jsonl        chosen vs rejected for DPO
  rl_prompts.jsonl   prompts + gold answers for GRPO/RLVR
  rag_eval.jsonl     context/question/answer for RAG
  tool_eval.jsonl    expression/answer for constrained tool use
  grokking_train.jsonl / grokking_test.jsonl   modular addition mod 97
"""
from __future__ import annotations

import json
import os
import random

ROOT = "/workspace/fusion1"
OUT = os.path.join(ROOT, "data", "synthetic")
P = 97


def prompt(q: str) -> str:
    return f"<|user|>{q}<|assistant|>"


def eos(s: str) -> str:
    return s + "<|endoftext|>"


def math_pairs(n: int, rng: random.Random):
    for _ in range(n):
        kind = rng.choice(["add", "sub", "mul", "chain"])
        if kind == "add":
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            q, steps, ans = f"What is {a} + {b}?", [f"{a} + {b} = {a+b}"], a + b
        elif kind == "sub":
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            a, b = max(a, b), min(a, b)
            q, steps, ans = f"What is {a} - {b}?", [f"{a} - {b} = {a-b}"], a - b
        elif kind == "mul":
            a, b = rng.randint(0, 12), rng.randint(0, 12)
            q, steps, ans = f"What is {a} * {b}?", [f"{a} * {b} = {a*b}"], a * b
        else:
            a, b, c = rng.randint(0, 30), rng.randint(0, 30), rng.randint(0, 30)
            q = f"What is {a} + {b} - {c}?"
            steps = [f"{a} + {b} = {a+b}", f"{a+b} - {c} = {a+b-c}"]
            ans = a + b - c
        yield q, steps, ans


def instruction_pairs(n: int, rng: random.Random):
    words = ["strawberry", "banana", "apple", "mountain", "river", "garden", "window",
             "pencil", "planet", "silver", "orange", "dragon", "forest", "castle",
             "market", "doctor", "school", "summer", "winter", "music"]
    for _ in range(n):
        t = rng.randrange(6)
        w = rng.choice(words)
        if t == 0:
            q, a = f'Reverse the word "{w}".', w[::-1]
        elif t == 1:
            q, a = f'How many letters are in the word "{w}"?', str(len(w))
        elif t == 2:
            q, a = f'What is the first letter of "{w}"?', w[0].upper()
        elif t == 3:
            q, a = f'What is the last letter of "{w}"?', w[-1].upper()
        elif t == 4:
            q, a = f'Write the word "{w}" in uppercase.', w.upper()
        else:
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            q = f"Which is larger, {a} or {b}?"
            a = str(max(a, b))
        yield q, [a], a


FACTS = [
    ("Zorvia", "capital", "Marn"), ("Zorvia", "currency", "luma"),
    ("Marn", "river", "Ostra"), ("Marn", "founded", "1871"),
    ("Kelvora", "capital", "Juno"), ("Kelvora", "currency", "kel"),
    ("Juno", "river", "Sella"), ("Juno", "founded", "1904"),
    ("Dravia", "capital", "Pell"), ("Dravia", "currency", "drav"),
    ("Pell", "river", "Ith"), ("Pell", "founded", "1856"),
    ("Norlund", "capital", "Vask"), ("Norlund", "currency", "nor"),
    ("Vask", "river", "Fenn"), ("Vask", "founded", "1922"),
    ("Taris", "capital", "Quell"), ("Taris", "currency", "tar"),
    ("Quell", "river", "Orin"), ("Quell", "founded", "1889"),
    ("Belmara", "capital", "Corda"), ("Belmara", "currency", "bel"),
    ("Corda", "river", "Vey"), ("Corda", "founded", "1901"),
]


def rag_examples(n: int, rng: random.Random):
    for _ in range(n):
        facts = rng.sample(FACTS, 4)
        target = rng.choice(facts)
        ctx = " ".join(f"The {k} of {e} is {v}." for e, k, v in facts)
        q = f"What is the {target[1]} of {target[0]}?"
        yield ctx, q, target[2]


def make_sft(n_math: int = 12000, n_inst: int = 6000, n_rag: int = 1500, seed: int = 7):
    rng = random.Random(seed)
    rows = []
    formats = ["plain", "cot", "draft", "latent"]
    for q, steps, ans in math_pairs(n_math, rng):
        f = rng.choice(formats)
        if f == "plain":
            r = str(ans)
        elif f == "cot":
            r = "<|think|>" + " ".join(steps) + "</|think|>" + str(ans)
        elif f == "draft":
            r = "D: " + str(ans) + " A: " + str(ans)
        else:
            r = "<|latent|>" * rng.randint(2, 4) + str(ans)
        rows.append({"prompt": prompt(q), "response": eos(r), "task": f"math_{f}", "answer": str(ans)})
    for q, steps, ans in instruction_pairs(n_inst, rng):
        f = rng.choice(["plain", "cot", "draft"])
        if f == "cot":
            r = "<|think|>" + " ".join(steps) + "</|think|>" + str(ans)
        elif f == "draft":
            r = "D: " + str(ans) + " A: " + str(ans)
        else:
            r = str(ans)
        rows.append({"prompt": prompt(q), "response": eos(r), "task": f"inst_{f}", "answer": str(ans)})
    for ctx, q, ans in rag_examples(n_rag, rng):
        p = f"<|context|>{ctx}<|user|>{q}<|assistant|>"
        rows.append({"prompt": p, "response": eos(str(ans)), "task": "rag", "answer": str(ans)})
    rng.shuffle(rows)
    return rows


def make_prefs(rows, seed=11):
    rng = random.Random(seed)
    out = []
    for r in rows:
        if not r["task"].startswith(("math", "inst")):
            continue
        try:
            ans = int(r["answer"])
        except ValueError:
            continue
        delta = rng.choice([-3, -2, -1, 1, 2, 3])
        wrong = str(ans + delta)
        chosen = r["response"]
        rejected = eos(wrong)
        out.append({"prompt": r["prompt"], "chosen": chosen, "rejected": rejected,
                    "task": r["task"], "answer": str(ans)})
    return out


def make_rl(n=3000, seed=13):
    rng = random.Random(seed)
    out = []
    for q, _, ans in math_pairs(n, rng):
        out.append({"prompt": prompt(q), "answer": str(ans), "task": "math"})
    return out


def make_tool(n=400, seed=17):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        op = rng.choice(["+", "-", "*"])
        expr = f"{a}{op}{b}"
        ans = eval(expr)
        out.append({"expression": expr, "answer": ans})
    return out


def make_grokking(seed=19):
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(P) for b in range(P)]
    rng.shuffle(pairs)
    n_test = int(0.15 * len(pairs))
    test, train = pairs[:n_test], pairs[n_test:]
    def dump(path, items):
        with open(path, "w") as f:
            for a, b in items:
                f.write(json.dumps({"prompt": f"{a}+{b}=", "answer": str((a + b) % P)}) + "\n")
    dump(os.path.join(OUT, "grokking_train.jsonl"), train)
    dump(os.path.join(OUT, "grokking_test.jsonl"), test)
    return len(train), len(test)


def main():
    os.makedirs(OUT, exist_ok=True)
    sft = make_sft()
    prefs = make_prefs(sft)
    rl = make_rl()
    tool = make_tool()
    rag = [{"context": c, "question": q, "answer": a, "prompt": f"<|context|>{c}<|user|>{q}<|assistant|>",
            "response": eos(a)} for c, q, a in rag_examples(600, random.Random(23))]
    for name, rows in [("sft", sft), ("prefs", prefs), ("rl_prompts", rl), ("tool_eval", tool), ("rag_eval", rag)]:
        with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[write] {name}: {len(rows)}")
    tr, te = make_grokking()
    print(f"[write] grokking train={tr} test={te}")


if __name__ == "__main__":
    main()
