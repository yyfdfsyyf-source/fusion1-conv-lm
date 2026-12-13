"""Grokking probe: modular addition mod 97 on a tiny Fusion-1.

Trains on 50% of all (a,b) pairs and tracks train/test accuracy to expose
delayed generalisation (grokking).

Usage:
    python3 src/grokking.py --steps 2500
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F

from model import Config, build_model
from tokenizer import CharTokenizer

ROOT = "/workspace/fusion1"
SYN = os.path.join(ROOT, "data", "synthetic_cn")
RES = os.path.join(ROOT, "results")


def load_rows(name, tok, seq=16):
    xs, ys = [], []
    with open(os.path.join(SYN, name), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            p = tok.encode(o["prompt"])
            full = p + tok.encode(o["answer"])
            if len(full) > seq:
                full = full[-seq:]
            x = full[:-1]
            y = full[1:]
            xs.append(x)
            ys.append(y)
    X = torch.full((len(xs), seq - 1), tok.stoi["<pad>"], dtype=torch.long)
    Y = torch.full((len(ys), seq - 1), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X, Y


@torch.no_grad()
def accuracy(model, X, Y, bs=512):
    model.eval()
    correct = total = 0
    for i in range(0, len(X), bs):
        xb, yb = X[i:i + bs], Y[i:i + bs]
        logits = model(xb, targets=yb)["logits"][:, :-1]
        yb = yb[:, 1:]
        m = yb != -100
        pred = logits.argmax(-1)
        correct += int((pred[m] == yb[m]).sum())
        total += int(m.sum())
    model.train()
    return correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    tok = CharTokenizer.load()
    Xtr, Ytr = load_rows("grokking_train.jsonl", tok)
    Xte, Yte = load_rows("grokking_test.jsonl", tok)
    cfg = Config(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=2,
                 n_kv_heads=1, head_dim=32, ffn_hidden=128, max_seq=16,
                 use_moe=False, use_mtp=False, use_hyper=False, attn_type="gqa")
    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.98))
    rng = random.Random(0)
    hist = []
    for step in range(a.steps):
        idx = [rng.randrange(len(Xtr)) for _ in range(a.batch)]
        xb, yb = Xtr[idx], Ytr[idx]
        out = model(xb, targets=yb)
        loss = out["lm_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == a.steps - 1:
            tr = accuracy(model, Xtr[:1024], Ytr[:1024])
            te = accuracy(model, Xte[:1024], Yte[:1024])
            rec = {"step": step, "loss": round(float(loss), 4),
                   "train_acc": round(tr, 3), "test_acc": round(te, 3)}
            hist.append(rec)
            print(f"[grok] {rec}")
    with open(os.path.join(RES, "grokking.json"), "w") as f:
        json.dump({"config": cfg.__dict__, "steps": a.steps, "history": hist,
                   "final_train": hist[-1]["train_acc"], "final_test": hist[-1]["test_acc"]},
                  f, ensure_ascii=False, indent=2)
    print("[done] results/grokking.json")


if __name__ == "__main__":
    main()
