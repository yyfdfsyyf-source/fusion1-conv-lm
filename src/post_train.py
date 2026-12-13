"""Chinese post-training for Fusion-1: SFT -> DPO -> GRPO-lite (RLVR).

All rewards are exact-match on programmatically generated answers, no judge model.

Usage:
    python3 src/post_train.py --stage sft --steps 600
    python3 src/post_train.py --stage dpo --steps 300
    python3 src/post_train.py --stage grpo --steps 120
    python3 src/post_train.py --stage all
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, build_model
from tokenizer import CharTokenizer

ROOT = "/workspace/fusion1"
SYN = os.path.join(ROOT, "data", "synthetic_cn")
RES = os.path.join(ROOT, "results")
SEQ = 384


def load_model(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    cfg.max_seq = max(cfg.max_seq, SEQ)   # RoPE buffers are non-persistent; safe to extend
    m = build_model(cfg)
    m.load_state_dict(ck["model"])
    return m, cfg


def to_ids(tok, s: str) -> list[int]:
    return tok.encode(s)


def pad_batch(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = True
    return ids, mask


def sft_examples(tok, max_rows: int = 20000):
    rows = []
    with open(os.path.join(SYN, "sft.jsonl"), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            p = to_ids(tok, o["prompt"])
            r = to_ids(tok, o["response"])
            if len(p) + len(r) <= SEQ:
                rows.append((p, r, o["task"]))
            if len(rows) >= max_rows:
                break
    return rows


def sft_loss(model, tok, rows, batch: int, rng: random.Random):
    pad = tok.stoi["<pad>"]
    chunk = rng.sample(rows, min(batch, len(rows)))
    seqs, labels = [], []
    for p, r, _ in chunk:
        ids = p + r
        lab = [-100] * len(p) + r
        seqs.append(ids)
        labels.append(lab)
    x, m = pad_batch(seqs, pad)
    lab = torch.full_like(x, -100)
    for i, l in enumerate(labels):
        lab[i, :len(l)] = torch.tensor(l, dtype=torch.long)
    out = model(x, targets=lab)
    return out["loss"]


def run_sft(model, tok, steps: int, batch: int, lr: float, out_path: str):
    rows = sft_examples(tok)
    rng = random.Random(7)
    nrng = np.random.default_rng(7)
    train_data = np.memmap(os.path.join(ROOT, "data", "clean_cn", "train.bin"),
                           dtype=np.uint16, mode="r")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    model.train()
    hist = []
    t0 = time.time()
    for step in range(steps):
        loss = sft_loss(model, tok, rows, batch, rng)
        # replay a small pretraining batch to avoid catastrophic forgetting
        ix = nrng.integers(0, len(train_data) - 257, size=4)
        rx = torch.from_numpy(np.stack([np.asarray(train_data[i:i + 256], dtype=np.int64) for i in ix]))
        ry = torch.from_numpy(np.stack([np.asarray(train_data[i + 1:i + 257], dtype=np.int64) for i in ix]))
        loss = loss + 0.5 * model(rx, targets=ry)["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0:
            hist.append({"step": step, "loss": round(float(loss), 4)})
            print(f"[sft] {hist[-1]} speed={step / max(1e-9, time.time() - t0):.2f} it/s")
    torch.save({"model": model.state_dict(), "cfg": model.cfg.__dict__}, out_path)
    return hist


# ---------------------------------------------------------------------------
# DPO
# ---------------------------------------------------------------------------
def seq_logprob(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = model(x, targets=y)
    logits = out["logits"][:, :-1]
    tgt = y[:, 1:]
    valid = (tgt >= 0).float()
    lp = F.log_softmax(logits, -1).gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * valid).sum(-1)


def run_dpo(model, tok, steps: int, batch: int, lr: float, beta: float, out_path: str):
    ref = copy.deepcopy(model)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    data = []
    with open(os.path.join(SYN, "prefs.jsonl"), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            p = to_ids(tok, o["prompt"])
            c = to_ids(tok, o["chosen"])
            r = to_ids(tok, o["rejected"])
            if len(p) + max(len(c), len(r)) <= SEQ:
                data.append((p, c, r))
    rng = random.Random(11)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    hist = []
    for step in range(steps):
        chunk = rng.sample(data, min(batch, len(data)))
        seqs, labels = [], []
        for p, c, r in chunk:
            seqs.append(p + c)
            labels.append([-100] * len(p) + c)
            seqs.append(p + r)
            labels.append([-100] * len(p) + r)
        x, _ = pad_batch(seqs, tok.stoi["<pad>"])
        y = torch.full_like(x, -100)
        for i, l in enumerate(labels):
            y[i, :len(l)] = torch.tensor(l, dtype=torch.long)
        # move pad labels to eos-free -100 so logprob ignores them
        lp = seq_logprob(model, x, y)
        with torch.no_grad():
            lp_ref = seq_logprob(ref, x, y)
        lp_c, lp_r = lp[0::2], lp[1::2]
        ref_c, ref_r = lp_ref[0::2], lp_ref[1::2]
        margin = beta * ((lp_c - ref_c) - (lp_r - ref_r))
        loss = -F.logsigmoid(margin).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            acc = float((margin > 0).float().mean())
            hist.append({"step": step, "loss": round(float(loss), 4), "pref_acc": round(acc, 3)})
            print(f"[dpo] {hist[-1]}")
    torch.save({"model": model.state_dict(), "cfg": model.cfg.__dict__}, out_path)
    return hist


# ---------------------------------------------------------------------------
# GRPO-lite
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"-?\d+")


def extract_num(s: str) -> int | None:
    nums = NUM_RE.findall(s)
    return int(nums[-1]) if nums else None


@torch.no_grad()
def sample_completions(model, tok, prompts: list[str], g: int, max_new: int, temperature: float):
    model.eval()
    outs = []
    for p in prompts:
        ids = torch.tensor([to_ids(tok, p)], dtype=torch.long)
        for _ in range(g):
            gen = model.generate(ids, max_new_tokens=max_new, temperature=temperature, top_k=30)
            outs.append(tok.decode(gen[0].tolist()))
    model.train()
    return outs


def run_grpo(model, tok, steps: int, n_prompts: int, g: int, lr: float, out_path: str):
    ref = copy.deepcopy(model)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    data = []
    with open(os.path.join(SYN, "rl_prompts.jsonl"), encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    rng = random.Random(13)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    hist = []
    for step in range(steps):
        batch = rng.sample(data, n_prompts)
        prompts = [b["prompt"] for b in batch]
        texts = sample_completions(model, tok, prompts, g, max_new=20, temperature=0.9)
        rewards = []
        for i, t in enumerate(texts):
            b = batch[i // g]
            gen = t[len(prompts[i // g]):] if t.startswith(prompts[i // g]) else t
            if b.get("type") == "str":
                rewards.append(1.0 if b["answer"] in gen else 0.0)
            else:
                pred = extract_num(gen)
                rewards.append(1.0 if pred == int(b["answer"]) else 0.0)
        rewards = torch.tensor(rewards, dtype=torch.float)
        r = rewards.view(n_prompts, g)
        adv = (r - r.mean(-1, keepdim=True)) / (r.std(-1, keepdim=True) + 1e-6)
        adv_flat = adv.reshape(-1)
        # recompute logprob of sampled continuations (teacher forcing)
        losses = []
        for i, t in enumerate(texts):
            ids = to_ids(tok, t)
            if len(ids) < 3:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = torch.tensor([ids[1:]], dtype=torch.long)
            out = model(x, targets=y)
            lp = F.log_softmax(out["logits"], -1).gather(2, y.unsqueeze(-1)).squeeze(-1).sum()
            losses.append(-adv_flat[i].item() * lp)
        if not losses:
            continue
        loss = torch.stack(losses).mean() / max(1, 12)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            acc = float(rewards.mean())
            hist.append({"step": step, "loss": round(float(loss), 4), "reward": round(acc, 3)})
            print(f"[grpo] {hist[-1]}")
    torch.save({"model": model.state_dict(), "cfg": model.cfg.__dict__}, out_path)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sft", "dpo", "grpo", "all"], default="all")
    ap.add_argument("--steps", type=int, default=0, help="override steps for all stages")
    ap.add_argument("--sft-steps", type=int, default=450)
    ap.add_argument("--dpo-steps", type=int, default=100)
    ap.add_argument("--grpo-steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--init", default=os.path.join(RES, "fusion1_cn.pt"))
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    tok = CharTokenizer.load()
    base = a.init
    model, cfg = load_model(base)
    log = {}
    if a.stage in ("sft", "all"):
        n = a.steps or a.sft_steps
        log["sft"] = run_sft(model, tok, n, a.batch, a.sft_lr, os.path.join(RES, "fusion1_cn_sft.pt"))
    if a.stage in ("dpo", "all"):
        p = os.path.join(RES, "fusion1_cn_sft.pt")
        if os.path.exists(p):
            model, cfg = load_model(p)
        n = a.steps or a.dpo_steps
        log["dpo"] = run_dpo(model, tok, n, a.batch, 2e-5, 0.1, os.path.join(RES, "fusion1_cn_dpo.pt"))
    if a.stage in ("grpo", "all"):
        p = os.path.join(RES, "fusion1_cn_dpo.pt")
        if os.path.exists(p):
            model, cfg = load_model(p)
        n = a.steps or a.grpo_steps
        log["grpo"] = run_grpo(model, tok, n, 4, 4, 5e-6, os.path.join(RES, "fusion1_cn_grpo.pt"))
    out_json = os.path.join(RES, "posttrain_cn.json")
    if os.path.exists(out_json):
        try:
            old = json.load(open(out_json))
            old.update(log)
            log = old
        except Exception:  # noqa: BLE001
            pass
    with open(out_json, "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print("[done] post-training saved")


if __name__ == "__main__":
    main()
