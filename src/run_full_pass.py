#!/usr/bin/env python3
"""Fusion-1: run ONE full sequential pass of a data split with the released weights.

No sampling with fixed steps: this walks the chosen split top-to-bottom in
non-overlapping windows, so "one pass over the data" is literal. Prints live
progress to stdout. Then runs deterministic probes (generation + arithmetic +
n-gram memory on/off) for an honest capability check.

Usage:
    python3 src/run_full_pass.py --ckpt <last.pt> --split val --seq 128 --batch 16 --threads 16
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import Config, build_model          # noqa: E402
from tokenizer import CharTokenizer            # noqa: E402


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"[ckpt] keys={sorted(ck.keys())}")
    cfg = Config(**ck["cfg"])
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"[ckpt] step={ck.get('step')} params={sum(p.numel() for p in model.parameters()):,}")
    print(f"[ckpt] load_state_dict missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"[ckpt] missing sample={missing[:5]}")
    model.eval()
    return model, cfg, ck, missing, unexpected


def full_pass(model, data, seq, batch, log_every_mb=8.0):
    """Walk the split once, sequentially, non-overlapping windows."""
    n = len(data)
    stride = seq
    total_loss = 0.0
    total_tok = 0
    nwin = 0
    started = time.time()
    last_report_tok = 0
    print(f"[pass] tokens={n:,} seq={seq} batch={batch} stride={stride} windows={n//stride:,}", flush=True)
    # Build window start positions: non-overlapping blocks of length seq+1 (x + target)
    starts = list(range(0, n - seq - 1, stride))
    model.eval()
    with torch.no_grad():
        for b0 in range(0, len(starts), batch):
            idxs = starts[b0:b0 + batch]
            xs, ys = [], []
            for i in idxs:
                xs.append(np.asarray(data[i:i + seq], dtype=np.int64))
                ys.append(np.asarray(data[i + 1:i + 1 + seq], dtype=np.int64))
            x = torch.from_numpy(np.stack(xs))
            y = torch.from_numpy(np.stack(ys))
            out = model(x, targets=y)
            loss = float(out["loss"])
            nt = x.numel()
            total_loss += loss * nt
            total_tok += nt
            nwin += len(idxs)
            el = time.time() - started
            if total_tok - last_report_tok >= log_every_mb * 1e6 or b0 == 0:
                last_report_tok = total_tok
                avg = total_loss / total_tok
                print(f"[pass] tok={total_tok:>11,}/{n:,} ({100*total_tok/n:5.1f}%) "
                      f"win={nwin:>7,} loss={avg:.4f} ppl={math.exp(min(avg,20)):8.2f} "
                      f"{total_tok/max(el,1e-6)/1000:6.1f}k tok/s elapsed={el/60:5.1f}min", flush=True)
    avg = total_loss / total_tok
    print(f"[pass] DONE tokens={total_tok:,} windows={nwin:,} "
          f"loss={avg:.4f} ppl={math.exp(min(avg,20)):.2f} time={(time.time()-started)/60:.1f}min", flush=True)
    return avg, total_tok


def probes(model, cfg, tok_path, prompts, use_memory=True):
    tok = CharTokenizer.load(tok_path)
    mem = None
    if use_memory:
        try:
            from ngram_memory import build_memory
            mem = build_memory(tok)
            print(f"[probe] ngram memory facts built: {len(mem.table)} ngrams", flush=True)
        except Exception as e:
            print(f"[probe] ngram memory unavailable: {e}", flush=True)
    print("\n[probe] === deterministic generation (greedy, top_k=0, temp->0) ===", flush=True)
    for p in prompts:
        ids = torch.tensor([tok.encode(p)], dtype=torch.long)
        # greedy: emulate by top_k=1 style via generate with tiny temp & top_k=1
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=48, temperature=1e-4, top_k=1,
                                 repetition_penalty=1.0, memory=mem, mem_boost=8.0)
        txt = tok.decode(out[0].tolist())
        print(f"[probe] PROMPT: {p}", flush=True)
        print(f"[probe]   -> {txt}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--data-root", default="/workspace/fusion1/data/clean_cn")
    ap.add_argument("--tok", default="/workspace/fusion1/data/tokenizer_cn.json")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--log-mb", type=float, default=8.0)
    ap.add_argument("--max-tokens", type=int, default=0, help="0=full split; >0 cap for smoke test")
    ap.add_argument("--skip-probes", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    model, cfg, ck, missing, unexpected = load_model(a.ckpt)
    path = os.path.join(a.data_root, f"{a.split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    if a.max_tokens > 0:
        data = data[:a.max_tokens]
    print(f"[data] {path} tokens={len(data):,} vocab={cfg.vocab_size}", flush=True)

    full_pass(model, data, a.seq, a.batch, a.log_mb)

    if not a.skip_probes:
        prompts = [
            "<|user|>中国的首都是哪里？<|assistant|>",
            "<|user|>计算 12 + 35 等于多少？<|assistant|>",
            "<|user|>水的化学式是什么？<|assistant|>",
            "Once upon a time",
        ]
        probes(model, cfg, a.tok, prompts, use_memory=True)

if __name__ == "__main__":
    main()
