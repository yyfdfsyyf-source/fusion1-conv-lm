"""Pretrain Fusion-1 (Chinese char-level) on CPU.

Usage:
    python3 src/train.py --steps 1500 --batch 12 --seq 256
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, build_model
from tokenizer import CharTokenizer

ROOT = "/workspace/fusion1"
CLEAN = os.path.join(ROOT, "data", "clean_cn")
RES = os.path.join(ROOT, "results")


def load_data(split: str) -> np.ndarray:
    path = os.path.join(CLEAN, f"{split}.bin")
    return np.memmap(path, dtype=np.uint16, mode="r")


def load_wordids(split: str):
    path = os.path.join(CLEAN, f"{split}.wordids.bin")
    if os.path.exists(path):
        return np.memmap(path, dtype=np.uint16, mode="r")
    return None


def get_batch(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator,
              words=None):
    n = len(data)
    ix = rng.integers(0, n - seq - 1, size=batch)
    x = np.stack([np.asarray(data[i:i + seq], dtype=np.int64) for i in ix])
    y = np.stack([np.asarray(data[i + 1:i + 1 + seq], dtype=np.int64) for i in ix])
    w = None
    if words is not None:
        w = np.stack([np.asarray(words[i:i + seq], dtype=np.int64) for i in ix])
        w = torch.from_numpy(w)
    return torch.from_numpy(x), torch.from_numpy(y), w


def cur_ratio(step: int, args) -> float:
    """课程占比：0 -> cur_max 线性升温 -> 平台 -> 线性退火回 0（全程平滑）。"""
    s, pk, e, d, m = args.cur_start, args.cur_peak, args.cur_end, args.cur_decay, args.cur_max
    if m <= 0 or step < s:
        return 0.0
    if step < pk:
        return m * (step - s) / max(1, pk - s)
    if step < e:
        return m
    if step < e + d:
        return m * (1.0 - (step - e) / max(1, d))
    return 0.0


def get_mixed_batch(sets, batch: int, seq: int, rng: np.random.Generator):
    """按样本级占比混采：批次内逐条决定来自哪个语料，切换期梯度更平滑。"""
    main, extra, p = sets
    main_w, extra_w = (None, None)
    if isinstance(main, tuple):
        main, main_w = main
    if isinstance(extra, tuple):
        extra, extra_w = extra
    if extra is None or p <= 0.0:
        return get_batch(main, batch, seq, rng, main_w)
    n_extra = int(rng.binomial(batch, min(1.0, p)))
    parts = []
    if n_extra:
        parts.append(get_batch(extra, n_extra, seq, rng, extra_w))
    if batch - n_extra:
        parts.append(get_batch(main, batch - n_extra, seq, rng, main_w))
    xs = torch.cat([p[0] for p in parts])
    ys = torch.cat([p[1] for p in parts])
    ws = [p[2] for p in parts]
    w = torch.cat(ws) if all(z is not None for z in ws) else None
    return xs, ys, w


@torch.no_grad()
def evaluate(model, data, batch, seq, steps, rng=None, amp=False, words=None):
    model.eval()
    if rng is None:
        rng = np.random.default_rng(12345)
    losses = []
    for _ in range(steps):
        x, y, w = get_batch(data, batch, seq, rng, words)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            out = model(x, targets=y, word_ids=w)
        losses.append(float(out["loss"]))
    model.train()
    return float(np.mean(losses))


def save_ckpt(state: dict, path: str) -> None:
    """Write to a temp file then rename, so a kill mid-save cannot corrupt the ckpt."""
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def lr_at(step: int, total: int, base: float, warmup: int = 100, min_lr: float = 1e-4) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * t))


def load_opt_prefix(opt, saved: dict) -> None:
    """Load AdamW state only when the param layout is unchanged.

    New params are appended per group, but torch maps saved ids positionally over
    the flattened chain, which silently misaligns them. So: exact match or skip.
    """
    s_groups = saved.get("param_groups", [])
    sizes_ok = (len(s_groups) == len(opt.param_groups)
                and all(len(sg["params"]) == len(ng["params"])
                        for sg, ng in zip(s_groups, opt.param_groups)))
    if not sizes_ok:
        raise ValueError("param layout changed")
    opt.load_state_dict(saved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--gate-lr-mult", type=float, default=20.0,
                    help="软解锁 gate 相对 lr 的倍率")
    ap.add_argument("--lr-restart", action="store_true",
                    help="续训时按相对步数重新 warmup(软解锁推荐)")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--experts", type=int, default=6)
    ap.add_argument("--expert-hidden", type=int, default=288)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--recursions", type=int, default=2)
    ap.add_argument("--pattern", type=str, default="conv,fused,conv")
    ap.add_argument("--loop-start", type=int, default=1)
    ap.add_argument("--loop-end", type=int, default=2)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--attn", type=str, default="mla")
    ap.add_argument("--no-moe", action="store_true")
    ap.add_argument("--no-mor", action="store_true")
    ap.add_argument("--conv-kernel", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--head-attn", action="store_true")
    ap.add_argument("--tail-attn", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--attn-window", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--loop-weights", type=str, default="",
                    help="训练 loop 圈数(2..4)采样权重, 逗号分隔如 '1,2,2'; "
                         "默认 '1,2,2' 即降低 2 的概率。会写入 ckpt cfg")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--use-ckpt-cfg", action="store_true",
                    help="从 resume ckpt 的 cfg 重建模型结构(软解锁加宽/ngram 必用)")
    ap.add_argument("--tag", type=str, default="cn")
    # 流式数据课程：按 step 平滑提升高知识密度语料（wiki）的采样占比
    ap.add_argument("--wiki-bin", type=str, default="")
    ap.add_argument("--wiki-wordids", type=str, default="",
                    help="extra 流的 wordids.bin 路径（默认读 clean_cn/wiki.wordids.bin）")
    ap.add_argument("--cur-start", type=int, default=0)
    ap.add_argument("--cur-peak", type=int, default=0)
    ap.add_argument("--cur-end", type=int, default=0)
    ap.add_argument("--cur-decay", type=int, default=6000)
    ap.add_argument("--cur-max", type=float, default=0.0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(20261210)
    rng = np.random.default_rng(20261210)
    os.makedirs(RES, exist_ok=True)

    tok = CharTokenizer.load()
    train = load_data("train")
    val = load_data("val")
    wiki = None
    if args.wiki_bin and os.path.exists(args.wiki_bin):
        wiki = np.memmap(args.wiki_bin, dtype=np.uint16, mode="r")
        print(f"[curriculum] wiki={len(wiki):,} tokens start={args.cur_start} "
              f"peak={args.cur_peak} max={args.cur_max} end={args.cur_end} decay={args.cur_decay}")
    print(f"[data] train={len(train):,} val={len(val):,} tokens vocab={tok.vocab_size}")

    ck_cfg = None
    if args.use_ckpt_cfg and args.resume and os.path.exists(args.resume):
        _ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        ck_cfg = dict(_ck["cfg"])
        del _ck

    if ck_cfg is not None:
        # 软解锁/加宽 ckpt: 完全按 ckpt 结构重建, 保证 shape 对齐
        cfg = Config(**ck_cfg)
        cfg.max_seq = max(cfg.max_seq, args.seq)
        print(f"[model] cfg from ckpt: d={cfg.d_model} ffn={cfg.ffn_hidden} "
              f"ngram={cfg.use_ngram} word_ngram={cfg.use_word_ngram}")
    else:
        cfg = Config(
            vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers,
            n_heads=args.d_model // 32, n_kv_heads=2, head_dim=32,
            ffn_hidden=args.ffn, max_seq=args.seq,
            attn_type=args.attn, use_moe=not args.no_moe, use_mtp=True, use_hyper=True,
            n_experts=args.experts, expert_hidden=args.expert_hidden,
            mor=not args.no_mor, n_recursions=args.recursions,
            layer_pattern=args.pattern, loop_start=args.loop_start, loop_end=args.loop_end,
            conv_kernel=args.conv_kernel, use_conv="conv" in args.pattern,
            use_head_attn=args.head_attn, use_tail_attn=args.tail_attn,
            attn_window=args.attn_window, use_dense=args.dense,
        )
    # 训练 loop 圈数采样权重: CLI 覆盖 -> 写进 cfg -> 随 ckpt 保存, 续训可复现
    if args.loop_weights:
        cfg.loop_sample_weights = tuple(float(x) for x in args.loop_weights.split(","))
    if cfg.loop_sample_weights is None:
        # 默认降低最低圈数(2)的概率: 2:3:4 = 1:2:2 -> P(2)=20%, P(3)=P(4)=40%
        cfg.loop_sample_weights = (1.0, 2.0, 2.0)
    n_loop_vals = int(cfg.max_loops) - int(cfg.train_loop_min) + 1
    if len(cfg.loop_sample_weights) != n_loop_vals:
        raise ValueError(f"--loop-weights 需 {n_loop_vals} 个值(对应 {cfg.train_loop_min}..{cfg.max_loops}), "
                         f"got {cfg.loop_sample_weights}")
    print(f"[loop] 采样范围 {cfg.train_loop_min}..{cfg.max_loops} 权重={cfg.loop_sample_weights}")

    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] params={n_params:,} cfg={cfg}")

    # 词级通道所需 word_ids（与 char bin 等长的平行语料）
    use_word = bool(cfg.use_ngram and cfg.use_word_ngram)
    train_w = val_w = wiki_w = None
    if use_word:
        train_w = load_wordids("train")
        val_w = load_wordids("val")
        if wiki is not None:
            if args.wiki_wordids and os.path.exists(args.wiki_wordids):
                wiki_w = np.memmap(args.wiki_wordids, dtype=np.uint16, mode="r")
                print(f"[wordids] extra(from flag)={args.wiki_wordids} len={len(wiki_w):,}")
            else:
                wiki_w = load_wordids("wiki")
        print(f"[wordids] train={'OK' if train_w is not None else 'MISSING'} "
              f"val={'OK' if val_w is not None else 'MISSING'} "
              f"wiki={'OK' if wiki_w is not None else 'MISSING'}")
        if train_w is None:
            raise RuntimeError("启用词通道但缺 train.wordids.bin，先跑 build_wordids.py")

    decay, no_decay, gate_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".gate") or name.endswith(".wgate"):
            gate_params.append(p)               # 软解锁门控: 单独高学习率
        elif p.ndim < 2 or "norm" in name or "bias" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.05},
        {"params": no_decay, "weight_decay": 0.0},
        {"params": gate_params, "weight_decay": 0.0, "lr": args.lr * args.gate_lr_mult},
    ], lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    if gate_params:
        print(f"[opt] gate params={len(gate_params)} lr={args.lr * args.gate_lr_mult:.2e} "
              f"(x{args.gate_lr_mult})")
    train_model = torch.compile(model, mode="reduce-overhead") if args.compile else model

    metrics = []
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if missing or unexpected:
            print(f"[resume] missing={len(missing)} unexpected={len(unexpected)} "
                  f"(新模块保持封印初始化)")
        if ck.get("opt") is not None:
            try:
                load_opt_prefix(opt, ck["opt"])
            except (ValueError, KeyError):
                print("[resume] 结构已变，优化器动量重置（Adam 会在 ~百步内重新自适应）")
        else:
            print("[resume] ckpt 无优化器状态，动量重置（软解锁起点，正常）")
        start_step = int(ck.get("step", 0))
        metrics = ck.get("metrics", [])
        if "rng" in ck:
            rng.bit_generator.state = ck["rng"]
        print(f"[resume] from {args.resume} @ step {start_step}")
        del ck
        gc.collect()

    def snapshot(step: int) -> dict:
        return {"model": model.state_dict(), "cfg": cfg.__dict__,
                "opt": opt.state_dict(), "step": step, "metrics": metrics,
                "rng": rng.bit_generator.state}

    def on_term(signum, frame):
        STOP["flag"] = True

    STOP = {"flag": False}
    signal.signal(signal.SIGTERM, on_term)

    t0 = time.time()
    model.train()
    total_lr_steps = (args.steps - start_step) if args.lr_restart else args.steps
    for step in range(start_step, args.steps):
        lr_step = (step - start_step) if args.lr_restart else step
        lr = lr_at(lr_step, total_lr_steps, args.lr)
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = lr * (args.gate_lr_mult if gi == 2 and gate_params else 1.0)
        p_cur = cur_ratio(step, args)
        main_set = (train, train_w) if train_w is not None else train
        extra_set = (wiki, wiki_w) if wiki is not None and wiki_w is not None else (wiki, None) if wiki is not None else None
        x, y, w = get_mixed_batch((main_set, extra_set, p_cur), args.batch, args.seq, rng)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.amp):
            out = train_model(x, targets=y, word_ids=w)
        loss = out["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if STOP["flag"]:
            save_ckpt(snapshot(step + 1), os.path.join(RES, f"fusion1_{args.tag}_last.pt"))
            print(f"[stop] SIGTERM, saved @ step {step + 1}")
            return

        if step % 10 == 0:
            rec = {"step": step, "loss": round(float(loss), 4),
                   "lm": round(float(out["lm_loss"]), 4),
                   "mtp": round(float(out.get("mtp_loss", torch.tensor(0.0))), 4),
                   "depth": round(float(out.get("avg_depth", 0.0)), 2),
                   "lr": round(lr, 6),
                   "wiki_p": round(p_cur, 3),
                   "tok_s": round(args.batch * args.seq / max(1e-6, time.time() - t0), 1)}
            metrics.append(rec)
            if step % 50 == 0:
                print(f"[step] {rec}")

        if args.eval_every and step > 0 and step % args.eval_every == 0:
            vl = evaluate(model, val, args.batch, args.seq, 30, amp=args.amp, words=val_w)
            model.train()
            ppl = math.exp(min(vl, 20))
            rec = {"step": step, "val_loss": round(vl, 4), "val_ppl": round(ppl, 2)}
            if getattr(model, "ngram", None) is not None:
                rec["g_char"] = round(float(model.ngram.gate.item()), 5)
                if model.ngram.use_word:
                    rec["g_word"] = round(float(model.ngram.wgate.item()), 5)
            metrics.append(rec)
            print(f"[eval] {rec}")
        if args.save_every and (step + 1) % args.save_every == 0:
            state = snapshot(step + 1)
            save_ckpt(state, os.path.join(RES, f"fusion1_{args.tag}_last.pt"))
            if (step + 1) % 500 == 0:
                save_ckpt(state, os.path.join(RES, f"fusion1_{args.tag}_{step + 1}.pt"))
        t0 = time.time()

    # final eval + generation sample
    vl = evaluate(model, val, args.batch, args.seq, 40, amp=args.amp, words=val_w)
    prompt = "<|user|>计算 12 + 35 等于多少？<|assistant|>"
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    gen = model.generate(ids, max_new_tokens=60, temperature=0.7, top_k=20, eos_id=tok.eos_id)
    sample = tok.decode(gen[0].tolist())

    ckpt = os.path.join(RES, f"fusion1_{args.tag}.pt")
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "args": vars(args),
                "val_loss": vl, "vocab": tok.itos}, ckpt)
    summary = {
        "tag": args.tag, "params": n_params, "steps": args.steps, "batch": args.batch,
        "seq": args.seq, "lr": args.lr, "cfg": cfg.__dict__,
        "final_val_loss": round(vl, 4), "final_val_ppl": round(math.exp(min(vl, 20)), 2),
        "sample": sample, "checkpoint": ckpt,
    }
    with open(os.path.join(RES, f"pretrain_{args.tag}.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RES, f"pretrain_{args.tag}_metrics.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("[done]", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
