"""Evaluation probes for Fusion-1: ppl, arithmetic, RAG, tools, interpretability,
quantization, layer-skip, long context.

Usage:
    python3 src/eval_probes.py --ckpt results/fusion1_cn_grpo.pt --all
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

from model import Config, RoPE, build_model
from tokenizer import CharTokenizer
from gen_synthetic_cn import math_pairs, rag_examples, make_tool

ROOT = "/workspace/fusion1"
CLEAN = os.path.join(ROOT, "data", "clean_cn")
RES = os.path.join(ROOT, "results")
NUM_RE = re.compile(r"-?\d+")


def last_num(s: str) -> int | None:
    nums = NUM_RE.findall(s)
    return int(nums[-1]) if nums else None


def load_ckpt(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    cfg.max_seq = max(cfg.max_seq, 640)
    m = build_model(cfg)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, cfg


def val_batch(seq: int = 256, batch: int = 8, seed: int = 0):
    data = np.memmap(os.path.join(CLEAN, "val.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(data) - seq - 1, size=batch)
    x = np.stack([np.asarray(data[i:i + seq], dtype=np.int64) for i in ix])
    y = np.stack([np.asarray(data[i + 1:i + 1 + seq], dtype=np.int64) for i in ix])
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def eval_loss(model, seq=256, iters=10, batch=8):
    ls = []
    for i in range(iters):
        x, y = val_batch(seq, batch, seed=i)
        ls.append(float(model(x, targets=y)["loss"]))
    return float(np.mean(ls))


def gen_text(model, tok, prompt: str, max_new=12, temperature=0.0) -> str:
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    out = model.generate(ids, max_new_tokens=max_new, temperature=temperature,
                         top_k=20, eos_id=tok.eos_id)
    gen = out[0].tolist()[ids.shape[1]:]
    return tok.decode(gen)


# ---------------------------------------------------------------------------
# task accuracy
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_arith(model, tok, n=40, cot=False):
    rng = random.Random(5)
    hits = 0
    kinds = {"add": [0, 0], "sub": [0, 0], "mul": [0, 0]}
    for i, (q, steps, ans) in enumerate(math_pairs(n, rng)):
        kind = "add" if "+" in q and "-" not in q else ("sub" if "-" in q else "mul")
        if "×" in q:
            kind = "mul"
        p = q + ("请一步一步思考。" if cot else "")
        p = f"<|user|>{p}<|assistant|>"
        out = gen_text(model, tok, p, max_new=14)
        pred = last_num(out)
        ok = pred == ans
        hits += ok
        kinds[kind][0] += ok
        kinds[kind][1] += 1
    res = {"acc": round(hits / max(1, n), 3), "n": n, "cot": cot}
    res.update({k: round(v[0] / max(1, v[1]), 3) for k, v in kinds.items()})
    return res


@torch.no_grad()
def eval_rag(model, tok, n=40):
    rng = random.Random(23)
    with_ctx = without = 0
    for ctx, q, ans in rag_examples(n, rng):
        p1 = f"<|user|>资料：{ctx}\n问题：{q}<|assistant|>"
        o1 = gen_text(model, tok, p1, max_new=8)
        with_ctx += ans in o1
        p2 = f"<|user|>{q}<|assistant|>"
        o2 = gen_text(model, tok, p2, max_new=8)
        without += ans in o2
    return {"with_context": round(with_ctx / n, 3), "without_context": round(without / n, 3), "n": n}


@torch.no_grad()
def eval_tool(model, tok, n=40):
    rows = make_tool(n, 17)
    fmt = correct = 0
    for r in rows:
        expr = r["expression"].replace("*", "×")
        p = f"<|user|>请调用计算工具求 {expr} 的值。<|assistant|>"
        out = gen_text(model, tok, p, max_new=16)
        if out.count("<|tool|>") >= 2:
            fmt += 1
            body = out.split("<|tool|>")[1]
            m = re.search(r"(\d+)([+×\-])(\d+)", body)
            if m:
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                val = a + b if op == "+" else (a - b if op == "-" else a * b)
                correct += val == r["answer"]
    return {"format_acc": round(fmt / n, 3), "answer_acc": round(correct / n, 3), "n": n}


def clean_out(s: str) -> str:
    for sp in ("<|endoftext|>", "<|assistant|>", "<|user|>"):
        s = s.replace(sp, "")
    return s.strip()


@torch.no_grad()
def eval_instruct(model, tok, n=20):
    from gen_synthetic_cn import make_instruct
    rows = make_instruct(n, seed=31)
    hit = 0
    for r in rows:
        out = clean_out(gen_text(model, tok, r["prompt"], max_new=16))
        hit += out == r["answer"]
    return {"exact": round(hit / n, 3), "n": n}


@torch.no_grad()
def eval_tool_multi(model, tok, n=24):
    from gen_synthetic_cn import make_tool_sft
    rows = make_tool_sft(n, seed=37)
    fmt = correct = 0
    for r in rows:
        out = clean_out(gen_text(model, tok, r["prompt"], max_new=24))
        if out.count("<|tool|>") >= 2:
            fmt += 1
            body = out.split("<|tool|>")[1]
            if ":" in body:
                tool, arg = body.split(":", 1)
                # execute the tool externally
                val = None
                if tool.strip() == "calc":
                    m = re.search(r"(\d+)([+×\-])(\d+)", arg)
                    if m:
                        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                        val = a + b if op == "+" else (a - b if op == "-" else a * b)
                elif tool.strip() == "convert":
                    m = re.search(r"(\d+)(米|小时|公斤)->", arg)
                    if m:
                        val = int(m.group(1)) * {"米": 100, "小时": 60, "公斤": 1000}[m.group(2)]
                elif tool.strip() == "reverse":
                    val = arg.strip()[::-1]
                if val is not None and str(val) in out:
                    correct += 1
    return {"format_acc": round(fmt / n, 3), "answer_acc": round(correct / n, 3), "n": n}


@torch.no_grad()
def eval_context(model, tok, n=20):
    from gen_synthetic_cn import make_context
    rows = make_context(n, seed=41)
    hit = 0
    for r in rows:
        out = clean_out(gen_text(model, tok, r["prompt"], max_new=20))
        hit += r["answer"] in out
    return {"em": round(hit / max(1, len(rows)), 3), "n": len(rows)}


# ---------------------------------------------------------------------------
# logit lens / layer agreement
# ---------------------------------------------------------------------------
@torch.no_grad()
def logit_lens(model, tok, prompt="<|user|>春天的花开得很美<|assistant|>", n_tokens=4):
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    out = model(ids, collect_hidden=True)
    rows = []
    for li, h in enumerate(out["hiddens"]):
        lg = model.lm_head(model.norm(h[:, -1:]))
        top = lg[0, 0].topk(5).indices.tolist()
        rows.append({"layer": li + 1, "top5": [tok.decode([t]) for t in top]})
    final = out["logits"][0, -1].topk(5).indices.tolist()
    return {"prompt": prompt, "layers": rows, "final_top5": [tok.decode([t]) for t in final]}


@torch.no_grad()
def layer_agreement(model, tok, iters=6):
    """LayerSkip-style early-exit acceptance: how often layer-k argmax == final argmax."""
    n_layers = model.cfg.n_layers
    agree = None
    total = 0
    for it in range(iters):
        x, _ = val_batch(seq=128, batch=4, seed=100 + it)
        out = model(x, collect_hidden=True)
        if agree is None:
            agree = np.zeros(len(out["hiddens"]))
            n_layers = len(out["hiddens"])
        final = out["logits"].argmax(-1)
        for li, h in enumerate(out["hiddens"]):
            lg = model.lm_head(model.norm(h))
            agree[li] += (lg.argmax(-1) == final).float().mean().item()
        total += 1
    agree /= total
    curve = [{"layer": i + 1, "agreement": round(float(a), 3),
              "compute_frac": round((i + 1) / n_layers, 3)} for i, a in enumerate(agree)]
    # estimated average compute if we exit at the first layer with >=0.8 agreement
    for c in curve:
        if c["agreement"] >= 0.8:
            return {"curve": curve, "suggested_exit_layer": c["layer"],
                    "est_compute_saving": round(1 - c["compute_frac"], 3)}
    return {"curve": curve, "suggested_exit_layer": n_layers, "est_compute_saving": 0.0}


# ---------------------------------------------------------------------------
# SAE
# ---------------------------------------------------------------------------
def train_sae(model, tok, n_docs=160, max_tokens=192, steps=300):
    data = np.memmap(os.path.join(CLEAN, "val.bin"), dtype=np.uint16, mode="r")
    X = []
    rng = np.random.default_rng(3)
    with torch.no_grad():
        for _ in range(n_docs):
            i = int(rng.integers(0, len(data) - max_tokens - 1))
            ids = torch.tensor(np.asarray(data[i:i + max_tokens], dtype=np.int64))[None]
            out = model(ids, collect_hidden=True)
            X.append(out["hiddens"][-1][0])
    X = torch.cat(X, 0)
    d = X.shape[1]
    torch.manual_seed(0)
    enc = torch.nn.Linear(d, d * 4)
    dec = torch.nn.Linear(d * 4, d)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    for step in range(steps):
        idx = torch.randint(0, X.shape[0], (256,))
        xb = X[idx]
        z = F.relu(enc(xb))
        recon = dec(z)
        l1 = z.abs().mean()
        loss = F.mse_loss(recon, xb) + 1e-3 * l1 * d
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = F.relu(enc(X))
        recon = dec(z)
        l0 = (z > 1e-6).float().sum(-1).mean().item()
        cos = F.cosine_similarity(recon, X, dim=-1).mean().item()
        mse = F.mse_loss(recon, X).item()
        dead = int((z.max(0).values <= 1e-6).sum())
    return {"tokens": int(X.shape[0]), "d_model": d, "dict_size": d * 4,
            "l0": round(l0, 2), "recon_cosine": round(cos, 4), "recon_mse": round(mse, 5),
            "dead_features": dead, "steps": steps}


# ---------------------------------------------------------------------------
# quantization
# ---------------------------------------------------------------------------
def quantize_int8(model):
    q = copy.deepcopy(model)
    with torch.no_grad():
        for m in q.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                m.weight.copy_((w / scale).round().clamp(-127, 127) * scale)
    return q


def quantize_ternary(model):
    q = copy.deepcopy(model)
    with torch.no_grad():
        for m in q.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight
                scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
                m.weight.copy_((w / scale).round().clamp(-1, 1) * scale)
    return q


def diffusion_probe(tok, steps: int = 120):
    """Train the masked-diffusion refiner briefly and report mask recovery."""
    from model import DiffusionRefiner
    cfg = Config(vocab_size=tok.vocab_size, d_model=192, n_layers=4, n_heads=6,
                 n_kv_heads=2, head_dim=32, ffn_hidden=512, max_seq=128, diff_layers=2)
    ref = DiffusionRefiner(cfg)
    opt = torch.optim.AdamW(ref.parameters(), lr=1e-3, weight_decay=0.01)
    data = np.memmap(os.path.join(CLEAN, "train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(9)
    ref.train()
    for step in range(steps):
        ix = rng.integers(0, len(data) - 129, size=8)
        x = torch.from_numpy(np.stack([np.asarray(data[i:i + 128], dtype=np.int64) for i in ix]))
        loss = ref.diffusion_loss(x, ref.mask_id)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
        opt.step()
    ref.eval()
    accs = []
    with torch.no_grad():
        for i in range(10):
            ix = rng.integers(0, len(data) - 129, size=8)
            x = torch.from_numpy(np.stack([np.asarray(data[j:j + 128], dtype=np.int64) for j in ix]))
            mask = torch.rand_like(x, dtype=torch.float) < 0.5
            noisy = x.clone()
            noisy[mask] = ref.mask_id
            logits = ref(noisy)
            accs.append(float((logits.argmax(-1)[mask] == x[mask]).float().mean()))
    return {"steps": steps, "mask_ratio": 0.5, "masked_token_acc": round(float(np.mean(accs)), 3),
            "layers": cfg.diff_layers}


def quant_eval(model):
    base = eval_loss(model)
    t0 = time.time()
    i8 = quantize_int8(model)
    li8 = eval_loss(i8)
    tern = quantize_ternary(model)
    ltern = eval_loss(tern)
    n = sum(p.numel() for p in model.parameters())
    lin = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    return {
        "fp32_loss": round(base, 4), "fp32_ppl": round(math.exp(min(base, 20)), 2),
        "int8_loss": round(li8, 4), "int8_ppl": round(math.exp(min(li8, 20)), 2),
        "ternary_loss": round(ltern, 4), "ternary_ppl": round(math.exp(min(ltern, 20)), 2),
        "params": n, "linear_params": lin,
        "fp32_mb": round(n * 4 / 1e6, 2),
        "int8_mb_est": round((lin * 1 + (n - lin) * 4) / 1e6, 2),
        "ternary_mb_est": round((lin * 2 / 8 + (n - lin) * 4) / 1e6, 2),
        "quant_seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# long context (YaRN)
# ---------------------------------------------------------------------------
def set_rope(model, seq: int, factor: float):
    cfg = model.cfg
    for layer in model.layers:
        block = layer.block if cfg.use_hyper else layer
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        if hasattr(attn, "rope"):
            r = attn.rope
            attn.rope = RoPE(r.dim, seq, cfg.rope_theta, factor)
        else:   # fused attention: local GQA + global MLA
            for sub in (attn.local, attn.glob):
                r = sub.rope
                sub.rope = RoPE(r.dim, seq, cfg.rope_theta, factor)


@torch.no_grad()
def long_context(model):
    rows = []
    for L in (128, 256, 384, 512):
        factor = max(1.0, L / 128.0)
        set_rope(model, max(1024, L), factor)
        ls = []
        for i in range(4):
            x, y = val_batch(seq=L, batch=4, seed=200 + i)
            ls.append(float(model(x, targets=y)["loss"]))
        rows.append({"seq_len": L, "yarn_factor": round(factor, 2),
                     "loss": round(float(np.mean(ls)), 4)})
    set_rope(model, model.cfg.max_seq, 1.0)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    ckpts = [a.ckpt] if a.ckpt else [
        os.path.join(RES, x) for x in ("fusion1_cn_grpo.pt", "fusion1_cn_dpo.pt",
                                        "fusion1_cn_sft.pt", "fusion1_cn.pt")
        if os.path.exists(os.path.join(RES, x))]
    path = ckpts[0]
    print("[eval] ckpt", path)
    tok = CharTokenizer.load()
    model, cfg = load_ckpt(path)
    out = {"checkpoint": path}
    out["val"] = {"loss": round(eval_loss(model), 4)}
    out["val"]["ppl"] = round(math.exp(min(out["val"]["loss"], 20)), 2)
    print("[val]", out["val"])
    stages = {}
    for name, fn in (("base", "fusion1_cn.pt"), ("sft", "fusion1_cn_sft.pt"),
                     ("dpo", "fusion1_cn_dpo.pt"), ("grpo", "fusion1_cn_grpo.pt")):
        p2 = os.path.join(RES, fn)
        if not os.path.exists(p2):
            continue
        m2, _ = load_ckpt(p2)
        ls = eval_loss(m2, iters=6)
        stages[name] = {"loss": round(ls, 4), "ppl": round(math.exp(min(ls, 20)), 2)}
        del m2
    out["stages"] = stages
    print("[stages]", stages)
    out["arith"] = eval_arith(model, tok, 40, cot=False)
    out["arith_cot"] = eval_arith(model, tok, 40, cot=True)
    print("[arith]", out["arith"], out["arith_cot"])
    out["rag"] = eval_rag(model, tok, 40)
    print("[rag]", out["rag"])
    out["tool"] = eval_tool(model, tok, 40)
    print("[tool]", out["tool"])
    out["instruct"] = eval_instruct(model, tok, 20)
    print("[instruct]", out["instruct"])
    out["tool_multi"] = eval_tool_multi(model, tok, 24)
    print("[tool_multi]", out["tool_multi"])
    out["context"] = eval_context(model, tok, 20)
    print("[context]", out["context"])
    out["logit_lens"] = logit_lens(model, tok)
    out["layer_skip"] = layer_agreement(model, tok)
    print("[layer_skip]", out["layer_skip"]["suggested_exit_layer"],
          out["layer_skip"]["est_compute_saving"])
    out["sae"] = train_sae(model, tok)
    print("[sae]", out["sae"])
    out["diffusion"] = diffusion_probe(tok)
    print("[diffusion]", out["diffusion"])
    out["quant"] = quant_eval(model)
    print("[quant]", out["quant"])
    out["long_context"] = long_context(model)
    print("[long_ctx]", out["long_context"])
    with open(os.path.join(RES, "eval_cn.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] results/eval_cn.json")


if __name__ == "__main__":
    main()
