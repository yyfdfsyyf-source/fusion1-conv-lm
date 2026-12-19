"""继承式软解锁：17M(step-23000) -> 25M + 绑定式 n-gram。

不从头训：保持 d_model=384，只把 ffn_hidden 1024->1780，用 chunk-aware 重排
继承旧权重（起步近似等价旧模型），再挂一个零门控的可训练 n-gram 模块。

用法:
  python3 src/upgrade_17m_to_25m.py \
    --src /workspace/fusion1-run/fusion1_conv7_last.pt \
    --dst /workspace/fusion1/results/fusion1_soft25m_init.pt

产出的 ckpt 可直接喂给 train.py --resume 续训（opt/rng 重置）。
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import Config, build_model

OLD_F = 1024
NEW_F = 1780


def chunk_aware_inherit(src_sd: dict, cfg: Config) -> tuple[dict, list]:
    """按 SwiGLU chunk 语义把旧 ffn 权重搬进加宽后的新模型。"""
    model = build_model(cfg)
    nsd = model.state_dict()
    unhandled = []
    for k, v in nsd.items():
        if k not in src_sd:          # ngram.* 等新模块 -> 保留初始化(gate=0)
            continue
        if src_sd[k].shape == v.shape:
            v.copy_(src_sd[k])
            continue
        if "ffn.w12.weight" in k:
            # 旧 a=[0:OLD_F], 旧 b=[OLD_F:2*OLD_F]
            # 新 a=[0:NEW_F], 新 b=[NEW_F:2*NEW_F]
            v[0:OLD_F, :].copy_(src_sd[k][0:OLD_F, :])                    # a_old -> a 前段
            v[NEW_F:NEW_F + OLD_F, :].copy_(src_sd[k][OLD_F:2 * OLD_F, :])  # b_old -> b 前段
            # a 新增段 [OLD_F:NEW_F] 保持小随机初始化(打破对称)
            # b 新增段 [NEW_F+OLD_F:] 保持 0 -> silu(a)*b=0, 行为不变
        elif "ffn.w3.weight" in k:
            v[:, 0:OLD_F].copy_(src_sd[k][:, 0:OLD_F])                    # w3 前段
            # w3 新增列保持 0 -> 新通道不进入残差
        else:
            unhandled.append((k, tuple(src_sd[k].shape), tuple(v.shape)))
    model.load_state_dict(nsd, strict=True)
    return model, unhandled


@torch.no_grad()
def verify(old_model, new_model, n=8, seq=128, seed=0):
    torch.manual_seed(seed)
    outs = []
    for _ in range(n):
        x = torch.randint(0, old_model.cfg.vocab_size, (2, seq))
        o_old = old_model(x, n_loops=3)["logits"]
        o_new = new_model(x, n_loops=3)["logits"]
        outs.append(((o_old - o_new).abs().max().item(),
                     (o_old.argmax(-1) != o_new.argmax(-1)).sum().item(),
                     o_old.numel()))
    mx = max(o[0] for o in outs)
    flips = sum(o[1] for o in outs)
    tot = sum(o[2] for o in outs)
    return mx, flips, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/workspace/fusion1-run/fusion1_conv7_last.pt")
    ap.add_argument("--dst", default="/workspace/fusion1/results/fusion1_soft25m_init.pt")
    ap.add_argument("--ffn", type=int, default=NEW_F)
    ap.add_argument("--buckets", type=int, default=16384)
    ap.add_argument("--ngram-dim", type=int, default=64)
    ap.add_argument("--ngram-ns", type=str, default="2,3,4,5,6")
    ap.add_argument("--word-ngram", action="store_true")
    ap.add_argument("--word-ns", type=str, default="1,2,3")
    ap.add_argument("--word-buckets", type=int, default=8192)
    ap.add_argument("--skip-verify", action="store_true")
    a = ap.parse_args()

    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    base = dict(ck["cfg"])
    print(f"[src] step={ck.get('step')} cfg d={base['d_model']} ffn={base['ffn_hidden']}")

    old_m = build_model(Config(**base))
    old_m.load_state_dict(ck["model"], strict=True)
    old_m.eval()

    new_cfg = Config(**{**base, "ffn_hidden": a.ffn, "use_ngram": True,
                         "ngram_buckets": a.buckets, "ngram_dim": a.ngram_dim,
                         "ngram_ns": tuple(int(x) for x in a.ngram_ns.split(",")),
                         "use_word_ngram": a.word_ngram,
                         "word_ns": tuple(int(x) for x in a.word_ns.split(",")),
                         "word_buckets": a.word_buckets})
    new_m, unhandled = chunk_aware_inherit(ck["model"], new_cfg)
    new_m.eval()
    n_old = sum(p.numel() for p in old_m.parameters())
    n_new = sum(p.numel() for p in new_m.parameters())
    print(f"[model] old={n_old:,} new={n_new:,} delta={n_new - n_old:+,}")
    if unhandled:
        print(f"[WARN] unhandled shape mismatches: {unhandled[:5]}")
    print(f"[ngram] gate={new_m.ngram.gate.item():.4f} (0 => bit-exact fallback)")

    if not a.skip_verify:
        mx, flips, tot = verify(old_m, new_m)
        print(f"[verify] max|diff|={mx:.4f}  flips={flips}/{tot}")
        if mx > 1.5:
            raise RuntimeError(f"继承残差过大 max|diff|={mx:.4f}, 拒绝保存")

    # 保存继承权重: step 沿用旧步数, opt/rng 不继承(新增参数,布局变了)
    state = {
        "model": new_m.state_dict(),
        "cfg": new_cfg.__dict__,
        "opt": None,
        "step": int(ck.get("step", 0)),
        "metrics": [],
        "upgrade": {"src": a.src, "old_ffn": OLD_F, "new_ffn": a.ffn,
                    "ngram": True, "verify_maxdiff": mx if not a.skip_verify else None},
    }
    os.makedirs(os.path.dirname(a.dst), exist_ok=True)
    tmp = a.dst + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, a.dst)
    print(f"[saved] {a.dst}")


if __name__ == "__main__":
    main()
