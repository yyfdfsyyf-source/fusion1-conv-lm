"""评测软解锁 25M 模型（带词级 n-gram 通道），三 split 全量 ppl + 能力探针。

与老 eval_probes.py 的关键区别：正确喂 word_ids，让已解锁的词通道真正生效。
用法：python3 src/eval_soft25m.py --ckpt <last.pt> --seq 512 --batch 16 --threads 16
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np
import torch

from model import Config, build_model
from tokenizer import CharTokenizer

ROOT = "/workspace/fusion1"
CLEAN = os.path.join(ROOT, "data", "clean_cn")
RES = os.path.join(ROOT, "results")


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    cfg.max_seq = max(cfg.max_seq, 640)
    m = build_model(cfg)
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    return m, cfg, ck


@torch.no_grad()
def full_pass(model, split, seq, batch, threads, n_loops=None, log_every_tok=20_000_000):
    data = np.memmap(os.path.join(CLEAN, f"{split}.bin"), dtype=np.uint16, mode="r")
    wids = np.memmap(os.path.join(CLEAN, f"{split}.wordids.bin"), dtype=np.uint16, mode="r")
    n = len(data)
    starts = list(range(0, n - seq - 1, seq))
    total_loss = tot_tok = nwin = 0
    t0 = time.time()
    last = 0
    for b0 in range(0, len(starts), batch):
        ix = starts[b0:b0 + batch]
        x = torch.from_numpy(np.stack([np.asarray(data[i:i+seq], dtype=np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([np.asarray(data[i+1:i+1+seq], dtype=np.int64) for i in ix]))
        w = torch.from_numpy(np.stack([np.asarray(wids[i:i+seq], dtype=np.int64) for i in ix]))
        out = model(x, targets=y, word_ids=w, n_loops=n_loops)
        nt = x.numel()
        total_loss += float(out["loss"]) * nt
        tot_tok += nt
        nwin += len(ix)
        if tot_tok - last >= log_every_tok or b0 == 0:
            last = tot_tok
            print(f"  [{split}] {tot_tok/1e6:.1f}M/{n/1e6:.1f}M tok "
                  f" loss={total_loss/tot_tok:.4f} ({time.time()-t0:.0f}s)", flush=True)
    loss = total_loss / tot_tok
    return {"split": split, "tokens": tot_tok, "windows": nwin,
            "loss": round(loss, 4), "ppl": round(math.exp(min(loss, 20)), 2)}


@torch.no_grad()
def gate_ablation(model, seq=256, iters=30, n_loops=None):
    """同一批数据：词通道开 vs 关，量化词级 n-gram 的实际贡献。"""
    data = np.memmap(os.path.join(CLEAN, "val.bin"), dtype=np.uint16, mode="r")
    wids = np.memmap(os.path.join(CLEAN, "val.wordids.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(777)
    batches = []
    for _ in range(iters):
        i = rng.integers(0, len(data) - seq - 1)
        x = torch.from_numpy(np.asarray(data[i:i+seq], dtype=np.int64)[None, :])
        y = torch.from_numpy(np.asarray(data[i+1:i+1+seq], dtype=np.int64)[None, :])
        w = torch.from_numpy(np.asarray(wids[i:i+seq], dtype=np.int64)[None, :])
        batches.append((x, y, w))
    def run(use_word):
        ls = []
        for x, y, w in batches:
            ls.append(float(model(x, targets=y, word_ids=w if use_word else None, n_loops=n_loops)["loss"]))
        return float(np.mean(ls))
    on, off = run(True), run(False)
    return {"word_on_loss": round(on, 4), "word_on_ppl": round(math.exp(min(on,20)),2),
            "word_off_loss": round(off, 4), "word_off_ppl": round(math.exp(min(off,20)),2),
            "delta_loss": round(off - on, 4)}


def gen(model, tok, prompt, max_new=40, n_loops=None):
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    wid = None
    if model.ngram is not None and model.ngram.use_word:
        wd = np.memmap(os.path.join(CLEAN, "test.wordids.bin"), dtype=np.uint16, mode="r")
        # 用一个存在的测试串起点对齐词 id；生成时新 token 补 0
        wid = torch.zeros_like(ids)
    out = model.generate(ids, max_new_tokens=max_new, temperature=0.0, top_k=1,
                         eos_id=tok.eos_id, word_ids=wid, n_loops=n_loops)
    return tok.decode(out[0].tolist()[ids.shape[1]:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(RES, "fusion1_soft25m_last.pt"))
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--split", default="all", choices=["all", "val", "test", "train", "none"])
    ap.add_argument("--only-probes", action="store_true", help="跳过 ppl 全量，只做消融+生成探针")
    ap.add_argument("--n-loops", type=int, default=None,
                    help="显式指定 loop 圈数；不传则 eval 默认 train_loop_max=3。传 4 开满 max_loops")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    model, cfg, ck = load_model(a.ckpt)
    npar = sum(p.numel() for p in model.parameters())
    eff_loops = a.n_loops if a.n_loops is not None else cfg.train_loop_max
    print(f"[ckpt] step={ck.get('step')} params={npar:,} "
          f"ffn={cfg.ffn_hidden} ngram={cfg.use_ngram} word={cfg.use_word_ngram} "
          f"loops={eff_loops} (max={cfg.max_loops})", flush=True)
    if model.ngram is not None:
        print(f"[gate] char={model.ngram.gate.item():.4f} "
              f"word={model.ngram.wgate.item() if model.ngram.use_word else 'N/A'}", flush=True)

    out = {"ckpt": a.ckpt, "step": ck.get("step"), "params": npar}
    if a.split == "none" or a.only_probes:
        splits = []
    else:
        splits = ["val", "test", "train"] if a.split == "all" else [a.split]
    out["splits"] = []
    for s in splits:
        r = full_pass(model, s, a.seq, a.batch, a.threads, n_loops=a.n_loops)
        out["splits"].append(r)
        print(f"[RESULT] {s}: loss={r['loss']} ppl={r['ppl']} "
              f"tokens={r['tokens']:,} windows={r['windows']:,}", flush=True)

    print("[ablation] 词通道开/关对比 ...", flush=True)
    out["gate_ablation"] = gate_ablation(model, n_loops=a.n_loops)
    print(f"[ablation] {out['gate_ablation']}", flush=True)

    tok = CharTokenizer.load()
    prompts = ["中国的首都是", "水的化学式是", "计算 12 + 35 等于",
               "北京是中国的", "太阳从"]
    out["samples"] = {}
    for p in prompts:
        out["samples"][p] = gen(model, tok, p, n_loops=a.n_loops)
        print(f"[gen] {p} -> {out['samples'][p]!r}", flush=True)

    savep = os.path.join(RES, "eval_soft25m.json")
    with open(savep, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[done] {savep}", flush=True)


if __name__ == "__main__":
    main()
