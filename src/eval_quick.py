"""快速评测：4线程 + 固定seed抽样窗口，快且准，带词通道，可开满loop。
用法: python3 eval_quick.py --ckpt <pt> --data-dir <dir> --split test --threads 4 --sample-n 1500 --n-loops 4
"""
from __future__ import annotations
import argparse, math, os, time
import numpy as np
import torch

from eval_soft25m import load_model, gate_ablation, gen


@torch.no_grad()
def sample_pass(model, data_dir, split, seq, batch, sample_n, seed, n_loops):
    data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
    wids = np.memmap(os.path.join(data_dir, f"{split}.wordids.bin"), dtype=np.uint16, mode="r")
    n = len(data)
    assert len(wids) == n, f"wordids 长度不符 {len(wids)} != {n}"
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - seq - 1, size=sample_n)
    total_loss = tot_tok = 0
    t0 = time.time()
    for b0 in range(0, len(starts), batch):
        ix = starts[b0:b0 + batch]
        x = torch.from_numpy(np.stack([np.asarray(data[i:i+seq], dtype=np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([np.asarray(data[i+1:i+1+seq], dtype=np.int64) for i in ix]))
        w = torch.from_numpy(np.stack([np.asarray(wids[i:i+seq], dtype=np.int64) for i in ix]))
        out = model(x, targets=y, word_ids=w, n_loops=n_loops)
        nt = x.numel()
        total_loss += float(out["loss"]) * nt
        tot_tok += nt
    loss = total_loss / tot_tok
    return {"tokens": int(tot_tok), "windows": int(len(starts)),
            "loss": round(loss, 4), "ppl": round(math.exp(min(loss, 20)), 2),
            "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/workspace/fusion1/data/clean_cn")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sample-n", type=int, default=1500)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-loops", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probes", action="store_true", help="附带消融+生成探针")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    model, cfg, ck = load_model(a.ckpt)
    print(f"[ckpt] step={ck.get('step')} threads={a.threads} "
          f"loops={a.n_loops}(max={cfg.max_loops}) gate="
          f"{model.ngram.gate.item():.3f}/{model.ngram.wgate.item():.3f}", flush=True)
    t0 = time.time()
    r = sample_pass(model, a.data_dir, a.split, a.seq, a.batch,
                    a.sample_n, a.seed, a.n_loops)
    print(f"[RESULT] {os.path.basename(a.data_dir)}/{a.split}: "
          f"ppl={r['ppl']} loss={r['loss']} "
          f"tokens={r['tokens']:,} windows={r['windows']} ({r['secs']}s)", flush=True)
    if a.probes:
        ab = gate_ablation(model, n_loops=a.n_loops)
        print(f"[ablation] {ab}", flush=True)
        from tokenizer import CharTokenizer
        tok = CharTokenizer.load()
        for p in ["中国的首都是", "水的化学式是", "计算 12 + 35 等于"]:
            print(f"[gen] {p} -> {gen(model, tok, p, n_loops=a.n_loops)!r}", flush=True)
    print(f"[done] total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
