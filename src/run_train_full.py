#!/usr/bin/env python3
"""Fusion-1: FULL sequential pass over a large split (train) with resume support.

Unlike run_full_pass.py this walks the split in non-overlapping windows but
checkpoints progress (window index + running loss/token sums) to a JSON state
file atomically, so a 15-hour run can be interrupted and resumed without
losing work. Logs are appended, never truncated, across resumes.

Usage:
    python3 src/run_train_full.py --ckpt <last.pt> --split train \
        --seq 512 --batch 8 --threads 6 --state /workspace/fusion1-run/train_state.json
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Config, build_model  # noqa: E402


def save_state(path, st):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--data-root", default="/workspace/fusion1/data/clean_cn")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--log-every-win", type=int, default=2000)
    ap.add_argument("--state", default="/workspace/fusion1-run/train_state.json")
    ap.add_argument("--max-windows", type=int, default=0, help="0=until end of split")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    model = build_model(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    print(f"[train-full] step={ck.get('step')} params={sum(p.numel() for p in model.parameters()):,} "
          f"seq={a.seq} batch={a.batch} threads={a.threads}", flush=True)

    path = os.path.join(a.data_root, f"{a.split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(data)
    stride = a.seq
    nwin_total = (n - stride - 1 + stride - 1) // stride
    print(f"[train-full] {path} tokens={n:,} windows={nwin_total:,}", flush=True)

    # resume or fresh
    st = {"split": a.split, "seq": a.seq, "next_win": 0, "total_loss": 0.0,
          "total_tok": 0, "elapsed": 0.0, "done": False}
    if os.path.exists(a.state):
        with open(a.state) as f:
            prev = json.load(f)
        if prev.get("seq") == a.seq and prev.get("split") == a.split:
            st = prev
            if st.get("done"):
                print(f"[resume] state already done at win={st['next_win']:,}, "
                      f"nothing to do. (delete state file to force rerun)", flush=True)
                return
            print(f"[resume] from win={st['next_win']:,} tok={st['total_tok']:,} "
                  f"loss={st['total_loss']/max(st['total_tok'],1):.4f}", flush=True)
        else:
            print(f"[resume] state mismatch (seq/split) -> ignoring, fresh start", flush=True)
    start = time.time()
    end_win = nwin_total
    if a.max_windows > 0:
        end_win = min(nwin_total, st["next_win"] + a.max_windows)
    wins = list(range(st["next_win"], end_win))
    print(f"[train-full] processing wins [{st['next_win']:,}, {end_win:,}) "
          f"= {len(wins):,} windows", flush=True)

    last_report = st["next_win"]
    with torch.no_grad():
        for b0 in range(0, len(wins), a.batch):
            idxs = wins[b0:b0 + a.batch]
            xs, ys = [], []
            for w in idxs:
                s = w * stride
                xs.append(np.asarray(data[s:s + a.seq], dtype=np.int64))
                ys.append(np.asarray(data[s + 1:s + 1 + a.seq], dtype=np.int64))
            x = torch.from_numpy(np.stack(xs))
            y = torch.from_numpy(np.stack(ys))
            out = model(x, targets=y)
            nt = x.numel()
            st["total_loss"] += float(out["loss"]) * nt
            st["total_tok"] += nt
            st["next_win"] = idxs[-1] + 1
            st["elapsed"] += 0.0
            if st["next_win"] - last_report >= a.log_every_win or b0 == 0:
                last_report = st["next_win"]
                el = time.time() - start
                avg = st["total_loss"] / max(st["total_tok"], 1)
                rate = (st["total_tok"] - 0) / max(el, 1e-6)
                print(f"[train-full] win={st['next_win']:>9,}/{nwin_total:,} "
                      f"({100*st['next_win']/nwin_total:5.1f}%) tok={st['total_tok']:>12,} "
                      f"loss={avg:.4f} ppl={math.exp(min(avg,20)):7.2f} "
                      f"win/s={len(wins[:b0+len(idxs)])/max(el,1e-6):6.1f} "
                      f"elapsed={el/60:6.1f}min", flush=True)
                save_state(a.state, st)

    # finished this segment?
    if st["next_win"] >= nwin_total:
        st["done"] = True
    save_state(a.state, st)
    avg = st["total_loss"] / max(st["total_tok"], 1)
    print(f"[train-full] SEGMENT DONE next_win={st['next_win']:,} "
          f"avg_loss={avg:.4f} ppl={math.exp(min(avg,20)):.2f} "
          f"done={st['done']} elapsed={(time.time()-start)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
