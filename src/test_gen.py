#!/usr/bin/env python3
"""用最新 ckpt 测试模型回答：开满 loop=4，贪心解码，贪心可复现。"""
import os, sys, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Config, build_model
from tokenizer import CharTokenizer

RES = "/workspace/fusion1/results"
CLEAN = "/workspace/fusion1/data/clean_knowledge"

PROMPTS = [
    "中国的首都是",
    "水的化学式是",
    "计算 12 + 35 等于",
    "北京是中国的",
    "太阳从东方",
    "小明有3个苹果，妈妈又给了他2个，现在一共有",
    "<|user|>中国的首都是哪里？<|assistant|>",
    "春天来了，",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(RES, "fusion1_know_last.pt"))
    ap.add_argument("--n-loops", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prompts", default="", help="自定义 prompt, 用 ||| 分隔")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**dict(ck["cfg"]))
    cfg.max_seq = max(cfg.max_seq, 512)
    model = build_model(cfg)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    tok = CharTokenizer.load()
    print(f"[gen] ckpt={a.ckpt} step={ck.get('step')} loops={a.n_loops} "
          f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"[gen] gate char/word: ngram.use_word={model.ngram.use_word if model.ngram else False}", flush=True)

    prompts = a.prompts.split("|||") if a.prompts else PROMPTS
    for p in prompts:
        ids = torch.tensor([tok.encode(p)], dtype=torch.long)
        wid = torch.zeros_like(ids) if (model.ngram is not None and model.ngram.use_word) else None
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=a.max_new, temperature=0.0, top_k=1,
                                 eos_id=tok.eos_id, word_ids=wid, n_loops=a.n_loops)
        tail = tok.decode(out[0].tolist()[ids.shape[1]:])
        print(f"\n【{p}】\n  -> {tail!r}", flush=True)


if __name__ == "__main__":
    main()
