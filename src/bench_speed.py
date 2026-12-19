"""基准测试训练吞吐，量化提速手段。固定4核配额下的真实数据。"""
import os, sys, time, argparse
os.environ["OMP_NUM_THREADS"] = "1"
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, build_model

RES = "/workspace/fusion1/results"

def bench(cfg, batch, seq, threads, use_compile, amp, steps=20, warmup=3):
    torch.set_num_threads(threads)
    model = build_model(cfg)
    model.train()
    if use_compile:
        model = torch.compile(model, mode="reduce-overhead")
    x = torch.randint(0, cfg.vocab_size, (batch, seq))
    y = torch.randint(0, cfg.vocab_size, (batch, seq))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # warmup
    for _ in range(warmup):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            out = model(x, targets=y)
        opt.zero_grad(set_to_none=True); out["loss"].backward(); opt.step()
    t0 = time.time()
    for _ in range(steps):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            out = model(x, targets=y)
        opt.zero_grad(set_to_none=True); out["loss"].backward(); opt.step()
    dt = time.time() - t0
    tok_s = batch * seq * steps / dt
    return tok_s, dt / steps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ck = torch.load(f"{RES}/fusion1_know_last.pt", map_location="cpu", weights_only=False)
    cfg = Config(**dict(ck["cfg"]))
    print(f"cfg: d={cfg.d_model} ffn={cfg.ffn_hidden} vocab={cfg.vocab_size} loops={cfg.train_loop_min}-{cfg.train_loop_max}")
    print("=" * 70)
    # 基准配置：batch8 seq512 amp开（和实战一致）
    tests = [
        ("线程4 / batch8 seq512 / AMP", dict(batch=8, seq=512, threads=4, use_compile=False, amp=True)),
        ("线程2 / batch8 seq512 / AMP", dict(batch=8, seq=512, threads=2, use_compile=False, amp=True)),
        ("线程4 / batch8 seq512 / FP32", dict(batch=8, seq=512, threads=4, use_compile=False, amp=False)),
        ("线程4 / batch16 seq512 / AMP", dict(batch=16, seq=512, threads=4, use_compile=False, amp=True)),
        ("线程4 / batch8 seq256 / AMP", dict(batch=8, seq=256, threads=4, use_compile=False, amp=True)),
    ]
    if not a.quick:
        tests.append(("线程4 / batch8 seq512 / AMP / COMPILE", dict(batch=8, seq=512, threads=4, use_compile=True, amp=True)))
    for name, kw in tests:
        steps = 8 if a.quick else 20
        try:
            tok_s, sps = bench(cfg, steps=steps, **kw)
            print(f"{name:42s} {tok_s:7.0f} tok/s  {sps:.3f}s/step")
        except Exception as e:
            print(f"{name:42s} ERR {str(e)[:60]}")

if __name__ == "__main__":
    main()
