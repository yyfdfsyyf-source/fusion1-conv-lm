"""Fusion-1 Conv: pure-CNN, looped (recurrent-depth) multi-scale gated causal LM.

Topology: Prelude(2) -> Core(4 shared) x K -> Coda(2)
No attention, no MoE, no positional embedding: causality comes only from
left-padded depthwise causal convolutions. Depth is traded for recurrence:
the same 4 core blocks are re-applied K times, with per-loop FiLM and a
learned injection of the embedded input at every loop.

Reference design: Looped Transformers / recurrent-depth + LFM-style gated
short convolutions and multi-scale dilations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    """Back-compatible config: unknown kwargs are accepted and ignored."""

    def __init__(
        self,
        vocab_size: int = 6000,
        d_model: int = 384,
        ffn_hidden: int = 1024,
        kernel_size: int = 7,
        max_seq: int = 512,
        prelude_dilations: tuple[int, ...] = (1, 2),
        core_dilations: tuple[int, ...] = (1, 2, 8, 32),
        coda_dilations: tuple[int, ...] = (1, 1),
        max_loops: int = 4,
        train_loop_min: int = 2,
        train_loop_max: int = 3,
        loop_drop: float = 0.05,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        layer_scale_init: float | None = None,
        use_head_attn: bool = False,
        use_tail_attn: bool = False,
        attn_window: int = 128,
        attn_heads: int = 6,
        attn_kv_heads: int = 2,
        attn_head_dim: int = 64,
        use_dense: bool = False,
        dense_scale: float = 1.0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.ffn_hidden = ffn_hidden
        self.kernel_size = kernel_size
        self.max_seq = max(max_seq, 512)
        self.prelude_dilations = tuple(prelude_dilations)
        self.core_dilations = tuple(core_dilations)
        self.coda_dilations = tuple(coda_dilations)
        self.max_loops = max_loops
        self.train_loop_min = train_loop_min
        self.train_loop_max = train_loop_max
        self.loop_drop = loop_drop
        self.dropout = dropout
        self.norm_eps = norm_eps
        self.layer_scale_init = layer_scale_init
        self.use_head_attn = use_head_attn
        self.use_tail_attn = use_tail_attn
        self.attn_window = attn_window
        self.attn_heads = attn_heads
        self.attn_kv_heads = attn_kv_heads
        self.attn_head_dim = attn_head_dim
        self.use_dense = use_dense
        self.dense_scale = dense_scale
        self.extra = kwargs

    @property
    def n_layers(self) -> int:
        return len(self.prelude_dilations) + len(self.core_dilations) + len(self.coda_dilations)

    def __getattr__(self, item):
        # serve legacy attribute lookups (n_heads, use_moe, ...) as None
        if item.startswith("__"):
            raise AttributeError(item)
        return None

    def __repr__(self) -> str:
        return (f"Config(d={self.d_model}, ffn={self.ffn_hidden}, core={self.core_dilations}, "
                f"loops={self.train_loop_min}-{self.train_loop_max}/{self.max_loops}, "
                f"seq={self.max_seq}, vocab={self.vocab_size})")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


class MultiScaleGatedCausalConv1d(nn.Module):
    """Dilated depthwise causal conv + dense local k=3 branch + conv-gated modulation."""

    def __init__(self, d_model: int, kernel_size: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.local_pad = 2
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size, dilation=dilation,
                                 groups=d_model, bias=True)
        self.local_conv = nn.Conv1d(d_model, d_model, 3, groups=d_model, bias=False)
        self.gate_conv = nn.Conv1d(d_model, d_model, 3, groups=d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_t, g_t = u.transpose(1, 2), gate.transpose(1, 2)
        u_main = self.dw_conv(F.pad(u_t, (self.left_pad, 0)))
        u_local = self.local_conv(F.pad(u_t, (self.local_pad, 0)))
        g_ctx = self.gate_conv(F.pad(g_t, (self.local_pad, 0)))
        y = (u_main + u_local) * F.silu(g_ctx)
        return self.dropout(self.out_proj(y.transpose(1, 2)))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(a) * b))


class ConvBlock(nn.Module):
    def __init__(self, d_model, kernel_size, dilation, n_steps, ls_init,
                 norm_eps, ffn_hidden, dropout):
        super().__init__()
        self.norm_conv = RMSNorm(d_model, norm_eps)
        self.conv = MultiScaleGatedCausalConv1d(d_model, kernel_size, dilation, dropout)
        self.norm_ffn = RMSNorm(d_model, norm_eps)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, dropout)
        self.ls_conv = nn.Parameter(torch.full((d_model,), ls_init))
        self.ls_ffn = nn.Parameter(torch.full((d_model,), ls_init))
        self.step_film = nn.Parameter(torch.zeros(n_steps, d_model)) if n_steps > 1 else None

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        h = self.norm_conv(x)
        if self.step_film is not None:
            h = h * (1.0 + self.step_film[step].to(h.dtype))
        x = x + self.ls_conv.to(x.dtype) * self.conv(h)
        x = x + self.ls_ffn.to(x.dtype) * self.ffn(self.norm_ffn(x))
        return x


class GQASlidingAttention(nn.Module):
    """Sealed GQA attention with sliding-window causal mask (no FFN after it).

    The output projection is zero-initialised, so at init the block adds exactly
    zero to the residual stream and the model is bit-exact with the pure-conv
    version. Training then "soft unlocks" it.
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int,
                 window: int, norm_eps: float = 1e-6):
        super().__init__()
        self.nh, self.nkv, self.hd = n_heads, n_kv_heads, head_dim
        self.window = window
        self.norm = RMSNorm(d_model, norm_eps)
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._mask_cache: dict = {}

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, d = x.shape
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        freqs = torch.einsum("t,f->tf", pos, self.inv_freq.float())
        cos, sin = torch.cos(freqs)[None, None], torch.sin(freqs)[None, None]
        xf = x.float()
        x1, x2 = xf[..., ::2], xf[..., 1::2]
        y = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
        return y.to(x.dtype)

    def _mask(self, t: int, device) -> torch.Tensor:
        key = (t, str(device))
        if key not in self._mask_cache:
            i = torch.arange(t, device=device)[:, None]
            j = torch.arange(t, device=device)[None, :]
            self._mask_cache[key] = (j <= i) & (j > i - self.window)
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(b, t, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.nkv, self.hd).transpose(1, 2)
        q, k = self._rope(q), self._rope(k)
        if self.nkv != self.nh:
            rep = self.nh // self.nkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self._mask(t, x.device))
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(y)


class FusionConv(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        l_eff = (len(cfg.prelude_dilations) + len(cfg.core_dilations) * cfg.train_loop_max
                 + len(cfg.coda_dilations))
        ls_init = cfg.layer_scale_init if cfg.layer_scale_init is not None else 1.0 / math.sqrt(2.0 * l_eff)

        def stage(dils, n_steps):
            return nn.ModuleList([ConvBlock(d, cfg.kernel_size, dl, n_steps, ls_init,
                                            cfg.norm_eps, cfg.ffn_hidden, cfg.dropout)
                                  for dl in dils])

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.prelude = stage(cfg.prelude_dilations, 1)
        self.core = stage(cfg.core_dilations, cfg.max_loops)
        self.coda = stage(cfg.coda_dilations, 1)
        self.inject = nn.Parameter(torch.ones(cfg.max_loops, d))
        self.norm_f = RMSNorm(d, cfg.norm_eps)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # --- sealed upgrades (zero-init -> bit-exact fallback to pure conv) ---
        n_slots = 1 + cfg.max_loops + 1  # prelude,每个 loop, coda
        self.head_attn = (GQASlidingAttention(d, cfg.attn_heads, cfg.attn_kv_heads,
                                              cfg.attn_head_dim, cfg.attn_window, cfg.norm_eps)
                          if cfg.use_head_attn else None)
        self.tail_attn = (GQASlidingAttention(d, cfg.attn_heads, cfg.attn_kv_heads,
                                              cfg.attn_head_dim, cfg.attn_window, cfg.norm_eps)
                          if cfg.use_tail_attn else None)
        if cfg.use_dense:
            self.dense_norm = nn.ModuleList([RMSNorm(d, cfg.norm_eps) for _ in range(n_slots)])
            self.dense_w = nn.Parameter(torch.zeros(cfg.max_loops + 2, n_slots))
        self.layers = list(self.prelude) + list(self.core) + list(self.coda)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.startswith(("head_attn.o_proj", "tail_attn.o_proj")):
                    nn.init.zeros_(module.weight)  # sealed attention output
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Conv1d):
                if name.endswith(("dw_conv", "gate_conv")):
                    nn.init.zeros_(module.weight)
                    with torch.no_grad():
                        module.weight[:, 0, -1] = 1.0
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.1)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 1.0 if name.endswith("gate_conv") else 0.0)

    def _sample_k(self) -> int:
        if not self.training:
            return self.cfg.train_loop_max
        if self.cfg.loop_drop > 0.0 and torch.rand(()).item() < self.cfg.loop_drop:
            return 0
        return int(torch.randint(self.cfg.train_loop_min, self.cfg.train_loop_max + 1, (1,)).item())

    def _dense(self, slots, row: int) -> torch.Tensor:
        """RMSNorm-normalised mix of earlier stage outputs, gated by zero-init weights."""
        w = self.dense_w[row, :len(slots)].to(slots[0].dtype)
        acc = self.dense_norm[0](slots[0]) * w[0]
        for i in range(1, len(slots)):
            acc = acc + self.dense_norm[i](slots[i]) * w[i]
        return acc * self.cfg.dense_scale

    def forward(self, input_ids, targets=None, n_loops=None, collect_hidden=False):
        x0 = self.tok_emb(input_ids)
        h = x0
        hiddens = []
        if self.head_attn is not None:
            h = h + self.head_attn(h)
        for blk in self.prelude:
            h = blk(h, 0)
            if collect_hidden:
                hiddens.append(h)
        slots = [h] if self.cfg.use_dense else None
        k = self._sample_k() if n_loops is None else int(n_loops)
        for step in range(k):
            s = min(step, self.cfg.max_loops - 1)
            if slots is not None and step > 0:
                h = h + self._dense(slots, min(step - 1, self.cfg.max_loops - 1))
            for blk in self.core:
                h = blk(h, s)
                if collect_hidden:
                    hiddens.append(h)
            h = h + self.inject[s].to(h.dtype) * x0
            if slots is not None:
                slots.append(h)
        if slots is not None:
            h = h + self._dense(slots, self.cfg.max_loops - 1)
        for blk in self.coda:
            h = blk(h, 0)
            if collect_hidden:
                hiddens.append(h)
        if slots is not None:
            slots.append(h)
            h = h + self._dense(slots, self.cfg.max_loops)
        if self.tail_attn is not None:
            h = h + self.tail_attn(h)
        logits = self.lm_head(self.norm_f(h))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        out = {"logits": logits, "loss": loss, "lm_loss": loss,
               "aux": torch.zeros((), device=logits.device), "avg_depth": float(max(1, k))}
        if collect_hidden:
            out["hiddens"] = hiddens
        return out

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=64, temperature=0.8, top_k=40,
                 eos_id=None, n_loops=None, repetition_penalty=1.1,
                 memory=None, mem_boost=8.0, mem_hard=False):
        self.eval()
        for _ in range(max_new_tokens):
            idx = input_ids[:, -self.cfg.max_seq:]
            logits = self(idx, n_loops=n_loops)["logits"][:, -1, :]
            if memory is not None:
                logits = memory.apply(idx[0].tolist(), logits, boost=mem_boost, hard=mem_hard)
            if repetition_penalty != 1.0:
                for b in range(logits.size(0)):
                    seen = torch.unique(idx[b, -64:])
                    sc = logits[b, seen]
                    logits[b, seen] = torch.where(sc < 0, sc * repetition_penalty,
                                                  sc / repetition_penalty)
            logits = logits / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return input_ids


def build_model(cfg: Config) -> FusionConv:
    return FusionConv(cfg)


# ---------------------------------------------------------------------------
# legacy symbols so auxiliary scripts can still import
# ---------------------------------------------------------------------------
class RoPE:
    def __init__(self, *args, **kwargs):
        self.dim = args[0] if args else 32


class DiffusionRefiner(nn.Module):
    """Small bidirectional conv denoiser kept for interface compatibility."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.emb = nn.Embedding(cfg.vocab_size, d)
        self.net = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2), nn.SiLU(),
            nn.Conv1d(d, d, 5, padding=2), nn.SiLU(),
        )
        self.head = nn.Linear(d, cfg.vocab_size)

    def forward(self, input_ids, *args, **kwargs):
        h = self.emb(input_ids).transpose(1, 2)
        h = self.net(h).transpose(1, 2)
        return {"logits": self.head(h)}
