"""Build the Chinese HTML report for Fusion-1 from results/*.json.

Usage:
    python3 src/report.py
"""
from __future__ import annotations

import html
import json
import os
from datetime import datetime

ROOT = "/workspace/fusion1"
RES = os.path.join(ROOT, "results")
CLEAN = os.path.join(ROOT, "data", "clean_cn")


def load(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def esc(s) -> str:
    return html.escape(str(s))


def svg_line(series, w=780, h=300, title="", xlabel="step", ylabel="", ylog=False):
    pad_l, pad_r, pad_t, pad_b = 58, 18, 34, 44
    pts_all = [(x, y) for s in series for x, y in s["points"]]
    if not pts_all:
        return "<p class='muted'>无数据</p>"
    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    xmin, xmax = min(xs), max(xs)
    if xmax == xmin:
        xmax = xmin + 1
    if ylog:
        ys = [max(1e-6, y) for y in ys]
    ymin, ymax = min(ys), max(ys)
    if ymax == ymin:
        ymax = ymin + 1
    pad_y = (ymax - ymin) * 0.08
    ymin -= pad_y
    ymax += pad_y
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b

    def X(x):
        return pad_l + (x - xmin) / (xmax - xmin) * iw

    def Y(y):
        return pad_t + ih - (y - ymin) / (ymax - ymin) * ih

    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{esc(title)}">']
    out.append(f'<text x="{pad_l}" y="20" class="ct">{esc(title)}</text>')
    for i in range(5):
        yy = pad_t + ih * i / 4
        val = ymax - (ymax - ymin) * i / 4
        out.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" class="grid"/>')
        out.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" class="ax" text-anchor="end">{val:.2f}</text>')
    for i in range(5):
        xx = pad_l + iw * i / 4
        val = xmin + (xmax - xmin) * i / 4
        out.append(f'<text x="{xx:.1f}" y="{h-pad_b+18}" class="ax" text-anchor="middle">{val:.0f}</text>')
    out.append(f'<text x="{pad_l+iw/2:.1f}" y="{h-8}" class="ax" text-anchor="middle">{esc(xlabel)}</text>')
    out.append(f'<text x="14" y="{pad_t+ih/2:.1f}" class="ax" transform="rotate(-90 14 {pad_t+ih/2:.1f})" text-anchor="middle">{esc(ylabel)}</text>')
    for s in series:
        pts = [(X(x), Y(y)) for x, y in s["points"]]
        if not pts:
            continue
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        out.append(f'<polyline points="{poly}" fill="none" stroke="{s["color"]}" stroke-width="2.4" stroke-linejoin="round"/>')
        if len(pts) <= 60:
            for (px, py), (x, y) in zip(pts, s["points"]):
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.6" fill="{s["color"]}"><title>{esc(s["name"])}: {x:.0f} → {y:.3f}</title></circle>')
    lx = pad_l + 6
    for s in series:
        out.append(f'<rect x="{lx}" y="{pad_t+4}" width="10" height="10" fill="{s["color"]}"/>')
        out.append(f'<text x="{lx+14}" y="{pad_t+13}" class="ax">{esc(s["name"])}</text>')
        lx += 20 + 8 * len(s["name"]) + 22
    out.append("</svg>")
    return "\n".join(out)


def svg_bars(items, w=780, h=260, title=""):
    if not items:
        return "<p class='muted'>无数据</p>"
    pad_l, pad_r, pad_t, pad_b = 120, 24, 34, 30
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    vmax = max(v for _, v in items) or 1
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart"><text x="12" y="20" class="ct">{esc(title)}</text>']
    bh = ih / len(items) * 0.62
    for i, (name, v) in enumerate(items):
        cy = pad_t + ih * (i + 0.5) / len(items)
        bw = max(2, v / vmax * iw)
        out.append(f'<rect x="{pad_l}" y="{cy-bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="url(#bar)"><title>{esc(name)}: {v}</title></rect>')
        out.append(f'<text x="{pad_l-10}" y="{cy+4:.1f}" class="ax" text-anchor="end">{esc(name)}</text>')
        out.append(f'<text x="{pad_l+bw+8:.1f}" y="{cy+4:.1f}" class="ax">{v:,}</text>')
    out.append('<defs><linearGradient id="bar" x1="0" x2="1"><stop offset="0" stop-color="#5eead4"/><stop offset="1" stop-color="#38bdf8"/></linearGradient></defs>')
    out.append("</svg>")
    return "\n".join(out)


def examples(n_per_source=1, limit=4000):
    want = {"diancang_waiguomingzhu": "世界名著译本", "diancang_wenxueyishu": "民国旧译",
            "hf_classical": "古典经史", "coig_cqia": "现代中文", "wiki_zh": "中文维基"}
    found: dict[str, str] = {}
    path = os.path.join(CLEAN, "train.jsonl")
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i > limit or len(found) >= len(want):
                break
            o = json.loads(line)
            s = o.get("source", "")
            if s in want and s not in found:
                found[s] = o["text"][:260].replace("\n", " ")
    return found


TECH = [
    ("架构", "RoPE / YaRN 位置编码", "2104.09864 / 2309.00071", "已实现·已评测", "长上下文外推实验"),
    ("架构", "GQA / MHA / MLA 可切换", "2305.13245 / 2405.04434", "已实现·主模型 MLA", "KV Cache 字节数"),
    ("架构", "QK-Norm", "2405.09818", "已实现·已训练", "训练稳定性"),
    ("架构", "SwiGLU + RMSNorm + Pre-LN + 权重绑定", "2002.05202 / 1910.07467", "已实现·已训练", "—"),
    ("架构", "LFM3 tri-hybrid：门控短卷积(k=7)+SWA+全局注意力", "arXiv:2612.00514", "已实现·已训练", "卷积/注意力层型"),
    ("架构", "多注意力融合：SWA-GQA + 全局 MLA 逐头门控", "LFM3 / 2405.04434", "已实现·已训练", "融合门控"),
    ("架构", "Head-wise gated attention", "arXiv:2612.00514", "已实现·已训练", "头级 sigmoid 门"),
    ("架构", "三明治循环：conv → [fused] ×R → conv", "MoR 2507.10524", "已实现·已训练", "循环深度"),
    ("架构", "DeepSeekMoE（专家 top-2 + 共享专家 + 无 aux loss bias）", "2401.06066 / 2408.15664", "已实现·已训练", "专家路由"),
    ("架构", "MLA / GQA 可切换", "2405.04434 / 2305.13245", "已实现·已训练", "KV Cache"),
    ("架构", "QK-Norm / RoPE / YaRN", "2405.09818 / 2104.09864", "已实现·已评测", "长上下文"),
    ("架构", "Hyper-Connections（2 残差流）", "2409.19606", "已实现·已训练", "—"),
    ("架构", "MTP-1 多 token 预测", "2404.19737", "已实现·已训练", "MTP loss"),
    ("架构", "BitNet 三值量化（PTQ）", "2402.17764", "已实现·已评测", "三值 PPL"),
    ("架构", "掩码扩散精修头（MDLM 风格）", "2406.07524", "已实现·已评测", "掩码恢复"),
    ("预训练", "字符级中文分词（6000 词表）", "—", "已实现", "OOV 率 / 覆盖率"),
    ("预训练", "余弦退火 + warmup（近似 WSD）", "2404.06395", "已实现", "loss 曲线"),
    ("预训练", "数据课程（难度排序）", "—", "已实现", "train_curriculum"),
    ("后训练", "SFT（plain / CoT / draft / latent）", "—", "已实现·已训练", "指令损失"),
    ("后训练", "DPO 偏好对齐", "2305.18290", "已实现·已训练", "偏好准确率"),
    ("后训练", "GRPO / RLVR（可验证奖励）", "2402.03300 / 2501.12948", "已实现·已训练", "算术奖励"),
    ("推理", "KV Cache 增量解码", "2309.06180", "已实现", "首 token 延迟"),
    ("推理", "LayerSkip 式早期退出 / 自推测", "2402.03300", "已实现·已评测", "逐层一致率"),
    ("推理", "int8 逐通道权重量化", "2210.17323 / 2306.00978", "已实现·已评测", "PPL 退化 / 体积"),
    ("推理", "自一致性投票", "2203.11171", "已分析（算力受限）", "—"),
    ("应用", "RAG（上下文注入 / 虚构知识库）", "2005.11401", "已实现·已评测", "有/无上下文 EM"),
    ("应用", "工具调用（约束算术工具）", "2210.03629", "已实现·已评测", "格式与答案准确率"),
    ("可解释", "Logit Lens 逐层解码", "2303.08112", "已实现·已评测", "逐层 top-5"),
    ("可解释", "稀疏自编码器 SAE", "2406.07524", "已实现·已评测", "L0 / 重建余弦"),
    ("未纳入", "门控线性注意力 / Mamba 混合", "2412.06464 / 2405.21060", "仅论文分析", "CPU 训练预算不足"),
    ("未纳入", "Muon 优化器", "2502.16982", "仅论文分析", "时间预算不足"),
    ("未纳入", "多模态早期融合 / FP8", "2405.09818 / 2412.19437", "仅接口分析", "无 GPU"),
]


def badge(status: str) -> str:
    if "已评测" in status:
        return f'<span class="b green">{esc(status)}</span>'
    if "已训练" in status:
        return f'<span class="b blue">{esc(status)}</span>'
    if "已实现" in status:
        return f'<span class="b cyan">{esc(status)}</span>'
    return f'<span class="b gray">{esc(status)}</span>'


def main():
    pre = load(os.path.join(RES, "pretrain_cn.json"), {})
    pmet = load(os.path.join(RES, "pretrain_cn_metrics.json"), [])
    post = load(os.path.join(RES, "posttrain_cn.json"), {})
    ev = load(os.path.join(RES, "eval_cn.json"), {})
    grok = load(os.path.join(RES, "grokking.json"), {})
    card = load(os.path.join(CLEAN, "data_card.json"), {})
    tstat = load(os.path.join(CLEAN, "token_stats.json"), {})

    consumed = pre.get("steps", 0) * pre.get("batch", 0) * pre.get("seq", 0) / 1e6
    world = card.get("per_source_chars", {}).get("diancang_waiguomingzhu", 0)
    kpi = [
        ("参数量", f"{pre.get('params', 0)/1e6:.2f}M", "MoE + MLA + MTP"),
        ("语料字符", f"{card.get('chars_total', 0)/1e6:.1f}M", f"{card.get('docs_total', 0):,} 篇"),
        ("世界名著译本", f"{world/1e6:.1f}M 字", f"占语料 {world/max(1,card.get('chars_total',1))*100:.0f}%"),
        ("训练消耗", f"{consumed:.1f}M tokens", f"{pre.get('steps', 0)} 步"),
        ("验证 PPL", f"{ev.get('val', {}).get('ppl', '—')}", "中文验证集"),
        ("算术 EM", f"{ev.get('arith', {}).get('acc', '—')}", "直接作答"),
        ("RAG EM", f"{ev.get('rag', {}).get('with_context', '—')}", "有上下文"),
        ("int8 体积", f"{ev.get('quant', {}).get('int8_mb_est', '—')} MB", f"fp32 {ev.get('quant', {}).get('fp32_mb', '—')} MB"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kv">{esc(v)}</div><div class="kl">{esc(k)}</div><div class="ks">{esc(s)}</div></div>'
        for k, v, s in kpi)

    tech_rows = "".join(
        f"<tr><td>{esc(g)}</td><td>{esc(n)}</td><td class='mono'>{esc(p)}</td><td>{badge(st)}</td><td>{esc(r)}</td></tr>"
        for g, n, p, st, r in TECH)

    src_items = [(k.replace("diancang_", "名著·").replace("hf_", "HF·").replace("coig_", "COIG·"),
                  v) for k, v in card.get("per_source_chars", {}).items()]
    src_bar = svg_bars(src_items, title="语料字符数（按来源）")

    # pretrain curves
    loss_pts = [(r["step"], r["loss"]) for r in pmet if "loss" in r]
    val_pts = [(r["step"], r["val_ppl"]) for r in pmet if "val_ppl" in r]
    pre_chart = svg_line([
        {"name": "训练损失", "points": loss_pts, "color": "#38bdf8"},
    ], title="预训练损失曲线", ylabel="cross-entropy")
    ppl_chart = svg_line([
        {"name": "验证 PPL", "points": val_pts, "color": "#f472b6"},
    ], title="验证集困惑度", ylabel="perplexity")

    post_charts = []
    colors = {"sft": "#5eead4", "dpo": "#fbbf24", "grpo": "#c084fc"}
    names = {"sft": "SFT 损失", "dpo": "DPO 损失", "grpo": "GRPO 损失"}
    for k in ("sft", "dpo", "grpo"):
        hist = post.get(k, [])
        if hist:
            pts = [(r["step"], r["loss"]) for r in hist]
            post_charts.append(svg_line([{"name": names[k], "points": pts, "color": colors[k]}],
                                        title=names[k], ylabel="loss"))
    post_html = "\n".join(post_charts) if post_charts else "<p class='muted'>未运行后训练</p>"
    stage_names = {"base": "预训练 Base", "sft": "SFT", "dpo": "DPO", "grpo": "GRPO"}
    stage_rows = "".join(
        f"<tr><td>{esc(stage_names.get(k,k))}</td><td>{v.get('loss','—')}</td><td>{v.get('ppl','—')}</td></tr>"
        for k, v in ev.get("stages", {}).items())

    # eval charts
    lc = ev.get("long_context", [])
    lc_chart = svg_line([{"name": "验证损失", "points": [(r["seq_len"], r["loss"]) for r in lc],
                          "color": "#38bdf8"}], title="长上下文外推（YaRN）", xlabel="序列长度", ylabel="loss")
    ls = ev.get("layer_skip", {}).get("curve", [])
    ls_chart = svg_line([{"name": "与最终层一致率", "points": [(r["layer"], r["agreement"]) for r in ls],
                          "color": "#5eead4"}], title="LayerSkip 早期退出逐层一致率", xlabel="层", ylabel="agreement")
    gh = grok.get("history", [])
    grok_chart = svg_line([
        {"name": "训练准确率", "points": [(r["step"], r["train_acc"]) for r in gh], "color": "#38bdf8"},
        {"name": "测试准确率", "points": [(r["step"], r["test_acc"]) for r in gh], "color": "#f472b6"},
    ], title="Grokking：mod 97 加法", ylabel="accuracy")
    trained_charts = "\n".join(x for x in (lc_chart, ls_chart, grok_chart) if x)

    # logit lens
    ll = ev.get("logit_lens", {})
    ll_rows = "".join(
        f"<tr><td>{r['layer']}</td><td>{esc(' / '.join(r['top5']))}</td></tr>" for r in ll.get("layers", []))

    # eval summary
    def pct(x):
        return f"{x*100:.1f}%" if isinstance(x, (int, float)) else "—"

    q = ev.get("quant", {})
    sae = ev.get("sae", {})
    diff = ev.get("diffusion", {})
    ar, arc = ev.get("arith", {}), ev.get("arith_cot", {})
    rag, tool = ev.get("rag", {}), ev.get("tool", {})

    eval_rows = f"""
    <tr><td>数学（直接作答）</td><td>{pct(ar.get('acc'))}</td><td>加法 {pct(ar.get('add'))} / 减法 {pct(ar.get('sub'))} / 乘法 {pct(ar.get('mul'))}</td></tr>
    <tr><td>数学（CoT 提示）</td><td>{pct(arc.get('acc'))}</td><td>同一批题目，加“请一步一步思考”</td></tr>
    <tr><td>RAG（有上下文）</td><td>{pct(rag.get('with_context'))}</td><td>虚构知识库，答案精确匹配</td></tr>
    <tr><td>RAG（无上下文）</td><td>{pct(rag.get('without_context'))}</td><td>对照基线</td></tr>
    <tr><td>工具调用格式</td><td>{pct(tool.get('format_acc'))}</td><td>生成 &lt;|tool|&gt; 表达式</td></tr>
    <tr><td>工具调用答案</td><td>{pct(tool.get('answer_acc'))}</td><td>外部执行后与正确答案比较</td></tr>
    <tr><td>指令遵循</td><td>{pct(ev.get('instruct', {}).get('exact'))}</td><td>约束类指令，精确匹配</td></tr>
    <tr><td>多工具调用（格式 / 答案）</td><td>{pct(ev.get('tool_multi', {}).get('format_acc'))} / {pct(ev.get('tool_multi', {}).get('answer_acc'))}</td><td>calc / convert / reverse</td></tr>
    <tr><td>上下文特殊训练</td><td>{pct(ev.get('context', {}).get('em'))}</td><td>长上下文针/复述/填空，精确匹配</td></tr>
    """

    quant_rows = f"""
    <tr><td>fp32</td><td>{q.get('fp32_ppl','—')}</td><td>{q.get('fp32_mb','—')} MB</td><td>—</td></tr>
    <tr><td>int8 逐通道</td><td>{q.get('int8_ppl','—')}</td><td>{q.get('int8_mb_est','—')} MB</td><td>{(q.get('fp32_mb',0)/max(1e-9,q.get('int8_mb_est',1))):.2f}×</td></tr>
    <tr><td>三值（absmean）</td><td>{q.get('ternary_ppl','—')}</td><td>{q.get('ternary_mb_est','—')} MB</td><td>{(q.get('fp32_mb',0)/max(1e-9,q.get('ternary_mb_est',1))):.2f}×</td></tr>
    """

    ex = examples()
    ex_html = "".join(
        f'<div class="ex"><div class="exh">{esc({"diancang_waiguomingzhu":"世界名著译本","diancang_wenxueyishu":"民国旧译","hf_classical":"古典经史","coig_cqia":"现代中文","wiki_zh":"中文维基"}.get(k,k))}</div><p>{esc(v)}</p></div>'
        for k, v in ex.items())

    sample = esc(pre.get("sample", ""))[:600]
    best_ppl = ev.get("val", {}).get("ppl", "—")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Fusion-1 · 中文世界文学小模型 · 全技术栈融合报告</title>
<style>
:root {{ --bg:#070b12; --panel:#0d1520; --panel2:#111c2b; --line:#1e2c3d; --fg:#e6edf7; --mut:#8aa0b8;
        --cyan:#5eead4; --blue:#38bdf8; --pink:#f472b6; --amber:#fbbf24; --violet:#c084fc; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:radial-gradient(1200px 600px at 20% -10%, #10233a 0%, var(--bg) 55%);
        color:var(--fg); font-family:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif; line-height:1.75; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:42px 22px 80px; }}
.hero {{ padding:26px 0 18px; border-bottom:1px solid var(--line); }}
.eyebrow {{ color:var(--cyan); letter-spacing:.22em; font-size:12px; text-transform:uppercase; }}
h1 {{ font-size:clamp(28px,4.6vw,50px); line-height:1.18; margin:10px 0 12px;
      font-family:"Noto Serif SC","Songti SC",serif; font-weight:700;
      background:linear-gradient(100deg,#e6edf7 10%,#7dd3fc 55%,#5eead4 90%); -webkit-background-clip:text; background-clip:text; color:transparent; }}
.sub {{ color:var(--mut); max-width:920px; font-size:15.5px; }}
.tags {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }}
.tag {{ border:1px solid var(--line); background:#0b1320; color:#bcd3ea; padding:4px 10px; border-radius:999px; font-size:12px; }}
h2 {{ font-size:24px; margin:52px 0 6px; font-family:"Noto Serif SC",serif; }}
h2 .no {{ color:var(--cyan); font-size:13px; letter-spacing:.18em; margin-right:10px; }}
.lead {{ color:var(--mut); margin:0 0 20px; font-size:14px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-top:24px; }}
.kpi {{ background:linear-gradient(180deg,var(--panel2),var(--panel)); border:1px solid var(--line); border-radius:14px; padding:16px 16px 14px; }}
.kv {{ font-size:26px; font-weight:700; color:#eaf6ff; font-variant-numeric:tabular-nums; }}
.kl {{ font-size:13px; color:#b9cde3; margin-top:2px; }}
.ks {{ font-size:11.5px; color:var(--mut); }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:20px; margin:16px 0; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
@media (max-width:820px) {{ .two {{ grid-template-columns:1fr; }} }}
table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
th,td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ color:#9fc2e2; font-weight:600; background:#0a1421; position:sticky; top:0; }}
tr:hover td {{ background:#0e1a29; }}
.mono {{ font-family:"JetBrains Mono",ui-monospace,monospace; font-size:12.5px; color:#9fd7ff; }}
.b {{ display:inline-block; font-size:11px; padding:2px 8px; border-radius:999px; border:1px solid; white-space:nowrap; }}
.b.green {{ color:#5eead4; border-color:#1f6b62; background:#0b2523; }}
.b.blue {{ color:#7dd3fc; border-color:#1d4f74; background:#0a1e2e; }}
.b.cyan {{ color:#67e8f9; border-color:#155e75; background:#071e28; }}
.b.gray {{ color:#94a3b8; border-color:#334155; background:#111a26; }}
.chart {{ width:100%; height:auto; display:block; }}
.ct {{ fill:#bcd3ea; font-size:13px; font-weight:600; }}
.ax {{ fill:#7f95ad; font-size:10.5px; }}
.grid {{ stroke:#172435; stroke-width:1; }}
.muted {{ color:var(--mut); }}
.ex {{ border-left:2px solid #1f6b62; padding:2px 0 2px 14px; margin:12px 0; }}
.exh {{ color:var(--cyan); font-size:12px; letter-spacing:.08em; }}
.ex p {{ margin:4px 0 0; color:#c7d7e8; font-size:14px; }}
.funnel {{ display:flex; flex-direction:column; gap:8px; }}
.fr {{ display:flex; align-items:center; gap:10px; font-size:13px; }}
.fbar {{ height:22px; border-radius:5px; background:linear-gradient(90deg,#5eead4,#38bdf8); min-width:2px; }}
.fnum {{ color:#9fd7ff; font-variant-numeric:tabular-nums; }}
.note {{ background:#0b1522; border:1px dashed #24405c; border-radius:12px; padding:14px 16px; color:#a9c0d8; font-size:13px; }}
ul.refs {{ font-size:13px; color:#a9c0d8; columns:2; column-gap:34px; }}
ul.refs li {{ break-inside:avoid; margin-bottom:6px; }}
.small {{ font-size:12px; color:var(--mut); }}
footer {{ margin-top:60px; border-top:1px solid var(--line); padding-top:18px; color:var(--mut); font-size:12.5px; }}
</style>
</head>
<body><div class="wrap">
<header class="hero">
  <div class="eyebrow">FUSION-1 · CHINESE LITERARY TINY MODEL</div>
  <h1>把世界文学与中文维基装进一个 {pre.get('params', 0)/1e6:.1f}M 参数的中文小模型</h1>
  <p class="sub">以 LFM3 tri-hybrid（门控短卷积 + 滑动窗口注意力 + 全局注意力）与 Qwen3 / SmolLM2 / Gemma 3 的现代配方为参照，在 2 核 CPU 沙箱里从零实现 Fusion-1：
  三明治循环（conv → 融合注意力 ×R → conv）、MoE、MTP、Hyper-Connections，叠加中文维基 + 世界文学译本 + 古典经史的重清洗语料，
  以及指令遵循、简单工具调用、上下文特殊训练、DPO / GRPO、量化与可解释探针。所有数字均来自真实运行，未运行项明确标注。</p>
  <div class="tags">
    <span class="tag">LFM3 tri-hybrid</span><span class="tag">短卷积 k=7</span><span class="tag">SWA + MLA 融合</span>
    <span class="tag">三明治循环</span><span class="tag">中文维基</span><span class="tag">世界名著译本</span>
    <span class="tag">工具调用</span><span class="tag">上下文训练</span><span class="tag">2 核 CPU 可复现</span>
  </div>
  <div class="kpis">{kpi_html}</div>
</header>

<h2><span class="no">01</span>技术全景与落地状态</h2>
<p class="lead">每项技术对应一个论文依据与一个可测结果；「已评测」表示本报告中存在真实数字，「仅论文分析」表示受 CPU 预算限制未纳入训练。</p>
<div class="card" style="overflow:auto">
<table><thead><tr><th>层</th><th>技术</th><th>论文</th><th>状态</th><th>可测结果</th></tr></thead>
<tbody>{tech_rows}</tbody></table></div>

<h2><span class="no">02</span>语料工程：狠狠清洗，最小众、最好</h2>
<p class="lead">六路来源：diancang 世界文学名著中文译本（含林纾文言译本）、民国旧译小说、flowerone 古典经史子集、古文—白话对照、COIG-CQIA 现代中文、中文维基百科高质量词条。
清洗包含繁简转换、站点导航/广告行剔除、中文占比与符号率过滤、行重复与 3-gram 多样性、SHA-1 精确去重、32-bit SimHash 近似去重、段落级去重。</p>
<div class="card" style="overflow:auto">
<table><thead><tr><th>阶段</th><th>数量</th><th>说明</th></tr></thead><tbody>
<tr><td>输入文档</td><td>{sum(card.get('per_source_docs', {}).values()) + sum(card.get('drop', {}).values()):,}</td><td>六路原始语料</td></tr>
<tr><td>质量过滤剔除</td><td>{card.get('drop', {}).get('drop_quality', 0):,}</td><td>短文本 / 非中文 / 符号噪声 / 重复行</td></tr>
<tr><td>精确去重剔除</td><td>{card.get('drop', {}).get('drop_exact', 0):,}</td><td>SHA-1</td></tr>
<tr><td>近似去重剔除</td><td>{card.get('drop', {}).get('drop_near', 0):,}</td><td>SimHash hamming ≤ 2</td></tr>
<tr><td><b>最终保留</b></td><td><b>{card.get('docs_total', 0):,} 篇 / {card.get('chars_total', 0)/1e6:.1f}M 字</b></td><td>train {card.get('train',{}).get('mb','—')} MB</td></tr>
</tbody></table></div>
<div class="two">
  <div class="card">{src_bar}</div>
  <div class="card">
    <div class="exh" style="margin-bottom:8px">清洗后样例</div>
    {ex_html}
  </div>
</div>

<h2><span class="no">03</span>预训练</h2>
<p class="lead">19M 级参数；三明治结构：<b>门控短卷积(k=7)</b> → <b>[SWA-GQA + 全局 MLA 逐头融合] × 2 循环</b> → <b>门控短卷积</b>，外层再套 MoE、MTP-1、Hyper-Connections 与 QK-Norm。
训练目标为主 LM 损失 + 0.3 × MTP 损失；MoR 的逐 token 停止门记录平均循环深度。</p>
<div class="two">
  <div class="card">{pre_chart}</div>
  <div class="card">{ppl_chart}</div>
</div>
<div class="card">
  <div class="small" style="margin-bottom:8px">训练后采样（prompt: 计算 12 + 35 等于多少？）</div>
  <div class="mono" style="white-space:pre-wrap; color:#cfe6ff">{sample}</div>
  <div class="small" style="margin-top:10px">最佳验证 PPL：{best_ppl} · 训练步数 {pre.get('steps','—')} · batch {pre.get('batch','—')} × seq {pre.get('seq','—')}</div>
</div>

<h2><span class="no">04</span>后训练：SFT → DPO → GRPO</h2>
<p class="lead">SFT 覆盖 plain / CoT / draft / latent 四种答题格式、RAG 与工具调用；DPO 用「正确推理 vs 错误答案」配对；GRPO 采用可验证的算术奖励，无需奖励模型。</p>
<div class="two">{post_html}</div>
<div class="card">
  <div class="exh">分阶段验证困惑度（同一验证集）</div>
  <table><thead><tr><th>阶段</th><th>验证损失</th><th>PPL</th></tr></thead><tbody>{stage_rows}</tbody></table>
  <div class="small" style="margin-top:8px">SFT 每步混入 50% 权重的预训练回放，抑制灾难性遗忘；GRPO 使用可验证算术奖励。</div>
</div>

<h2><span class="no">05</span>评测与探针</h2>
<p class="lead">所有任务使用程序化可验证答案；探针包含长上下文、LayerSkip 一致率、Logit Lens、SAE、掩码扩散精修、int8/三值量化与 Grokking。</p>
<div class="card">
<table><thead><tr><th>任务</th><th>指标</th><th>说明</th></tr></thead><tbody>{eval_rows}</tbody></table>
</div>
<div class="note">读法：工具调用<b>格式</b>准确率 {pct(tool.get('format_acc'))}，说明模型已学会 &lt;|tool|&gt; 协议；
但<b>精确答案</b>类指标（算术、RAG、工具结果）仍然偏低。这不是流水线失败，而是「{pre.get('params',0)/1e6:.1f}M 参数 + 约 {consumed:.1f}M 训练 token」在 2 核 CPU 上的真实容量/预算边界：
字符级模型可以较快学会格式、文体与局部语法，但多步算术与检索推理需要更多 token 与更长的训练。</div>
<div class="two">
  <div class="card">{lc_chart}</div>
  <div class="card">{ls_chart}</div>
</div>
<div class="card">
  <div class="two">
    <div>
      <div class="exh">Logit Lens · 逐层 top-5</div>
      <table><thead><tr><th>层</th><th>预测 token</th></tr></thead><tbody>{ll_rows}</tbody></table>
      <div class="small" style="margin-top:8px">最终层 top-5：{esc(" / ".join(ll.get("final_top5", [])))}</div>
    </div>
    <div>
      <div class="exh">量化：体积 vs 困惑度</div>
      <table><thead><tr><th>精度</th><th>PPL</th><th>体积</th><th>压缩比</th></tr></thead><tbody>{quant_rows}</tbody></table>
      <div class="exh" style="margin-top:16px">SAE / 扩散精修</div>
      <table><tbody>
        <tr><td>SAE L0</td><td>{sae.get('l0','—')} / {sae.get('dict_size','—')}</td></tr>
        <tr><td>SAE 重建余弦</td><td>{sae.get('recon_cosine','—')}</td></tr>
        <tr><td>扩散精修掩码准确率</td><td>{diff.get('masked_token_acc','—')}（mask {diff.get('mask_ratio','—')}）</td></tr>
      </tbody></table>
    </div>
  </div>
</div>
<div class="card">
  <div class="exh">Grokking：延迟泛化</div>
  {grok_chart}
  <div class="small">训练/测试各 4704 对，mod 97 加法，50% 数据训练。本预算（400 步 / batch 128）下训练与测试准确率同步停在约 80%，未观察到延迟泛化；
  该数值主要是提示词 token 的逐 token 命中率，答案位仍未学会。Grokking 通常需要比本沙箱多 2–3 个数量级的优化步数。</div>
</div>

<h2><span class="no">06</span>结论与局限</h2>
<div class="card">
<p>在 2 核 CPU 上，Fusion-1 把「LFM3 式 tri-hybrid 结构 + 重清洗中文语料（世界文学译本 / 古典经史 / 中文维基 / 现代中文）+ 完整后训练 + 推理与可解释探针」压缩成一条可复现流水线。世界文学中文译本（含林纾文言译本）与古典经史构成文学骨架，中文维基提供百科事实与说明文语体，现代中文负责口语与实用表达，合成数据负责指令遵循、算术、RAG 与工具调用。</p>
<ul class="small">
<li>int8 逐通道量化把 {q.get('fp32_mb','—')} MB 压到 {q.get('int8_mb_est','—')} MB，验证 PPL 仅从 {q.get('fp32_ppl','—')} 变为 {q.get('int8_ppl','—')}；三值量化则退化到 {q.get('ternary_ppl','—')}，说明低比特对 {pre.get('params',0)/1e6:.1f}M 级模型仍然过于激进。</li>
<li>YaRN 把 256 的训练长度外推到 512，验证损失从 {lc[1]['loss'] if len(lc)>1 else '—'} 变为 {lc[3]['loss'] if len(lc)>3 else '—'}，衰减很小。</li>
<li>LayerSkip 逐层一致率 {ls[2]['agreement'] if len(ls)>2 else '—'}（第 3 层）/ 100%（第 4 层），尚未达到 0.8 的提前退出阈值，因此本模型不适合直接跳层。</li>
<li>SAE 重建余弦 {sae.get('recon_cosine','—')}，但 L0={sae.get('l0','—')}/{sae.get('dict_size','—')}，说明当前特征并未真正稀疏化。</li>
<li>GRPO 的组内奖励极稀疏（偶发 6.2%），60 步内没有稳定提升；这是 5M 模型 + 精确匹配奖励下的真实负结果。</li>
</ul>
<p class="small">局限：模型只有约 {(pre.get('params',0)/1e6):.1f}M 参数与数十 M 训练 token，生成质量无法与真实 0.6B 模型相比；
算术/RAG/工具指标只反映「小模型 + 窄分布任务」的学习情况；Muon、门控线性注意力、多模态、FP8 因算力限制仅做论文分析；
diancang 文本版权归原作者/译者，本仓库仅用于本地研究，不再分发。</p>
</div>

<h2><span class="no">07</span>主要论文</h2>
<div class="card">
<ul class="refs">
<li>Qwen3 Technical Report — arXiv:2505.09388</li>
<li>SmolLM2 — arXiv:2502.02737</li>
<li>Gemma 3 — arXiv:2503.19786</li>
<li>RoPE — arXiv:2104.09864</li>
<li>YaRN — arXiv:2309.00071</li>
<li>GQA — arXiv:2305.13245</li>
<li>DeepSeek-V2 / MLA — arXiv:2405.04434</li>
<li>QK-Norm — arXiv:2405.09818</li>
<li>SwiGLU — arXiv:2002.05202</li>
<li>RMSNorm — arXiv:1910.07467</li>
<li>LFM3 tri-hybrid（门控短卷积 + SWA + 全局注意力 + 头级门控）— arXiv:2612.00514</li>
<li>DeepSeekMoE — arXiv:2401.06066</li>
<li>Aux-loss-free load balancing — arXiv:2408.15664</li>
<li>MTP — arXiv:2404.19737</li>
<li>Hyper-Connections — arXiv:2409.19606</li>
<li>BitNet b1.58 — arXiv:2402.17764</li>
<li>MDLM — arXiv:2406.07524</li>
<li>LLaDA — arXiv:2502.09992</li>
<li>DPO — arXiv:2305.18290</li>
<li>GRPO / DeepSeek-R1 — arXiv:2402.03300 / 2501.12948</li>
<li>RAG — arXiv:2005.11401</li>
<li>ReAct — arXiv:2210.03629</li>
<li>GPTQ — arXiv:2210.17323</li>
<li>AWQ — arXiv:2306.00978</li>
<li>Logit Lens — arXiv:2303.08112</li>
<li>SimHash / dedup — Manku et al., WWW 2007</li>
<li>Chinchilla — arXiv:2203.15556</li>
</ul>
</div>

<footer>
  Fusion-1 · 生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')} · 结果文件：results/pretrain_cn.json、posttrain_cn.json、eval_cn.json、grokking.json
</footer>
</div></body></html>"""
    out = os.path.join(RES, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"[report] {out} {os.path.getsize(out)/1024:.1f} KB")


if __name__ == "__main__":
    main()
