"""黑名单清洗：只删明确垃圾，其余全保留（不用白名单，不砍知识）。

与白名单(brute_clean.py)的区别：
  - 白名单：只留命中高专有度知识词的，砍掉 89% —— 太狠
  - 黑名单：只删命中明确垃圾的，其余全留 —— 保住 300M 语料量

分层策略（避免误杀真知识，诊断证明裸词"居民/本书/记者/先生/格局/近日"误杀严重）：
  L1 命中即删：硬噪声(乱码/百科编辑/来源标注/问答残留) + 强政治宣传词
  L2 句式删：新闻叙事(记者...报道/据...报道)、人物传记(出生+生平+逝世组合)
  L3 累计删：观点/鸡汤/教程/生活弱信号，命中>=2 个才删（单个不删，避免"格局/究竟/让我们"误伤）
  textbook / classical：无条件全保留

用法:
  python3 blacklist_clean.py --diagnose
  python3 blacklist_clean.py --emit
"""
from __future__ import annotations
import argparse, json, random, re, collections

SRC = "/workspace/fusion1/data/clean_knowledge/knowledge_300m.jsonl"
OUT = "/workspace/fusion1/data/clean_knowledge/knowledge_bl.jsonl"

# L1-a 硬噪声：乱码 / 百科编辑邀请 / 来源标注 / 问答残留 / 广告 —— 命中即删
HARD = re.compile(
    r"编辑词条|获取\d+个金币|欢迎各位|本词条.{0,8}无参考资料|"
    r"来源[:：]|出处[:：]|责任编辑|审稿|免责声明|转载请注明|"
    r"扫码关注|点击上方|版权归.{0,10}所有|未经授权|"
    r"锟斤拷|\ufffd|ï¿½|Ã[\\u0080-\\u00ff]|"
    r"提问者|最佳答案|回答者|浏览\d+次|采纳回答"
)

# L1-b 强政治宣传：精确口号词，命中即删（这些不是知识）
POLI = re.compile(
    r"习近平|十九大|二十大|不忘初心|牢记使命|社会主义核心价值观|伟大复兴|"
    r"中国梦|贯彻落实|精神为指导|全会精神|供给侧结构性改革|脱贫攻坚战|"
    r"全面建成小康社会|两个一百年|四个意识|两个维护"
)

# L2 新闻叙事句式：记者...报道 / 据...报道了解 / 本网讯 —— 句式才删，裸"记者/近日"不删
NEWS = re.compile(
    r"记者.{0,8}(报道|获悉|采访|拍摄)|据.{0,4}(报道|了解|消息)|"
    r"本网讯|中新网|新华社.{0,6}(电|讯)|通讯员"
)

# L2 人物传记句式：严格组合，裸"逝世/曾任/先生"不删（会误杀马克思逝世悼文等知识）
BIO = re.compile(
    r"(出生于|生于)\d{4}年.{0,200}(逝世|享年|生平)|"
    r"曾任.{0,40}(部长|局长|省长|市长|主席|总理)|"
    r"享年\d+岁|生平事迹"
)

# L3 弱信号（观点/鸡汤/教程/生活/书籍介绍）：单个不删，命中>=2 才删
#   去掉了误杀严重的裸词：居民/格局/究竟/让我们/本书/内容简介/近日/日前/现场
WEAK = re.compile(
    r"我们应该|让我们|感悟|心灵鸡汤|感恩|正能量|修行|"
    r"我认为|在我看来|个人觉得|建议大家|值得一提|如何看待|是否正确|"
    r"难道|尖子生|学习方法|技巧呢|"
    r"安装成功|error信息|参考:|配方|毫克以上|喝蔬菜|鸡汤、骨头汤|解决配方|"
    r"内容简介|本章介绍|读后感|心得体会"
)


def drop_reason(t: str) -> str | None:
    if HARD.search(t):
        return "hard"
    if POLI.search(t):
        return "poli"
    if NEWS.search(t):
        return "news"
    if BIO.search(t):
        return "bio"
    if len(WEAK.findall(t)) >= 2:
        return "weak2"
    return None


def diagnose():
    rows = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    stat = collections.Counter()
    dropped = collections.defaultdict(list)
    random.seed(5)
    for d in rows:
        r = drop_reason(d["text"])
        stat[d["source"] + ":" + (r or "KEEP")] += 1
        if r and len(dropped[r]) < 3 and 150 < len(d["text"]) < 700:
            dropped[r].append(d["text"][:170].replace("\n", " "))
    tot = len(rows)
    keep = sum(v for k, v in stat.items() if k.endswith(":KEEP"))
    print(f"诊断 {tot:,} 条，保留 {keep:,} ({keep/tot*100:.1f}%)，删 {tot-keep:,} ({(tot-keep)/tot*100:.1f}%)")
    for k, v in sorted(stat.items()):
        print(f"  {k}: {v:,} ({v/tot*100:.2f}%)")
    for r in ("hard", "poli", "news", "bio", "weak2"):
        print(f"\n=== 被删[{r}]样本 ===")
        for s in dropped[r]:
            print("  " + s)


def emit():
    out, stat, chars = [], collections.Counter(), 0
    for line in open(SRC, encoding="utf-8"):
        d = json.loads(line)
        src = d["source"]
        r = drop_reason(d["text"]) if src not in ("textbook", "classical") else None
        stat[src + ":" + (r or "KEEP")] += 1
        if r is None:
            out.append(d)
            chars += len(d["text"])
    random.seed(20261219)
    random.shuffle(out)
    with open(OUT, "w", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"产出 {len(out):,}条 / {chars/1e6:.1f}M字符 -> {OUT}")
    for k, v in sorted(stat.items()):
        print(f"  {k}: {v:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--emit", action="store_true")
    a = ap.parse_args()
    if a.diagnose:
        diagnose()
    if a.emit:
        emit()
