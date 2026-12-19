"""暴力清洗知识语料：白名单精选，宁可多砍，只留高密度真知识。
策略（打分排序已被证伪，改用 positive-only + 垃圾源硬排除）：
  - textbook / classical：本来就是精选源，全保留
  - fineweb：只留命中「高专有度学科实体词 >=2 次」或「定义句式」的，
    且命中任一垃圾源(政策/新闻/传记/法律条文/鸡汤/问答/百科编辑)即丢。
用法:
  python3 brute_clean.py --diagnose          # 抽样看保留率+样本
  python3 brute_clean.py --emit              # 产出 knowledge_hq.jsonl
"""
from __future__ import annotations
import argparse, json, os, random, re, collections

SRC = "/workspace/fusion1/data/clean_knowledge/knowledge_clean.jsonl"
OUT = "/workspace/fusion1/data/clean_knowledge/knowledge_hq.jsonl"

# ---- 硬噪声：命中即丢 ----
HARD = re.compile(
    r"编辑词条|获取\d+个金币|欢迎各位|本词条.{0,8}无参考资料|"
    r"来源[:：]|出处[:：]|相关阅读|责任编辑|审稿|免责声明|转载请注明|"
    r"扫码关注|点击上方|版权归.{0,10}所有|未经授权|"
    r"锟斤拷|\ufffd|ï¿½|Ã[\\u0080-\\u00ff]|"
    r"提问者|最佳答案|回答者|浏览\d+次|采纳回答"
)

# ---- 垃圾源：命中即丢（暴力排除非知识文本） ----
JUNK = re.compile(
    r"习近平|十九大|二十大|不忘初心|牢记使命|社会主义核心价值观|伟大复兴|中国梦|"
    r"贯彻落实|精神为指导|十三五|十四五|全会精神|供给侧|脱贫攻坚|全面建成|"
    r"记者.{0,6}(报道|获悉|采访)|据.{0,4}(报道|了解)|村民.{0,4}(回忆|说)|"
    r"居民.{0,4}(回忆|说)|近日|日前|现场.{0,4}(查看|走访)|"
    r"先生|出生于|曾任|毕业于|年谱|故居|逝世|生平|"
    r"第[一二三四五六七八九十百]+条|违反本法|处以|罚款|责令|"
    r"我们应该|让我们|感悟|心灵|感恩|正能量|格局|修行|"
    r"我认为|在我看来|个人觉得|建议大家|值得一提"
)

# ---- 高专有度学科实体词：命中才算真知识（通用词如"年/分为/世纪"一律不算） ----
K_CORE = re.compile(
    r"光合作用|呼吸作用|蒸腾作用|元素周期表|原子结构|分子式|化学式|"
    r"勾股定理|牛顿第|欧姆定律|阿基米德|质量守恒|万有引力|楞次定律|法拉第|"
    r"染色体|减数分裂|有丝分裂|蛋白质|氨基酸|酶|遗传物质|DNA|RNA|"
    r"生态系统|食物链|生物圈|板块构造|大气环流|水循环|公转|自转|"
    r"折射率|反射定律|凸透镜|凹透镜|电流|电压|电阻|电功率|磁场|电磁感应|"
    r"溶解度|氧化还原|酸碱中和|摩尔|化合价|离子键|共价键|"
    r"导数|积分|微分方程|矩阵|向量|概率分布|正态分布|函数|几何|"
    r"计算机|算法|数据结构|二进制|操作系统|编译|网络协议|"
    r"定义|概念|原理|定理|定律|公式|模型|理论"
)

# ---- 定义句式：概念性知识标志 ----
DEFINE = re.compile(
    r"是指一种|是指由|是指利用|定义为|称为一种|"
    r"是一种.{0,24}(现象|过程|方法|结构|物质|能力|关系|技术|制度|活动)|"
    r"是指.{0,30}(的)?(过程|现象|方法|能力|系统|机制)"
)


# ---- 软噪声：中性叙事/观点/教程操作步骤/偏方，对事实记忆无用 ----
SOFT = re.compile(
    r"尖子生|学习方法|技巧呢|如何看待|是否正确|难道|究竟|"
    r"本书|内容简介|本章介绍了|读者|学习者|安装成功|error信息|参考:|"
    r"配方|毫克以上|喝蔬菜|鸡汤、骨头汤|解决配方"
)


def is_good(t: str) -> tuple[bool, str]:
    if HARD.search(t):
        return False, "hard"
    if JUNK.search(t):
        return False, "junk"
    if SOFT.search(t):
        return False, "soft"
    kc = len(K_CORE.findall(t))
    df = len(DEFINE.findall(t))
    if kc >= 2 or df >= 1:
        return True, "core" if kc >= 2 else "define"
    return False, "not_knowledge"


def diagnose():
    rows = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows.append(d)
            if len(rows) >= 100000:
                break
    stat = collections.Counter()
    kept = []
    for d in rows:
        ok, why = is_good(d["text"])
        stat[d["source"] + ":" + ("KEEP" if ok else why)] += 1
        if ok and d["source"] == "fineweb":
            kept.append(d)
    print(f"诊断样本 {len(rows):,} 条")
    for k, v in sorted(stat.items()):
        print(f"  {k}: {v:,} ({v/len(rows)*100:.1f}%)")
    print(f"\n=== fineweb 保留样本(应全是高密度知识) ===")
    random.seed(5)
    for d in random.sample(kept, min(8, len(kept))):
        print(f"  {d['text'][:170].replace(chr(10),' ')}")
        print()


def emit():
    out, stat, chars = [], collections.Counter(), 0
    for line in open(SRC, encoding="utf-8"):
        d = json.loads(line)
        src = d["source"]
        if src in ("textbook", "classical"):
            ok, why = True, "always"
        else:
            ok, why = is_good(d["text"])
        stat[src + ":" + ("KEEP" if ok else why)] += 1
        if ok:
            out.append(d)
            chars += len(d["text"])
    random.seed(20261218)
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
