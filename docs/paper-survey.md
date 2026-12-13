# Fusion-1：小模型底座与全技术栈融合 — 论文调研与技术选型

> 调研日期：2026-12-10。目标：选一个「最新小模型」作为设计底座，把当前可落地的主流 AI 技术融进同一个模型与同一条流水线，并在 2 核 CPU / 3.8GB 内存的沙箱里产出**可复现、可度量**的成果。
>
> 说明：标注「2026 厂商资料」的条目来自模型卡/博客，未经同行评审；其余均为 arXiv 论文。所有 arXiv 编号均可在 arxiv.org/abs/<编号> 直接打开。

---

## 0. TL;DR

1. **底座选型**：以 **Qwen3-0.6B**（[2505.09388](https://arxiv.org/abs/2505.09388)）为第一设计参照，**SmolLM2-360M**（[2502.02737](https://arxiv.org/abs/2502.02737)）为超小规模模板，**Gemma 3-270M**（[2503.19786](https://arxiv.org/abs/2503.19786)）作为「极小底座」上限参照。2026 年的 Qwen3.5-0.8B 采用 Gated DeltaNet + 门控注意力混合架构，是很新的方向，但目前只有厂商资料，不作为可复现基线。
2. **不直接训练 0.6B 权重**：本机没有 GPU、内存 3.8GB，训练 0.6B 不现实。方案是**按 Qwen3/SmolLM2 的现代配方从零实现一个 2–3M 参数的 Fusion-1**，把技术逐项落地并做消融；真实 Qwen3-0.6B 只在条件允许时做推理侧对照。
3. **技术融合范围**：架构（RoPE/YaRN、GQA、MLA、QK-Norm、SwiGLU、RMSNorm、MoE、MTP、混合线性注意力）、预训练（Muon+AdamW、WSD、数据课程）、后训练（SFT、DPO、GRPO/RLVR、蒸馏）、推理（KV Cache、自推测解码、int8 量化、约束解码、自一致性）、系统（RAG、工具调用、智能体循环、记忆）、生成（掩码扩散精修头）、可解释（logit lens、注意力熵）。
4. **验收方式**：每一项都要有数字——验证集 PPL、算术准确率、RAG EM、投机解码接受率/加速比、量化后 PPL 退化、长上下文 PPL、逐层 logit lens 准确率。最终输出可交互 HTML 报告 + 完整代码 + 检查点。
5. **明确不做**：不假装在 CPU 上训练多模态/FP8/百亿 MoE；这些只在架构与报告中给出接口和论文依据，并标注未训练。

---

## 1. 底座：最新小模型盘点

| 模型 | 规模 | 关键设计 | 训练/数据 | 论文 |
|---|---|---|---|---|
| Qwen3-0.6B / 1.7B | 0.6B / 1.7B dense | 28 层、hidden 1024、16/8 头 GQA、QK-Norm、SwiGLU、RMSNorm、RoPE、权重绑定、词表 151,936；原生 32K，YaRN 到 128K | 36T tokens；强到弱蒸馏；thinking / non-thinking 双模式 | [2505.09388](https://arxiv.org/abs/2505.09388) |
| SmolLM2-135M/360M/1.7B | 135M–1.7B | GQA、权重绑定、8K 上下文；面向端侧 | 11T tokens，重数据清洗与课程 | [2502.02737](https://arxiv.org/abs/2502.02737) |
| Gemma 3-270M | 270M（170M 嵌入 + 100M 主干） | 256K 词表、局部/全局注意力交替、QK-Norm、128K 上下文；大模型原生多模态 | 蒸馏 + 多语言 | [2503.19786](https://arxiv.org/abs/2503.19786) |
| Llama 3.2-1B | 1B | GQA、128K、从 8B 剪枝+蒸馏 | 蒸馏为主 | [2407.21783](https://arxiv.org/abs/2407.21783) |
| LFM2 | 350M–8.3B | 深度卷积 + 门控线性注意力混合，端侧优先 | 混合架构从零训练 | [2511.23404](https://arxiv.org/abs/2511.23404) |
| Pleias-RAG-350M | 350M | 面向 RAG/搜索/引用的推理小模型 | 大规模合成检索数据 | [2504.18225](https://arxiv.org/abs/2504.18225) |
| M1 | ~1.4B | Mamba 推理模型，测试时计算友好 | 蒸馏 + 微调 | [2504.10449](https://arxiv.org/abs/2504.10449) |
| Qwen3.5-0.8B/2B/4B/9B | 0.8B–9B | Gated DeltaNet + 门控注意力混合、262K→1M、原生多模态、MTP 头 | 厂商未公开细节 | 2026 厂商资料（无 arXiv） |

**选型结论**

- **设计参照 = Qwen3-0.6B**：它是目前公开技术报告里最完整、最「现代」的亚 1B 模型，几乎覆盖了我们想融合的全部结构件（GQA、QK-Norm、RoPE、SwiGLU、RMSNorm、权重绑定、蒸馏、双模式推理）。
- **规模模板 = SmolLM2-360M**：证明了 360M 级别用 11T token 仍能打，说明「小模型 + 好数据 + 长训练」路线成立。
- **极小参照 = Gemma 3-270M**：给出「嵌入占大头、主干只有 100M」的极端参数分配案例，提醒我们词表大小对小模型参数量占比的影响。
- **前瞻 = Qwen3.5 的混合线性注意力**：Gated DeltaNet（[2412.06464](https://arxiv.org/abs/2412.06464)）+ 少量全注意力，是 2026 年小模型最值得跟进的架构方向，本项目以「简化版门控线性注意力层 + 消融」的方式纳入。

---

## 2. 架构层论文

### 2.1 注意力与位置编码

| 技术 | 作用 | 论文 |
|---|---|---|
| Transformer | 底座 | [1706.03762](https://arxiv.org/abs/1706.03762) |
| RoPE | 旋转位置编码，外推友好 | [2104.09864](https://arxiv.org/abs/2104.09864) |
| Position Interpolation | 线性插值扩展上下文 | [2306.15595](https://arxiv.org/abs/2306.15595) |
| YaRN | 分频插值 + 温度缩放，10× 更省 token 扩展上下文 | [2309.00071](https://arxiv.org/abs/2309.00071) |
| GQA | KV 头分组共享，降 KV Cache | [2305.13245](https://arxiv.org/abs/2305.13245) |
| MLA | 低秩压缩 KV + 解耦 RoPE，DeepSeek-V2 核心 | [2405.04434](https://arxiv.org/abs/2405.04434) |
| QK-Norm | 对 q/k 做归一化，稳定大模型/混合模态训练 | [2405.09818](https://arxiv.org/abs/2405.09818)、[2302.05442](https://arxiv.org/abs/2302.05442) |
| FlashAttention | IO 感知的精确注意力，省显存/提速 | [2205.14135](https://arxiv.org/abs/2205.14135) |
| 稀疏注意力 DSA | 按 token 重要性动态分配注意力（DeepSeek-V3.2） | [2512.02556](https://arxiv.org/abs/2512.02556)（2026 检索） |
| 门控线性注意力 / Gated DeltaNet | 线性时间序列建模，替代部分全注意力 | [2412.06464](https://arxiv.org/abs/2412.06464) |
| Mamba-2 / SSD | 状态空间对偶，GPU 友好 | [2405.21060](https://arxiv.org/abs/2405.21060) |
| 混合 Mamba-Transformer | 1/4 注意力层 + 3/4 Mamba，蒸馏可得 | [2408.15237](https://arxiv.org/abs/2408.15237) |

### 2.2 FFN 与归一化

| 技术 | 作用 | 论文 |
|---|---|---|
| SwiGLU | 门控 FFN，同算力更强 | [2002.05202](https://arxiv.org/abs/2002.05202) |
| RMSNorm | 去掉均值中心化的 LayerNorm，更快更稳 | [1910.07467](https://arxiv.org/abs/1910.07467) |
| Pre-LN + 权重绑定 | 深堆叠稳定、省参数 | 见 Qwen3/Llama 技术报告 |

### 2.3 MoE 与多 token 预测

| 技术 | 作用 | 论文 |
|---|---|---|
| DeepSeekMoE | 细粒度专家 + 共享专家，提高专家特化 | [2401.06066](https://arxiv.org/abs/2401.06066) |
| 无辅助损失负载均衡 | 用可学习 bias 调路由，避免 aux loss 伤性能 | [2408.15664](https://arxiv.org/abs/2408.15664)、[2412.19437](https://arxiv.org/abs/2412.19437) |
| MTP 多 token 预测 | 加密训练信号、可做投机解码草稿 | [2404.19737](https://arxiv.org/abs/2404.19737)、[2412.19437](https://arxiv.org/abs/2412.19437) |

### 2.4 递归 / 潜空间推理（前沿，作为报告章节）

| 技术 | 作用 | 论文 |
|---|---|---|
| Titans | 测试时记忆模块 | [2501.00663](https://arxiv.org/abs/2501.00663) |
| TTT | 把「学习」放进推理过程 | [2407.04620](https://arxiv.org/abs/2407.04620) |
| HRM | 分层递归推理，小模型解难题 | [2506.21734](https://arxiv.org/abs/2506.21734) |

---

## 3. 预训练层论文

| 技术 | 作用 | 论文 |
|---|---|---|
| Chinchilla scaling law | 参数/数据配比 | [2203.15556](https://arxiv.org/abs/2203.15556) |
| Muon | 对 2D 参数做 Newton–Schulz 正交化更新，约省 52% 训练算力 | [2502.16982](https://arxiv.org/abs/2502.16982) |
| WSD 学习率 | Warmup–Stable–Decay，便于中途分支/继续训练 | [2404.06395](https://arxiv.org/abs/2404.06395) |
| 合成教科书数据 | 小模型靠高质量合成数据逆袭 | [2306.11644](https://arxiv.org/abs/2306.11644) |
| FP8 混合精度 | 大模型训练吞吐/显存优化 | [2412.19437](https://arxiv.org/abs/2412.19437) |
| 小模型综述 | 数据、蒸馏、压缩的系统梳理 | [2501.05465](https://arxiv.org/abs/2501.05465)、[2505.19529](https://arxiv.org/abs/2505.19529) |

---

## 4. 后训练 / 对齐 / 推理强化

| 技术 | 作用 | 论文 |
|---|---|---|
| SFT | 指令跟随基础 | 见各技术报告 |
| DPO | 无需奖励模型的偏好对齐 | [2305.18290](https://arxiv.org/abs/2305.18290) |
| GRPO | 组内相对优势，免 critic 的 RL | [2402.03300](https://arxiv.org/abs/2402.03300) |
| RLVR | 用可验证奖励（答案对错）做 RL | [2501.12948](https://arxiv.org/abs/2501.12948) |
| STaR / 拒绝采样 | 自举正确推理轨迹 | [2203.14465](https://arxiv.org/abs/2203.14465) |
| 自一致性 | 多次采样投票，测试时提分 | [2203.11171](https://arxiv.org/abs/2203.11171) |
| 测试时计算扩展 | 采样/验证/修订的算力最优分配 | [2408.03314](https://arxiv.org/abs/2408.03314) |
| DAPO | GRPO 的工程化改进（解耦裁剪等） | [2503.14476](https://arxiv.org/abs/2503.14476) |
| 蒸馏 | 强到弱、多教师、序列级蒸馏 | [2501.05465](https://arxiv.org/abs/2501.05465) |

---

## 5. 推理加速与压缩

| 技术 | 作用 | 论文 |
|---|---|---|
| KV Cache / PagedAttention | 增量解码与显存分页管理 | [2309.06180](https://arxiv.org/abs/2309.06180) |
| 投机解码（草稿-验证） | 小模型起草、大模型并行验证 | [2211.17192](https://arxiv.org/abs/2211.17192)、[2302.01318](https://arxiv.org/abs/2302.01318) |
| Medusa | 多头并行草稿 | [2401.10774](https://arxiv.org/abs/2401.10774) |
| EAGLE / EAGLE-2 / EAGLE-3 | 特征级草稿 + 动态树 + 训练时测试 | [2401.15077](https://arxiv.org/abs/2401.15077)、[2406.16858](https://arxiv.org/abs/2406.16858)、[2503.01840](https://arxiv.org/abs/2503.01840) |
| 投机解码综述 | 方法分类与评测 | [2502.19732](https://arxiv.org/abs/2502.19732) |
| GPTQ | 逐层二阶量化 | [2210.17323](https://arxiv.org/abs/2210.17323) |
| AWQ | 激活感知的权重量化 | [2306.00978](https://arxiv.org/abs/2306.00978) |
| SmoothQuant | 激活/权重难度迁移的 W8A8 | [2211.10438](https://arxiv.org/abs/2211.10438) |
| 量化综述 | 小模型低比特退化更严重 | [2505.08620](https://arxiv.org/abs/2505.08620)、[2409.11055](https://arxiv.org/abs/2409.11055) |
| LoRA | 低秩适配，参数高效微调 | [2106.09685](https://arxiv.org/abs/2106.09685) |

---

## 6. 检索 / 工具 / 智能体 / 记忆

| 技术 | 作用 | 论文 |
|---|---|---|
| RAG | 检索增强生成 | [2005.11401](https://arxiv.org/abs/2005.11401) |
| ReAct | 推理-行动循环，工具调用范式 | [2210.03629](https://arxiv.org/abs/2210.03629) |
| MemGPT | 分层记忆管理 | [2310.08560](https://arxiv.org/abs/2310.08560) |
| Agentic RAG（DGPO） | 小模型也能学会搜索协调 | [2508.20324](https://arxiv.org/abs/2508.20324) |
| Pleias-RAG | 小模型 RAG + 引用 | [2504.18225](https://arxiv.org/abs/2504.18225) |

---

## 7. 多模态与扩散生成

| 技术 | 作用 | 论文 |
|---|---|---|
| Chameleon | 离散 token 早期融合，图文同序列 | [2405.09818](https://arxiv.org/abs/2405.09818) |
| Transfusion | 同一 Transformer 里 AR 文本 + 扩散图像 | [2408.11039](https://arxiv.org/abs/2408.11039) |
| DDPM | 扩散生成基础 | [2006.11239](https://arxiv.org/abs/2006.11239) |
| Latent Diffusion | 潜空间扩散 | [2112.10752](https://arxiv.org/abs/2112.10752) |
| MDLM | 掩码扩散语言模型，简洁高效 | [2406.07524](https://arxiv.org/abs/2406.07524) |
| LLaDA | 从零训练的掩码扩散 LLM，8B | [2502.09992](https://arxiv.org/abs/2502.09992) |
| LLaDA 2.0 | 扩散 LLM 扩到 100B，代码/数学/工具调用有优势 | [2512.15745](https://arxiv.org/abs/2512.15745)（2026 检索） |
| 自反思重掩码 | 扩散 LM 的迭代精修 | [2509.23653](https://arxiv.org/abs/2509.23653) |
| DreamerV3 | 世界模型 + 想象训练 | [2301.04104](https://arxiv.org/abs/2301.04104) |

---

## 8. 可解释与评测

| 技术 | 作用 | 论文 |
|---|---|---|
| Logit Lens / Tuned Lens | 逐层解码中间表示 | [2303.08112](https://arxiv.org/abs/2303.08112) |
| 注意力可视化/熵 | 观察注意力集中度与头行为 | [1706.03762](https://arxiv.org/abs/1706.03762) |
| 小模型评测综述 | 任务、鲁棒性、效率的统一视角 | [2501.05465](https://arxiv.org/abs/2501.05465) |

---

## 9. 全技术融合可行性矩阵（2 核 CPU / 3.8GB）

| 技术 | 论文 | 本项目落地方式 | 可测结果 |
|---|---|---|---|
| BPE 分词 | — | `tokenizers` 训练 1K 词表 | 压缩率、OOV |
| RoPE + YaRN | 2104.09864 / 2309.00071 | 标准 RoPE + 可选 YaRN 缩放 | 1×/2× 长度 PPL |
| MHA / GQA / MLA | 1706.03762 / 2305.13245 / 2405.04434 | 三种注意力可切换，做消融 | PPL、KV Cache 字节数 |
| QK-Norm | 2405.09818 | q/k 每头 RMSNorm | 训练稳定性（loss 尖峰次数） |
| SwiGLU + RMSNorm + Pre-LN + 权重绑定 | 2002.05202 / 1910.07467 | 默认结构 | 参数量、PPL |
| MoE（共享+细粒度+无 aux loss） | 2401.06066 / 2408.15664 | 6 专家 top-2 + 1 共享，bias 调平衡 | 专家负载熵、PPL |
| MTP | 2404.19737 / 2412.19437 | 额外 1 个未来 token 头 | 主任务 PPL、草稿接受率 |
| 混合线性注意力（简化 GLA） | 2412.06464 | 可选的 1:3 混合层消融 | PPL / 吞吐 |
| Muon + AdamW | 2502.16982 | 2D 矩阵用 Muon，其余 AdamW | 同 step 的 loss 对比 |
| WSD 调度 | 2404.06395 | warmup-stable-decay | loss 曲线 |
| SFT | — | 指令数据微调 | 指令 EM |
| DPO | 2305.18290 | 偏好对（正确 vs 错误答案） | 偏好胜率 |
| GRPO / RLVR | 2402.03300 / 2501.12948 | 算术可验证奖励 | 算术准确率 |
| 蒸馏 | 2501.05465 | 6 层教师 → 2 层学生 | 学生 PPL / 速度 |
| KV Cache | 2309.06180 | 增量解码 | 首 token 延迟、吞吐 |
| 投机解码 | 2211.17192 / 2503.01840 | 2 层蒸馏草稿模型 + 并行验证 | 接受率、实测加速比 |
| int8 量化 | 2210.17323 / 2306.00978 | 逐通道对称 int8 权重 | 模型体积、PPL 退化 |
| 自一致性 / best-of-n | 2203.11171 / 2408.03314 | 多次采样投票 | 准确率-采样数曲线 |
| RAG | 2005.11401 | TF-IDF 检索 + 上下文注入 | 有/无 RAG 的 EM |
| 工具调用 | 2210.03629 | 算术工具 + logits 约束解码 | 工具调用成功率 |
| 智能体循环 | 2210.03629 / 2310.08560 | ReAct 式「想-算-答」+ 记忆缓冲 | 多步任务成功率 |
| 掩码扩散精修 | 2406.07524 / 2502.09992 | 2 层双向扩散头，精修生成文本 | 掩码恢复 PPL、精修前后 PPL |
| Logit Lens | 2303.08112 | 逐层投影到词表 | 逐层 top-1 准确率 |
| 多模态早期融合 | 2405.09818 | 仅留接口与论文分析（CPU 不训练） | 不适用（明确标注） |
| FP8 / PagedAttention | 2412.19437 / 2309.06180 | 仅报告分析 | 不适用（无 GPU） |

---

## 10. Fusion-1 目标规格

**定位**：一个「麻雀虽小、五脏俱全」的现代 LLM，结构对标 Qwen3-0.6B，规模压到 CPU 可训练。

| 项 | 取值 |
|---|---|
| 参数量 | 总 ~2.5M（MoE），激活 ~1.1M/token |
| 层数 | 6 |
| d_model | 128 |
| 注意力 | 4 头 / 2 KV 头（GQA），head_dim 32，QK-Norm |
| FFN | SwiGLU；MoE：6 个细粒度专家（每专家 96）+ 1 个共享专家（192），top-2 |
| 位置编码 | RoPE θ=10000，支持 YaRN 缩放 |
| 归一化 | RMSNorm + Pre-LN |
| 词表 | 1024（BPE），权重绑定 |
| 上下文 | 训练 192，评测外推 384 |
| 额外头 | MTP-1（预测 t+2）+ 2 层双向掩码扩散精修头 |
| 优化器 | Muon（2D）+ AdamW（其余），WSD，grad clip 1.0 |
| 精度 | fp32（CPU；bf16 视算子支持） |

**数据**：TinyShakespeare（自然文本）+ 合成算术/指令/RAG 语料（模板+知识库），约 5–10MB 文本。

---

## 11. 实验与验收指标

1. **预训练**：验证集 PPL；dense vs MoE vs MLA vs MTP 消融表；Muon vs AdamW 同 step loss。
2. **后训练**：算术 EM：Base → SFT → DPO → GRPO；RAG EM：无检索 vs 有检索。
3. **推理**：KV Cache 吞吐；投机解码接受率与 wall-clock 加速比；int8 体积与 PPL 退化；自一致性准确率随采样数变化。
4. **长上下文**：192 训练长度下，YaRN 开启/关闭在 384 长度上的 PPL。
5. **可解释**：logit lens 逐层 top-1；注意力熵分布。
6. **扩散精修**：15% 掩码恢复准确率；对生成文本精修前后的 PPL。
7. **交付物**：`report.html`（含曲线、表格、论文引用）、`README.md`、全部源码、checkpoint、结果 JSON。

---

## 12. 风险与边界

- **绝对能力有限**：2–3M 参数 + CPU + 几 MB 数据，不可能达到可用聊天模型水平；成果的价值在**技术闭环与可度量增益**，不在 benchmark SOTA。
- **MoE 在极小规模可能不划算**：路由坍塌、负载不均的风险高，需用 bias 调平衡并如实报告。
- **MLA 在 d=128 下压缩收益有限**：KV Cache 省不了多少，主要作为「实现正确性 + 消融」展示。
- **CPU 上投机解码可能不加速**：验证是 batch 前向，收益取决于算子效率；如实报告接受率与实测比值。
- **多模态/FP8/分布式**：不训练，只做接口与论文分析，报告中明确标注「未验证」。
- **不伪造结果**：所有数字来自本仓库脚本实际运行，结果 JSON 与日志一并保留。

---

## 13. 参考文献（按首次出现顺序）

1. Vaswani et al. *Attention Is All You Need.* arXiv:1706.03762
2. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864
3. Chen et al. *Extending Context Window via Positional Interpolation.* arXiv:2306.15595
4. Peng et al. *YaRN: Efficient Context Window Extension of LLMs.* arXiv:2309.00071
5. Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models.* arXiv:2305.13245
6. DeepSeek-AI. *DeepSeek-V2.* arXiv:2405.04434
7. Chameleon Team. *Chameleon: Mixed-Modal Early-Fusion Foundation Models.* arXiv:2405.09818
8. Dehghani et al. *Scaling Vision Transformers to 22B Parameters.* arXiv:2302.05442
9. Dao et al. *FlashAttention.* arXiv:2205.14135
10. DeepSeek-AI. *DeepSeek-V3.2.* arXiv:2512.02556（2026 检索）
11. Yang et al. *Gated Delta Networks.* arXiv:2412.06464
12. Dao & Gu. *Transformers are SSMs (Mamba-2).* arXiv:2405.21060
13. Wang et al. *The Mamba in the Llama.* arXiv:2408.15237
14. Shazeer. *GLU Variants Improve Transformer.* arXiv:2002.05202
15. Zhang & Sennrich. *Root Mean Square Layer Normalization.* arXiv:1910.07467
16. Dai et al. *DeepSeekMoE.* arXiv:2401.06066
17. Wang et al. *Auxiliary-Loss-Free Load Balancing Strategy for MoE.* arXiv:2408.15664
18. Gloeckle et al. *Better & Faster LLMs via Multi-token Prediction.* arXiv:2404.19737
19. DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437
20. Hoffmann et al. *Training Compute-Optimal LLMs (Chinchilla).* arXiv:2203.15556
21. Liu et al. *Muon: An Optimizer for Hidden Layers in Neural Networks.* arXiv:2502.16982
22. Hu et al. *MiniCPM: Unveiling the Potential of Small Language Models.* arXiv:2404.06395
23. Gunasekar et al. *Textbooks Are All You Need.* arXiv:2306.11644
24. Rafailov et al. *Direct Preference Optimization.* arXiv:2305.18290
25. Shao et al. *DeepSeekMath (GRPO).* arXiv:2402.03300
26. DeepSeek-AI. *DeepSeek-R1.* arXiv:2501.12948
27. Zelikman et al. *STaR: Bootstrapping Reasoning with Reasoning.* arXiv:2203.14465
28. Wang et al. *Self-Consistency Improves Chain of Thought Reasoning.* arXiv:2203.11171
29. Snell et al. *Scaling LLM Test-Time Compute Optimally.* arXiv:2408.03314
30. Yu et al. *DAPO.* arXiv:2503.14476
31. Kwon et al. *PagedAttention / vLLM.* arXiv:2309.06180
32. Leviathan et al. *Fast Inference via Speculative Decoding.* arXiv:2211.17192
33. Chen et al. *Accelerating LLM Decoding with Speculative Sampling.* arXiv:2302.01318
34. Cai et al. *Medusa.* arXiv:2401.10774
35. Li et al. *EAGLE.* arXiv:2401.15077
36. Li et al. *EAGLE-2.* arXiv:2406.16858
37. Li et al. *EAGLE-3.* arXiv:2503.01840
38. Xia et al. *Speculative Decoding and Beyond: A Survey.* arXiv:2502.19732
39. Frantar et al. *GPTQ.* arXiv:2210.17323
40. Lin et al. *AWQ.* arXiv:2306.00978
41. Xiao et al. *SmoothQuant.* arXiv:2211.10438
42. *Resource-Efficient Language Models: Quantization for Fast and Accessible Inference.* arXiv:2505.08620
43. *Exploring the Trade-Offs: Quantization Methods, Task Difficulty, and Model Size.* arXiv:2409.11055
44. Hu et al. *LoRA.* arXiv:2106.09685
45. Lewis et al. *Retrieval-Augmented Generation.* arXiv:2005.11401
46. Yao et al. *ReAct.* arXiv:2210.03629
47. Packer et al. *MemGPT.* arXiv:2310.08560
48. *Can Compact Language Models Search Like Agents? (DGPO).* arXiv:2508.20324
49. *Pleias-RAG.* arXiv:2504.18225
50. *M1: Towards Scalable Test-Time Compute with Mamba Reasoning Models.* arXiv:2504.10449
51. *Small Language Models (SLMs) Can Still Pack a Punch: A Survey.* arXiv:2501.05465
52. *Small Language Models: Architectures, Techniques, Evaluation...* arXiv:2505.19529
53. Allal et al. *SmolLM2.* arXiv:2502.02737
54. Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388
55. Gemma Team. *Gemma 3 Technical Report.* arXiv:2503.19786
56. Grattafiori et al. *The Llama 3 Herd of Models.* arXiv:2407.21783
57. Nie et al. *LLaDA: Large Language Diffusion Models.* arXiv:2502.09992
58. Sahoo et al. *Simple and Effective Masked Diffusion Language Models.* arXiv:2406.07524
59. Ho et al. *Denoising Diffusion Probabilistic Models.* arXiv:2006.11239
60. Rombach et al. *Latent Diffusion Models.* arXiv:2112.10752
61. Zhou et al. *Transfusion.* arXiv:2408.11039
62. Hafner et al. *DreamerV3.* arXiv:2301.04104
63. Behrouz et al. *Titans: Learning to Memorize at Test Time.* arXiv:2501.00663
64. Sun et al. *Learning to (Learn at Test Time).* arXiv:2407.04620
65. Wang et al. *Hierarchical Reasoning Model.* arXiv:2506.21734
66. Belrose et al. *Eliciting Latent Predictions with the Tuned Lens.* arXiv:2303.08112
67. *LFM2 Technical Report.* arXiv:2511.23404
68. *LLaDA2.0: Scaling Diffusion Language Models to 100B.* arXiv:2512.15745（2026 检索）
69. *Don't Settle Too Early: Self-Reflective Remasking for DLMs.* arXiv:2509.23653

---

# 附录 A：冷门 / 小众技术批次（2025–2026）

> 这一批刻意避开「GQA、DPO、LoRA」这类教科书条目，只收**讨论度低但机制有意思、且部分能在 CPU 上验证**的工作。标注「2026」的是检索到的最新预印本/厂商资料，成熟度低于前文主线。

## A.1 批次一：极小递归与「深度即算力」

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| Tiny Recursive Model (TRM) | 单个 2 层网络递归精修 latent，7M 参数在 ARC-AGI-1 拿 45%，超过多数大 LLM | [2510.04871](https://arxiv.org/abs/2510.04871) |
| HRM | 高低两层递归 + 深度监督，小网络解难题 | [2506.21734](https://arxiv.org/abs/2506.21734) |
| Mixture-of-Recursions (MoR) | 共享层栈，按 token 路由递归深度，只缓存活跃 token 的 KV | [2507.10524](https://arxiv.org/abs/2507.10524) |
| Mixture-of-Depths (MoD) | 每 token 动态决定是否经过一个 block，算力按需分配 | [2404.02258](https://arxiv.org/abs/2404.02258) |
| Hyper-Connections | 把残差扩成 N 条流，学习层间连接强度并可动态重排层 | [2409.19606](https://arxiv.org/abs/2409.19606) |
| Depth Memory（2026） | 在深度方向加可读写记忆，而非只加宽/加深 | [2610.18809](https://arxiv.org/html/2610.18809v1) |
| Elastic Latent Recurrence（2026） | 混合深度训练，一个模型可在多个 loop 数下使用 | [2610.12582](https://arxiv.org/html/2610.12582) |
| AdaPonderLM（2026） | token 级自适应「思考深度」，预训练时自学早退 | [2603.01914](https://arxiv.org/pdf/2603.01914) |

**可借鉴点**：TRM 证明「2 层 + 递归 + 深监督」在极小参数下有惊人泛化；MoR 证明递归深度可以路由。Fusion-1 用**权重共享的 2 层递归块**做 Tier-2 消融，用 **Hyper-Connections（2 流）** 替代普通残差（Tier-1，成本极低）。

## A.2 批次二：字节级 / 免分词 / 无矩阵乘 / 极端低比特

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| Byte Latent Transformer (BLT) | 用熵动态把字节切成 patch，免 tokenizer，规模上追平 BPE | [2412.09871](https://arxiv.org/abs/2412.09871) |
| Fast BLT / BLT-D（2026） | 块级扩散目标，一次并行生成多个字节 | [2605.08044](https://arxiv.org/abs/2605.08044) |
| BitNet b1.58 | 权重限制为 {-1,0,1}，训练时量化，乘加变加减 | [2402.17764](https://arxiv.org/abs/2402.17764) |
| BitNet b1.58 2B4T | 首个开源原生 1-bit 2B 模型，4T token | [2504.12285](https://arxiv.org/abs/2504.12285) |
| MatMul-free LM | 三值权重 + 无乘加算子，面向硬件协同设计 | [2406.02528](https://arxiv.org/abs/2406.02528) |
| Litespark CPU（2026） | 纯 CPU SIMD 跑三值模型，直接对标本项目的部署环境 | [2605.06485](https://arxiv.org/html/2605.06485v2) |
| SEDD | 用 score entropy 做离散扩散，PPL 优于同期扩散 LM | [2310.16834](https://arxiv.org/abs/2310.16834) |
| Bayesian Flow Networks | 连续参数化离散分布，生成/似然统一 | [2308.07037](https://arxiv.org/abs/2308.07037) |

**可借鉴点**：BitNet 的三值 QAT 在 2–3M 参数上可以真跑，是「极端压缩」最有说服力的 demo；Litespark 说明 CPU 上三值推理不是纸上谈兵。BLT 只做架构分析，不实现（字节级 patch + 交叉注意力超出 CPU 预算）。

## A.3 批次三：替代序列架构与训练后 NAS

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| xLSTM | sLSTM + mLSTM 指数门控，线性时间 | [2405.04517](https://arxiv.org/abs/2405.04517) |
| xLSTM 7B | 7B 递归 LLM，推理吞吐显著优于同规模 Transformer | [2503.13427](https://arxiv.org/abs/2503.13427) |
| RWKV-7 | 动态状态演化，表达力更强的线性 RNN | [2503.14456](https://arxiv.org/abs/2503.14456) |
| Hymba | 同一层里并行「注意力头 + SSM 头」，小模型专用 | [2411.13676](https://arxiv.org/abs/2411.13676) |
| Zamba | Mamba 主干 + 少量共享注意力层 | [2405.16712](https://arxiv.org/abs/2405.16712) |
| Gated DeltaNet | 用 delta 规则改进门控线性注意力 | [2412.06464](https://arxiv.org/abs/2412.06464) |
| Jet-Nemotron | 训练后 NAS 把已有模型改成高效混合架构 | [2508.15884](https://arxiv.org/abs/2508.15884) |
| BLaLM (BabyLM 2025) | 线性注意力 + 滑窗 + Muon，小数据下的配方 | [2511.05560](https://arxiv.org/abs/2511.05560) |
| 替代架构综述 | 系统梳理二次注意力的替代路线 | [2510.05364](https://arxiv.org/abs/2510.05364) |

**可借鉴点**：Qwen3.5 的 Gated DeltaNet + 门控注意力正是这条线的产业落地。Fusion-1 用**一个简化 GLA 层替换 1/4 注意力层**做消融，验证「混合」是否在小规模掉点。

## A.4 批次四：优化器与训练动力学冷门

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| SOAP | 在 Shampoo 的特征基里跑 Adam，稳定性更好 | [2409.11321](https://arxiv.org/abs/2409.11321) |
| Schedule-Free AdamW | 用迭代平均替代学习率 schedule | [2405.15682](https://arxiv.org/abs/2405.15682) |
| Lion | 只保留动量符号，省优化器状态 | [2302.06675](https://arxiv.org/abs/2302.06675) |
| Sophia | 用二阶信息做裁剪，声称 2× 提速 | [2305.14342](https://arxiv.org/abs/2305.14342) |
| Fantastic Pretraining Optimizers | 公平调参后发现多数「2× 加速」被高估 | [2509.02046](https://arxiv.org/pdf/2509.02046v1) |
| μP / μTransfer | 小模型调好的超参零样本迁移到大模型 | [2203.03466](https://arxiv.org/abs/2203.03466) |
| Grokking | 严重过拟合很久后验证集突然泛化 | [2201.02177](https://arxiv.org/abs/2201.02177) |
| Scale Weight Decay（2026） | 权重衰减随 lr 比例缩放，保持渐近无偏 | [2607.23777](https://arxiv.org/pdf/2607.23777v1) |

**可借鉴点**：Muon vs AdamW 做同 step 对比；用 μP 把 2 层调好的 lr 迁到 6 层；用 mod-97 加法做 grokking 探针（几百 step 就能看到曲线拐点），这是极便宜的「训练动力学」证据。

## A.5 批次五：潜在推理与「少写多想」

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| Coconut | 最后隐状态直接当下一 token 输入，连续空间推理 | [2412.06769](https://arxiv.org/abs/2412.06769) |
| Quiet-STaR | 在token间插入内部 rationale，用未来 token 监督 | [2403.09629](https://arxiv.org/abs/2403.09629) |
| Soft Thinking | 用概念 token 的完整分布代替 one-hot | [2505.15778](https://arxiv.org/abs/2505.15778) |
| Chain of Draft | 极简草稿式推理，7.6% token 达到 CoT 效果 | [2502.18600](https://arxiv.org/abs/2502.18600) |
| Pause Tokens | 插入无意义暂停 token，给模型额外算力 | [2310.02226](https://arxiv.org/abs/2310.02226) |
| 潜在 CoT 综述 | 离散/连续/隐式三类潜空间推理 | [2505.16782](https://arxiv.org/abs/2505.16782) |
| Draft-Thinking（2026） | 先学草稿结构，再课程式扩展到长 CoT | [2603.00578](https://arxiv.org/pdf/2603.00578v1) |

**可借鉴点**：Coconut 的「隐状态回灌」在 2–3M 模型上可实现：定义 `<|latent|>` 占位符，训练时把对应位置的 hidden 直接作为下一步输入。Chain of Draft 直接改 SFT 数据格式，成本几乎为零。

## A.6 批次六：RL / 后训练冷门变体

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| rStar-Math | MCTS 自生成可验证轨迹 + 过程奖励 + 四轮自进化 | [2501.04519](https://arxiv.org/abs/2501.04519) |
| Absolute Zero | 模型自己出题、自己用代码验证，零外部数据 | [2505.03335](https://arxiv.org/abs/2505.03335) |
| TTRL | 在测试时用多数投票当奖励做 RL | [2504.16084](https://arxiv.org/abs/2504.16084) |
| Dr. GRPO | 去掉 GRPO 的长度/难度偏置，防止「越长越好」 | [2503.20783](https://arxiv.org/abs/2503.20783) |
| GSPO | 重要性比从 token 级改成序列级，长 CoT 更稳 | [2507.18071](https://arxiv.org/abs/2507.18071) |
| SimPO | 长度归一化 + 无参考模型，简化 DPO | [2405.14734](https://arxiv.org/abs/2405.14734) |
| KTO | 只需点赞/点踩，不需要成对偏好 | [2402.01306](https://arxiv.org/abs/2402.01306) |
| ORPO | 把偏好项并进 SFT，一步完成 | [2403.07691](https://arxiv.org/abs/2403.07691) |
| DAPO | 解耦裁剪 + 动态采样，GRPO 工程化 | [2503.14476](https://arxiv.org/abs/2503.14476) |
| Reward-aware PO | 统一 DPO/IPO/SimPO/RLOO 的目标框架 | [2502.00203](https://arxiv.org/abs/2502.00203) |

**可借鉴点**：主实验用 GRPO + 可验证奖励；再加一个 **Absolute Zero 式自出题**小实验（模型生成 a+b，代码验证），以及 **rStar 式拒绝采样**（采样 N 条，只留答案正确的做 SFT）。这三个能清晰展示「数据从哪来」的三种范式。

## A.7 批次七：推理系统冷门技巧

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| LayerSkip | 训练时层 dropout，推理时前几层起草、后几层验证，无需额外草稿模型 | [2404.16710](https://arxiv.org/abs/2404.16710) |
| Swift | 训练无关，动态跳中间层做自推测 | [2410.06916](https://arxiv.org/abs/2410.06916) |
| REST | 用检索到的文本片段当草稿，训练无关 | [2311.08252](https://arxiv.org/abs/2311.08252) |
| CALM | 按置信度逐 token 早退，最多 3× 加速 | [2207.07061](https://arxiv.org/abs/2207.07061) |
| Sleep-time Compute | 把部分推理放到离线「睡眠」时间预计算 | [2504.13171](https://arxiv.org/abs/2504.13171) |
| KnapSpec（2026） | 用背包问题选层，最大化自推测收益 | [2602.20217](https://arxiv.org/html/2602.20217) |
| SparseSpec（2026） | 训练无关稀疏自推测；LayerSkip 在该文里只有 0.8× | [2607.27735](https://arxiv.org/pdf/2607.27735) |

**可借鉴点**：这解决了原方案「还得单独训草稿模型」的痛点。Fusion-1 改成 **LayerSkip 早退自推测**（前 3 层起草）+ **n-gram/REST 草稿** 兜底，零额外参数。注意 SparseSpec 的警告：自推测在普通长度输入上可能 <1×，必须实测，不能假设加速。

## A.8 批次八：数据与极小模型工程

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| TinyStories | 合成儿童故事，2–3M 模型就能生成连贯文本 | [2305.07759](https://arxiv.org/abs/2305.07759) |
| BabyLM 2025 | 100M/10M 词两条赛道，专测小数据语言习得 | [2502.10645](https://arxiv.org/abs/2502.10645) |
| BERTtime Stories | 系统研究合成故事数据对预训练的作用 | [2410.15365](https://arxiv.org/abs/2410.15365) |
| Readability ≠ Learnability | 把故事词汇换成 GRE 级，反而更好学 | [2510.13915](https://arxiv.org/abs/2510.13915) |
| OpenELM | 每层用不同宽度/头数，逐层参数分配 | [2404.14619](https://arxiv.org/abs/2404.14619) |
| MobileLLM | 「深而窄」+ 块间权重共享，专为端侧 | [2402.14905](https://arxiv.org/abs/2402.14905) |
| TinyLlama | 1.1B 在 3T token 上训练，证明小模型也能吃长数据 | [2401.02385](https://arxiv.org/abs/2401.02385) |
| MiniMind | 26M 参数从零训练全套（预训练/SFT/DPO/GRPO）的工程范式 | [GitHub](https://github.com/jingyaogong/minimind) |
| Pleias-RAG | 350M 专门做 RAG/引用 | [2504.18225](https://arxiv.org/abs/2504.18225) |

**可借鉴点**：数据从 TinyShakespeare 换成 **TinyStories + 合成算术/指令/RAG**，更匹配 2–3M 模型；MiniMind 的分阶段脚本结构直接作为工程参照。

## A.9 批次九：世界模型 / 持续学习 / 可解释

| 工作 | 一句话机制 | 论文 |
|---|---|---|
| LeJEPA | 无需启发式防坍塌的 JEPA，理论可证 | [2511.08544](https://arxiv.org/abs/2511.08544) |
| JEPA 世界模型规划 | 在嵌入空间预测下一状态，用于物理规划 | [2512.24497](https://arxiv.org/abs/2512.24497) |
| LeWorldModel（2026） | 像素端到端 JEPA，只需两个损失项 | [2603.19312](https://arxiv.org/pdf/2603.19312v2) |
| Nested Learning / Hope | 按「更新频率」分层，把上下文学习当内层优化 | [2512.24695](https://arxiv.org/abs/2512.24695) |
| E2E Test-Time Training | 长上下文不换架构，测试时用下一 token 预测更新权重 | [2512.23675](https://arxiv.org/abs/2512.23675) |
| SAE on small gene LM | 小模型激活里也能抽出可解释特征 | [2507.07486](https://arxiv.org/abs/2507.07486) |
| KronSAE | Kronecker 分解 + 门控，降低 SAE 编码成本 | [2505.22255](https://arxiv.org/pdf/2505.22255.pdf) |
| SAE 暗物质 | SAE 仍有大量未解释方差 | [2410.14670](https://arxiv.org/pdf/2410.14670v2.pdf) |
| Tuned Lens | 逐层训练仿射探针，比 logit lens 更准 | [2303.08112](https://arxiv.org/abs/2303.08112) |

**可借鉴点**：SAE 在 d=128、8× 扩张下可训练（几十万参数），能给出「小模型也学到了可解释特征」的证据；JEPA/Nested Learning/TTT 只做报告章节，不在 CPU 上训练。

---

# 附录 B：冷门技术取舍（Tier 1 / 2 / 3）

## Tier 1 — 必做，能跑出数字

1. GQA / MLA / QK-Norm / SwiGLU / RMSNorm / RoPE(+YaRN) — 注意力与基础块消融
2. MoE（共享 + 细粒度 + 无 aux loss）— 负载熵与 PPL
3. MTP — 主任务 PPL + 草稿接受率
4. Muon + WSD + μP 式 lr 迁移 — 同 step loss 对比
5. **Hyper-Connections（2 流）** — 替代普通残差，成本极低
6. **BitNet 三值 QAT** — 额外一个小变体，展示极端压缩
7. **Coconut 连续思维** — SFT 阶段加 `<|latent|>` 回灌
8. **Chain of Draft** — SFT 数据改成极简草稿格式
9. SFT / DPO / GRPO + **rStar 式拒绝采样**
10. **LayerSkip 早退自推测 + n-gram 草稿** — 替代独立草稿模型
11. int8 逐通道量化
12. RAG + 算术工具 + ReAct 循环
13. MDLM 掩码扩散精修头
14. SAE（8×）+ logit lens + 注意力熵
15. **Grokking 探针**（mod 97 加法，2 层模型）

## Tier 2 — 时间允许就做

- TRM 式 2 层权重共享递归（与 6 层同参数量对比）
- MoR 式 token 级递归深度（简化：每 token 最多循环 2 次）
- 简化 GLA 层替换 1/4 注意力（混合架构消融）
- xLSTM / RWKV-7 之一的最小实现对照
- SimPO / KTO / ORPO 三者之一与 DPO 对照
- 6 层教师 → 2 层学生蒸馏
- Absolute Zero 式自出题（a+b，代码验证）
- 自一致性 / best-of-n 曲线
- 简化 TTT：推理时对当前上下文做几步梯度更新

## Tier 3 — 只写分析与接口，明确标注「未训练」

- BLT 字节级 patch（实现复杂度 × 数据量）
- SEDD / Bayesian Flow Networks（与 MDLM 只选一个实现）
- JEPA / LeWorldModel 世界模型
- Nested Learning / Hope
- Chameleon / Transfusion 多模态早期融合
- FP8 / PagedAttention / 分布式训练
- 十亿级以上 MoE

---

# 附录 C：冷门调研对 Fusion-1 方案的修正

1. **草稿模型 → 自推测**：原计划单独蒸馏一个 draft model；改为 **LayerSkip**（训练时对层做 dropout，推理时前 3 层起草、后 3 层验证）+ n-gram/REST 兜底，零额外参数，且更符合「融合」主题。
2. **残差 → Hyper-Connections**：2 条残差流，学习层间连接矩阵，参数量增加可忽略，但能讲「深度连接」的故事。
3. **加入三值 QAT 变体**：同一套代码用 `ternary=True` 再训一个小模型，对比 fp32 / int8 / 三值的体积-PPL 曲线，直接呼应 BitNet 与 Litespark。
4. **加入 Coconut 与 Chain-of-Draft**：SFT 数据同时准备「显式 CoT」「极简草稿」「连续 latent」三种格式，比较同算力下的准确率与 token 数。
5. **加入 SAE 与 Grokking**：SAE 解释隐藏层，Grokking 探针解释训练动力学——这两个是「研究感」最强、成本最低的实验。
6. **数据换成 TinyStories 为主**：TinyShakespeare 只作为自然文本补充；主 corpus 用合成故事 + 算术 + 指令 + RAG 知识库。
7. **保留「不加速」的诚实报告**：自推测在 CPU 上可能 <1×（SparseSpec 已警告），报告必须给出接受率、验证开销与 wall-clock 三项，不能只报理论加速。
