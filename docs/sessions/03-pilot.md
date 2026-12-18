# Antigravity 的研究假设与初筛

[返回会话索引](README.md) · [早期试验记录](../history/harness_migration_pilot_report.md)

> **交接注**　从跨模型迁移的假设到第一批 CMU 补丁对比。这里的模型数和样本量小于后续实验。

[模型画像](#q1) · [相关工作区别](#q2) · [动机实验](#q4) · [结果解读](#q9)

以下为当时的问答节选。研究设想、旧数据及文献判断均保留原讨论语境。

<a name="q1"></a>

## 01　12-10　Antigravity · Profile调研(1214)

**提问**

> 现在有什么Agent画像之类的工作吗？我现在的主要想法是不同Model对不同Harness的使用能力不同，如 Better Harnesses, Smaller Models ，因此我想要一个跨Model的Harness迁移的工作，我的一些想法主要是借鉴一下推荐系统领域的冷启动和用户画像的idea，我想你帮我找一些经典的有影响力的相关工作，然后简短汇总，然后再评估一下这个方向做ICML或者ACL的可行性

**回复**

你抓到的这个痛点非常准。你附的 CMU 论文 *Better Harnesses, Smaller Models*（arXiv:2607.08938）在 **RQ4** 中明确证实了“不同模型的失败模式不同，优化好的 Harness 无法直接跨模型迁移”，甚至在 **Section V-B** 直接点出了未来方向：*“develop more fine-grained task and model profiles based on individual failure modes / capabilities to better predict when a task is likely to benefit from harness adaptation, and what kinds of harness edits are most likely to help.”*

目前“Agent/Model 画像”已经有了一些早期和并发工作，但**主要集中在单轮 LLM 路由或纯 Prompt 迁移上，真正面向“跨模型结构化 Harness 迁移”的系统性工作还很少**。下面按三条脉络汇总经典及前沿相关工作，再给出 ICML / ACL 的可行性评估与破局建议。

#### 一、相关经典与高影响力工作简短汇总

#### 1. Model / Agent 能力画像与低成本探测（Profiling & Probing）
* **EmbedLLM** (*ICLR 2025 Spotlight*, arXiv:2410.02223)：**模型表征经典**。类似推荐系统中的矩阵分解/协同过滤，通过编码器-解码器把大量 LLM 映射到低维向量空间，用于低成本预测模型在不同问题上的正确率与路由。
* **RouteProfile** (*UIUC*, arXiv:2605.00180, 2026)：**最直接研究“LLM 画像设计空间”的工作**。从组织形态（平铺 vs. 图结构）、表征类型、聚合粒度（query 级 vs. 领域级）、可学习性四个维度系统评估了 LLM Profile，并验证了结构化画像在**新模型冷启动**场景下的优势。
* **Observational Scaling Laws** (*NeurIPS 2024 Spotlight*) & **tinyBenchmarks** (*ICML 2024*)：**心理学测量（IRT）画像经典**。前者发现不同家族模型的复杂能力落在极低维的能力流形上；后者用项目反应理论（IRT）挑选约 100 个高区分度“锚点样本”就能精准刻画模型能力——这本质上就是**主动探测式冷启动**的理论基础。
* **MAST** (arXiv:2503.13657) / **AgentErrorTaxonomy** (arXiv:2509.25370) / **Benchmark Profiling** (*EMNLP*)：从行为轨迹和失败模式出发，建立 Agent 缺陷分类学或底层认知能力画像，为你构建“面向 Harness 的能力画像维度”提供现成词表。

#### 2. Harness 自动优化与跨模型迁移（最接近的直接竞品/前序）
* **Meta-Harness** (*Stanford*, arXiv:2603.28052, 2026) & **ADAS / AgentSquare** (*2024*)：自动化 Agent/Harness 代码搜索的代表作。Meta-Harness 提出用文件系统向 Meta-Agent 暴露完整原始轨迹来优化外围 Harness。
* **PromptBridge** (arXiv:2512.01420, 2025/2026)：**最直接的跨模型 Prompt 迁移工作**。针对“Model Drifting”现象，先在少量校准任务上做源/目标模型的反思式 Prompt 对齐，再学一个跨模型映射器，实现 unseen task 上的免重搜迁移。
* **Teaching the Harness (SAT)** (*Student-Aware Skill Transfer*, 2026)：**极近并发工作**。由强老师模型结合先验统计与**诊断性探针（Diagnostic Probing）**构建特定 Student Model+Harness 的“学习者画像”，再针对性生成并迁移可复用 Skill 库。
* **Life-Harness** (arXiv:2605.22166, 2026) & **Harness-Bench / HarnessDev** (2026)：前者研究可跨模型复用的运行时接口演化；后两者评测了 **Model × Harness 交互效应**，印证了单模型演化出的 Harness 跨模型迁移经常失效。
* **Don't Adapt SLMs for Tools; Adapt Tool Schemas to the Models** (arXiv:2510.07248, 2025)：聚焦小模型工具调用短板，针对模型特点改写 Tool Schema。

#### 3. 推荐系统冷启动 / 协同过滤向“模型配置与路由”的迁移
* **Probabilistic Matrix Factorization for AutoML** (*Fusi et al., NeurIPS 2018*)：**必读经典祖师爷**。首次将推荐系统的概率矩阵分解用于“新数据集冷启动下的机器学习 Pipeline/超参推荐与贝叶斯优化热启动（Warm-Starting）”。你的思路在方法论谱系上与它高度同源。
* **RouteLLM** (*LMSYS, ICLR 2025*) / **GraphRouter** (*ICLR 2025*) / **RouterDC** (*NeurIPS 2024*)：分别用矩阵分解、异构图神经网络（Inductive GNN）、双塔对比学习做 `(Query, Model)` 匹配。其中 **GraphRouter** 和 **RouterDC** 专门攻克“新发布模型无历史交互日志”的冷启动问题。
* **RecSys 冷启动本体经典**：如果你要借鉴算法机制，最贴合的是 **MeLU** (*KDD 2019*，元学习少样本冷启动适配) 和 **Interview-based / Active Learning Cold-Start**（用少量高信息增益问题给新用户“体检”）。

#### 二、做 ICML / ACL 的可行性评估

**总体判断：选题非常扎实、时效性极强，完全具备冲顶会（ACL 很契合，ICML 需强化数学抽象）的潜力；但成败取决于你能否避开三个典型审稿雷区。**

#### 三大核心雷区（审稿人几乎一定会问）
1. **防止“推荐系统类比”流于表面（选择 vs. 合成）**
   * 传统 RecSys 是在**固定离散 Item 池**里做排序；但 Harness 是由 Prompt、Tool Wrapper、Filter、Hook、Context Manager 组成的**结构化可组合代码空间**。
   * 如果只做“给新模型从已有 Harness 池里推荐一个现成的”，容易被批为 `RouteProfile / GraphRouter` 的套壳，且实验上限很低（因为池里可能根本没有完全适合新模型的现成 Harness）。
2. **模型池太小会导致“协同过滤/画像”失去说服力**
   * 如果只测 3–5 个模型（像 CMU 原文那样），审稿人会直接质疑：“一共就 3 个模型，直接拿 Frontier LLM 诊断重搜一遍才花 \$20，为什么要大费周章建画像和冷启动矩阵？”
   * **必须把模型维度做宽**：至少覆盖 **15–30 个跨家族、跨尺寸、跨训练阶段的模型**（如 Qwen / Gemma / Llama / Mistral / DeepSeek / Phi / 闭源家族等），做严格的 **Leave-One-Family-Out（跨家族冷启动）** 评测，矩阵分解/图协同迁移的价值才会凸显。
3. **与 PromptBridge、SAT、Life-Harness 的清晰区隔**
   * 对比 **PromptBridge**：你解决的不是单一文本 Prompt 映射，而是异构 Harness 组件（Tool/Hook/Context/Loop）之间的**权衡（Trade-off）与组合迁移**（例如加长 Prompt 会恶化小模型的 Long-Context 表现）。
   * 对比 **SAT / Better Harnesses**：它们对每个新模型都是孤立地在线诊断重来；你的核心卖点是**跨模型复用历史经验（Collaborative Transfer）**——利用历史 `Model × Task × Harness_Edit` 交互知识，把新模型的冷启动迁移成本从 \$20 / 20+ 轮压缩到极低预算（如 0-shot 或 1–3 轮热启动）。

#### 三、如何把 Idea 拔高到顶会水准（建议方法框架）

你可以把“用户画像 + 冷启动”具象化为一个非常干净的三段式框架：

1. **Agent 能力“体检”冷启动（Active Diagnostic Probing）**
   借鉴 IRT（`tinyBenchmarks`）与推荐系统面试式冷启动：不靠泛泛的公开榜单总分，而是构建一小组极低成本（如 \$0.5 以内）的**微探针任务（Micro-Probes）**，专门探测新模型在 **Tool Schema 遵循、JSON/XML 格式稳定性、长轨迹防死循环、多步规划、上下文抗干扰** 五个维度上的“失败指纹（Failure Profile）”，结合静态元数据形成新模型画像。

   这是最能打动审稿人的核心 Insight：把源模型上已优化好的 Harness 拆成两层：
   * **任务共性骨架（Task-Specific）**：领域规则、业务流程、核心环境知识——**直接跨模型继承**；
   * **模型补偿补丁（Model-Specific Patches）**：如防循环 Hook、工具裁剪、工具封装脚本、上下文压缩器——**与模型画像强耦合**。
3. **基于画像的协同补丁推荐与热启动（Profile-Guided Transfer & Warm-Start）**
   利用历史 `(Model Profile, Task Property, Harness Patch) → ΔPerformance` 的交互数据，通过协同过滤/双塔/图模型为新模型预测最优的 **Model-Specific Patch 组合**（解决 0-shot 迁移），并将其作为自动化搜索（如 Meta-Harness / GEPA）的初始解（解决 Few-shot 温启动，展示明显的 Cost–Accuracy Pareto 优势）。

#### 四、ICML vs. ACL 投递选择建议

| 维度 | 投 **ACL**（ARR 机制） | 投 **ICML** |
| :--- | :--- | :--- |
| **匹配度** | **极高（首选推荐）** | **中高（门槛更硬）** |
| **审稿人最看重什么** | 清晰的 LLM Agent 行为洞察、可解释的“失败画像 → 补丁迁移”机制、详实的错误分析与消融、实用成本收益（如省 80% 迁移预算） | 形式化建模深度（如 IRT/Active Probing 的信息论选点、贝叶斯/Bandit 温启动收敛性、跨模型能力潜空间的低维结构发现）、强理论或大规模实证规律 |
| **建议包装定位** | **Method + Analysis / Benchmark**：强调模型快速迭代下的 Harness 迁移痛点，贡献一套 `Model×Harness` 跨模型诊断数据集 + 画像驱动的解耦迁移框架 | **ML Problem Formulation**：抽象为 *Cold-Start Structured Configuration Transfer*（对标 NeurIPS'18 PMF for AutoML），重点打“主动探测预算 vs. 迁移性能”的严谨优化与泛化边界 |
| **节奏考量** | ARR 滚动截稿，迭代实验与润色时间充裕 | 截稿周期固定且竞争极激烈，需要提前把 20+ 模型的大规模矩阵实验跑完 |

**一句话建议**：如果你手头算力/API 预算允许铺开 **15–20+ 个模型** 来做跨家族冷启动实验，且能把 **“Harness 解耦（任务骨架 + 模型补丁）+ 主动微探针画像”** 这个闭环跑通，**先冲 ACL 是性价比最高、最稳妥的路径**；如果在主动探针选择或协同迁移算法上有漂亮的数学/统计建模，再冲 ICML 会非常有竞争力。如果你愿意，我可以帮你进一步把这套框架的实验设计（选哪些模型、任务和 Baseline）具体拆出来。

<a name="q2"></a>

## 02　12-10　Antigravity · Profile调研(1214)

**提问**

> 可以解说一下我们的核心贡献以及和PromptBridge、SAT两个工作的区别吗？请简短回答

**回复**

#### 一、你的核心贡献（可提炼为 3 点）

1. **新范式：将跨模型 Harness 迁移形式化为“画像驱动的冷启动协同迁移”**
   突破现有工作“每换一个新模型就重新盲搜（如 *Better Harnesses*）”的孤立范式，利用历史多模型 × 多任务 × 多 Harness 的交互经验，实现新模型（甚至未见家族）的 **0-shot 迁移与低预算热启动（Warm-Start）**。
2. **核心机制：主动微探针画像 + Harness 双因子解耦迁移**
   * **冷启动画像**：借鉴 IRT 与面试式冷启动，用极低成本微探针快速测出新模型的**能力-失败指纹**（工具调用、格式遵循、防循环、长上下文等短板），无需完整试错。
   * **结构化解耦**：将优化好的源 Harness 拆为**跨模型共享的任务骨架**（流程/领域知识）与**模型绑定的补偿补丁**（Hook、Tool Filter/Wrapper、Context 压缩），按新模型画像协同检索并装配补丁，解决组件间的 Trade-off。
3. **实证价值：跨家族冷启动泛化与显著降本**
   在宽模型池上证明：仅用极少探测与微调预算，即可恢复甚至逼近从头 Meta-Agent 昂贵搜索的性能。

#### 二、与 PromptBridge、SAT 的核心区别

| 对比维度 | **PromptBridge** | **SAT (Teaching the Harness)** | **你的工作（Profile-Driven Harness Migration）** |
| :--- | :--- | :--- | :--- |
| **迁移/改造对象** | **纯文本 Prompt** | **自然语言 Skill 库**（底层 Harness 固定不变） | **完整结构化 Harness**（Prompt + Tools + Hooks + Context/Loop 组件及组件间权衡） |
| **核心范式** | **成对翻译（Pairwise Mapping）**：在源-目标模型对上跑校准任务学文本映射 | **单模型在线教学（Isolated Teaching）**：强老师对单个学生做诊断并逐条写 Skill | **多模型协同迁移（Collaborative Cold-Start）**：基于历史多模型交互矩阵 + 新模型画像跨模型复用补丁 |
| **冷启动扩展性** | 每换一对新模型组合，需重新在校准集上做双模型反思对齐 | 每换一个新学生模型，老师需从零重新建模与生成 Skill | **天然支持 Unseen Model 冷启动**：轻探针定位画像即可直接复用全历史模型库的适配经验 |
| **核心技术抓手** | 反思式 Prompt 对齐 + 提示词改写器 | 教师视角的 Learner Modeling + 探针验证 | **任务/模型双因子解耦 + 主动探针画像 + 协同补丁推荐/搜索热启** |

**一句话区分（写进 Introduction 用）**：
* **PromptBridge** 迁的是“单一文本提示词”，且依赖成对校准；
* **SAT** 是在“固定 Harness”内由强老师给单个学生从头教 Skill；
* **你的工作** 则是直接迁移和重组**可执行的异构 Harness 代码组件**，并把单模型的孤立试错升级为**多模型历史经验驱动的冷启动协同迁移**。

<a name="q3"></a>

## 03　12-10　Antigravity · Profile调研(1214)

**提问**

> 将优化好的源 Harness 拆为跨模型共享的任务骨架（流程/领域知识）与模型绑定的补偿补丁这个是从哪里想出来的？请简短回答

**回复**

主要来自三个地方的自然结合（不是照搬某篇现成论文，而是把你附的论文现象 + 推荐系统思想提炼出来的）：

1. **直接来自你附的 CMU 论文（RQ4 实验现象）**
   论文第 9 页观察到两类性质完全不同的 Harness 修改：
   * 一类是**所有弱模型都缺的任务信息**（如 `anomaly-detection` 里的数据库表命名规范、业务审批步骤）——本质是**任务共性**；
   * 另一类是**特定模型的怪癖/短板**（如 `qwen3-coder` 工具调用误吐 XML、`ministral-3-8b` 文件编辑频繁出错）——本质是**模型特性**。直接把整套 Harness 迁过去会“水土不服”，但把这两部分拆开就能各司其职。
2. **数学上直接对应你提到的“推荐系统矩阵分解”**
   经典推荐系统（如 Bias-SVD）把交互拆成：
   $$\hat{r}_{m, t} = \underbrace{b_t}_{\text{任务共性骨架}} + \underbrace{p_m^\top q_t}_{\text{模型画像与补丁的个性化匹配}}$$
   只迁 $b_t$、按画像重配 $p_m^\top q_t$，在推荐系统里就是标准的**去偏 + 个性化冷启动**思路。
3. **迁移学习与编译原理的经典思想**
   对应迁移学习里的 **Domain-Invariant / Specific 解耦**，以及编译器里的 **前端（平台无关中间表示）+ 后端（硬件特定优化）** 分离。

这个“双因子解耦”正是你这篇工作在方法论上**最有辨识度、最容易讲清 Story 的核心亮点**。

<a name="q4"></a>

## 04　12-10　Antigravity · Profile调研(1214)

**提问**

> 你觉得如果要一个motivation实验来快速判断这个idea的可行性，这个实验需要怎么设计，能涵盖最主要的不确定能否work的地方？

**回复**

一个好的 Motivation / Pilot 实验不追求大而全，核心目标是**用最低成本、最快速度（理想情况 1 周内、复用 CMU 开源仓库 `migration-analysis`、预算 \$50–\$100）检验最可能导致整个 Idea 失败的 3 个核心不确定性**。

这个方向最不确定的 3 个问题分别是：
1. **解耦是否成立**：Harness 真的能拆成“任务骨架 + 模型补丁”吗？直接整套迁移真的有明显负迁移吗？
2. **画像是否有效（低秩 & 跨任务一致）**：模型的短板/对补丁的偏好是否跨任务稳定，且能被廉价微探针预测？（这是推荐系统协同过滤能 work 的数学前提）
3. **是否打得过最简单的强 Baseline**：画像迁移 + 热启动，真的比“直接把源 Harness 扔给 Frontier LLM 改 2 轮”更强/更省吗？

#### 推荐的三步快速验证实验设计

#### 实验 1：跨模型迁移与“骨架/补丁”解耦验证（测不确定性 1）
* **最小规模**：选 CMU 开源库里的 **2–3 个代表性任务**（如 `budget-approval`、`anomaly-detection`、`playwright-testing`） × **4–5 个不同家族小模型**（如 Gemma-4-26B、Qwen3-Coder-30B、Ministral-3-8B、Llama-3.3-8B/70B、DeepSeek-Distill）。
* **做法**：直接拿 CMU 已有（或快速跑出）的源模型最优 Harness $H_A$，手工（或用强 LLM）拆成两份：
  * $H_A^{\text{task}}$（只保留业务流程/领域知识等任务骨架）
  * $H_A^{\text{model}}$（剥离出的模型补丁，如防循环 Hook、工具裁剪、工具包装器）
* **对比 4 组迁移到目标模型 $M_B$ 的效果**：
  1. `Base`（通用原始 Harness）
  2. `Direct Transfer`（整套 $H_A$ 直接给 $M_B$）
  3. `Skeleton Only`（只给 $H_A^{\text{task}}$）
  4. `Skeleton + Target Patch`（$H_A^{\text{task}} + H_B^{\text{model}}$，对比 $M_B$ 从头搜的 Oracle）
* **Go / No-Go 判据**：
  * **Go**：`Direct Transfer` 存在明显不对称/负迁移（例如把 A 的繁琐约束或额外工具照搬给 B 反而让 B 变差），而 `Skeleton Only` 稳定正迁移，`Skeleton + Target Patch` 能逼近 Oracle。*(注：这张迁移矩阵做好了可以直接当论文 Figure 1)*
  * **No-Go 预警**：如果 `Direct Transfer` 在几乎所有模型上就已经逼近 Oracle，说明“跨模型 Harness 迁移”本身是伪需求，立刻止损。

#### 实验 2：“模型 × 原子补丁”增益矩阵低秩性 & 微探针预测力（测不确定性 2，最关键！）
* **最小规模**：把模型池拉宽到 **8–12 个不同家族/尺寸模型**（这步**不跑 Meta-Agent 搜索**，只跑推理评估，成本极低）。
* **做法**：
  1. 定义 **5–6 类标准原子补丁**（Tool Filtering、Tool Schema Simplification/Wrapper、Anti-loop Hook、Step-by-Step Plan Scaffold、Context Compression）。
  2. 在 2 个任务上，分别测每个模型在 `Skeleton + 单个原子补丁` 下的精度增量 $\Delta \text{Acc}(m, p)$，得到一个 `Model × Patch` 收益矩阵（以及 Base 下的失败类型分布矩阵）。
  3. 设计 **5 个极简微探针**（各 10–20 条轻量样本，不依赖真实业务环境，如：40 个干扰工具中精准选工具、严格 JSON 输出、长对话防忘指令、多轮防重复死循环），跑完所有模型得到冷启动特征向量。
* **Go / No-Go 判据**：
  * **Go**：
    1. **跨任务一致性**：同一个模型在 Task 1 和 Task 2 的失败分布 / 补丁收益显著正相关（说明“模型画像”是模型固有属性，不是任务噪声）；
    2. **低秩性 + 可预测性**：对 `Model × Patch` 矩阵做 SVD/PCA，前 2–3 个成分能解释大部分方差；且用微探针画像做留一模型（Leave-One-Model-Out）预测“该模型最有效的 Top-2 补丁”，准确率/Spearman 显著高于随机或仅看公开榜单总分。
  * **No-Go 预警**：如果每个模型需要什么补丁跨任务完全随机、或公开榜单总分就能完美预测一切，那么“细粒度画像 + 协同冷启动”就立不住。

#### 实验 3：冷启动热启动 vs. 极简强 Baseline（测不确定性 3）
* **做法**：挑 2 个 Hold-out 未见家族模型，固定极小优化预算（例如 **\$2–\$4 或 0–3 轮迭代**，对比 CMU 原文的 \$20 / 20+ 轮），只比 3 条曲线：
  1. `From-Scratch`（从 Base 开始搜 3 轮 vs. 20 轮上限）
  2. `Naive Warm-Start`（直接从源模型完整 Harness $H_A$ 开始让 Meta-Agent 改 3 轮 —— **这是审稿人必拷打的隐形强 Baseline**）
  3. `Profile-Guided Transfer`（$H_A^{\text{task}}$ + 画像推荐的补丁作为 0-shot 起点，再视情况微调 1–3 轮）
* **Go / No-Go 判据**：
  * **Go**：你的方法在 **0-shot** 就能大幅领先 `Naive Warm-Start` 起点，并在 **1–3 轮（省 80%+ 预算）** 内明显拉开与前两者的差距、逼近 20 轮上限。
  * **No-Go 预警**：如果强 Meta-Agent 随便改 2 轮就能轻易把 `Naive Warm-Start` 改到跟画像迁移一样高，说明你的方法只在“极低/0-shot 预算”下有意义，后续论文定位必须转向 **Zero-Shot / Ultra-Low-Budget Migration** 或强化“大规模模型库下的批量自动化迁移”。

#### 执行顺序建议
先用 2 天把 **实验 1** 和 **实验 2 的跨任务一致性** 跑出来——这两步加起来不需要昂贵的搜索，只要看到“**直接迁会翻车 + 解耦有效 + 模型短板跨任务稳定**”这三个信号同时亮绿灯，这个 Idea 做顶会就已经稳了一大半。

<a name="q5"></a>

## 05　12-11　Antigravity · Profile调研(1214)

**提问**

> ok我们可以详细讨论一些关键细节，选择什么比较稳的平台或者参考工作来跑出跨模型迁移的失败？运行时间如何？目前初步实验能直接使用的只有两张3090

**回复**

两张 RTX 3090（共 48GB 显存）跑这个方向的 Pilot 和 Motivation 实验**完全够用，而且非常划算**（SLM 大批量 Rollout 零 API 成本，只需花几美元调外部 API 做分析/对比）。

下面按 **平台选型 → 2×3090 部署与模型搭配 → 真实运行时间估算 → 避坑指南** 给你一套可直接落地的方案。

#### 一、选什么平台最稳、最容易跑出“跨模型迁移失败”？

**核心原则**：初步实验**坚决避开重型 Docker/浏览器环境**（如 WebArena、完整版 TheAgentCompany、SWE-bench），因为环境抖动和容器开销会吃掉你 80% 的调试时间。首选**纯 Python、确定性评测、高工具/上下文压力**的平台：

#### 1. 最首选（性价比最高）：`LOCA-Bench` + CMU 原文仓库 (`malusamayo/migration-analysis`)
* **为什么最稳**：
  * `LOCA-Bench` (`hkust-nlp/LOCA-bench`) 全部基于**纯 Python 的 Mock MCP Server**（模拟 BigQuery、Slack、Sheets、WooCommerce 等），无重型容器依赖、评测 100% 确定。
  * 你附的 CMU 论文直接基于 `LOCA-Bench`（`stock-alert`、`anomaly-detection`）和简化的 `budget-approval`，并且开源了基于 `OpenHands software-agent-sdk` 的 Harness 代码与已优化好的 Harness，拿来就能直接交叉迁移测试，**连第一轮搜源 Harness 的成本都省了**。
* **为什么最容易出“跨模型迁移失败”**：
  * 看 CMU 论文 Table II 就能发现现成的剧烈分化：`anomaly-detection` 暴露了 **40+ 个 MCP 工具**且返回极长数据；`stock-alert` 上 Qwen3-Coder 优化后 96.7%，Gemma-4 只有 58.9%，Ministral 更是 0%。
  * 更爽的是 `LOCA-Bench` 支持**可控调节上下文长度与干扰工具数**，极易稳定复现“A 模型需要强过滤/自定义工具，迁给 B 模型反而掉点或不够用”的现象。

#### 2. 强力备选 / 第二验证域：`AppWorld` (`stonybrooknlp/appworld`)
* **特点**：纯 Python 沙盒 + SQLite 状态机，9 个模拟 App、457 个 API，状态级单测评测，速度极快。
* **为什么容易出迁移失败**：需要 Agent 在海量 API 中探索并写代码调用。不同模型对“代码式工具封装 vs 原始 API 文档”、“长 Prompt 规约 vs 分步规划”的敏感度差异极大，非常容易测出负迁移。

#### 3. 轻量补充：`τ-bench / τ²-bench` (`sierra-research/tau2-bench`)
* **特点**：纯 Python、无 Docker、极轻量，测复杂业务政策遵循（Instruction-Following）与多轮工具调用。
* **注意点**：需要一个 User Simulator LLM，会带入轻微随机性，适合作为第二个辅助任务域，主实验建议放 `LOCA-Bench` 或 `AppWorld`。

#### 二、两张 3090（48GB）的模型选型与部署细节

RTX 3090 是 Ampere 架构（**无原生 FP8 加速**），最稳的高速推理组合是 **vLLM（或 SGLang） + OpenAI 兼容接口**：

* **必开提速开关**：务必开启 `--enable-prefix-caching`（前缀缓存）和 `--enable-auto-tool-choice`。Agent 多轮轨迹每步会重复发送前面 80%–90% 的上下文，开 Prefix Caching 后吞吐能直接涨 **2–4 倍**。
* **模型池分层（刚好覆盖 5 个家族 + 明显的能力/格式差异）**：
  * **单卡 3090 即可跑（BF16 占 15–18GB，两张卡可开 2 个独立实例数据并行）**：
    * `Qwen3-8B` / `Qwen2.5-7B-Instruct`
    * `Llama-3.1-8B-Instruct`
    * `Ministral-8B` / `Ministral-3-8B`
    * `Gemma-2-9B-it`（或 `Gemma-3-12B` 用 AWQ）
    * `DeepSeek-R1-Distill-Qwen-7B`（推理型模型，和普通 Instruct 模型对 Harness 的反应截然不同，**极容易制造跨模型迁移失败！**）
  * **双卡 3090 稳跑（AWQ / GPTQ-Int4 Marlin 核，几乎无损且极快）**：
    * `Qwen3-30B-A3B` / `Qwen3-Coder-30B-A3B`（MoE 激活仅 3B，Int4 占 ~17GB，在 3090 上快得离谱，且刚好直接对齐 CMU 论文）
    * `Gemma-4-26B-A4B`（Int4 同样能塞进双 3090，直接对齐 CMU 论文）
    * `Mistral-Small-24B-Instruct-AWQ` / `Phi-4-14B` / `Qwen2.5-32B-Instruct-AWQ`

> **关键提醒**：如果后续需要跑 Meta-Agent 或生成 Harness 拆分，**不要用本地 3090 跑强模型**，直接调云端 API（几美元搞定）；把两张 3090 全部留给最耗 Token 的 SLM 批量评测。

#### 三、运行时间估算（基于 2×3090 + vLLM 并发）

在纯 Python 环境（`LOCA-Bench` / `AppWorld`）下，环境执行几乎不耗时，瓶颈全在 LLM 推理。按每个 Agent 任务平均 **10–20 轮交互、总输出 2k–3k tokens**，配合 vLLM **8–16 并发** + Prefix Caching：

| 模型规格 | 2×3090 部署方式 | 并发总生成速度 | 单题摊销时间 | 跑 30 题耗时 | 跑 50 题耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **7B–9B (BF16)** | 双卡各起 1 实例（DP=2） | ~600–1000 tok/s | **3–6 秒** | ~2–3 分钟 | ~3–5 分钟 |
| **30B-A3B MoE (AWQ)** | 双卡 TP=2（或单卡） | ~400–700 tok/s | **4–8 秒** | ~3–4 分钟 | ~5–7 分钟 |
| **24B–32B Dense (AWQ)** | 双卡 TP=2 | ~150–300 tok/s | **10–20 秒** | ~6–10 分钟 | ~10–17 分钟 |

按这个速度推算你的 Motivation Pilot 总耗时：
1. **实验 1（跨模型迁移矩阵 + 解耦验证）**：
   * 选 2 个任务（各抽 **30 题**，CMU 原文验证集也才 20 题） × 4 个模型 × 4 套 Harness = **32 组评估**。
   * 总耗时：**约 2–3 小时**（一个下午就能看到第一张跨模型迁移热力图！）。
2. **实验 2（8 模型 × 5 原子补丁矩阵 + 微探针）**：
   * 2 任务（各 30 题） × 8 模型 × 5 补丁 = **80 组评估**。
   * 总耗时：**约 6–8 小时**（挂一个晚上跑完）；微探针每个模型只需 **1–2 分钟**。

#### 四、3090 上最容易踩的 3 个工程坑（提前避开）

1. **防弱模型死循环拖垮整批耗时**：弱模型在 Base Harness 下经常陷入重复调用死循环，把 3 分钟的实验拖成 1 小时。务必在评估器里强制加 `max_steps = 25`（或 `30`）+ `max_tokens_per_turn = 1024` + 连续重复相同调用 3 次直接判停（并记录为 Loop 失败模式，顺便直接作为画像特征！）。
2. **按“模型”为外层循环批量跑**：脚本写 `for model in models: load_vllm(model); for task, harness in ...` ——千万别按任务外层循环反复启停 vLLM，否则光加载权重就浪费几十分钟。
3. **统一 Tool Calling 适配层**：不同开源模型（Qwen、Llama、Ministral、DeepSeek）的原生 Function Calling 模板坑很多（这恰恰也是真实跨模型迁移失败的重要来源之一！）。建议固定使用 vLLM 官方推荐的各模型 `--tool-call-parser`，并把“解析失败/畸形 JSON/XML 错乱”完整记入轨迹日志——**这本身就是你画像里极有价值的 Failure Mode 数据**。

如果你准备动手，建议今天就可以先把 `malusamayo/migration-analysis` 或 `LOCA-Bench` 拉下来，挑 **`anomaly-detection` + `budget-approval`** 两个任务，用 2 张 3090 先跑通 `Qwen3-8B` / `Qwen3-30B-A3B` / `Ministral-8B` / `Llama-3.1-8B` 的 4×4 迁移矩阵，一晚上就能知道这个 Idea 能不能一战封神。

<a name="q6"></a>

## 06　12-11　Antigravity · Profile调研(1214)

**提问**

> 开始实验前还想讨论一下，增益矩阵低秩性 & 微探针预测这个非常关键，我们需要讨论一下怎么设计比较合理？怎么借鉴推荐系统的技术？有没有什么直观的可视化验收的预期效果？

**回复**

这部分确实是整篇工作的“地基”——只要把**增益矩阵设计、推荐系统冷启动建模、可视化验收标准**这三件事先想透，后面写代码和写论文都会极其顺滑。

#### 一、增益矩阵 & 微探针：怎么设计才合理、不失真？

#### 1. 增益矩阵 $G$ 怎么定义？（避开“伪低秩”陷阱）
**千万不要直接拿原始准确率 `Acc(m, h)` 做矩阵分解！**
因为原始准确率混杂了“强模型天然比弱模型分高”，做 SVD 第一主成分只会学出“模型总体强弱”，审稿人会一眼识破。

合理的定义分三步：
1. **固定任务骨架，构造正交的“原子补丁空间” $\mathcal{P}$**（直接对齐 CMU 论文 Section II-B 的分类）：
   * $p_1$ **Tool Filtering**：裁剪无关干扰工具（如 40+ 工具裁到核心 7 个）
   * $p_2$ **Tool Wrapper / Schema 简化**：把易错工具封装成高层/容错接口
   * $p_3$ **Anti-Loop / 约束 Guardrail Hook**：代码层拦截重复调用或违规输出
   * $p_4$ **Step-by-Step Plan Scaffold**：在 System Prompt 显式给分步计划
   * $p_5$ **Context Compression / Pruning**：压缩或截断冗长工具返回
   * $p_6$ **Format / Tool-Call Few-Shot**：补充调用格式示范
2. **记录相对增益**（对 8B 模型建议同时记 **连续子目标进度分** + **最终通过率**，防止全 0 地板效应）：
   $$G_{m,(t,k)} = \text{Score}(m, H_t^{\text{skeleton}} \oplus p_k) - \text{Score}(m, H_t^{\text{skeleton}})$$
3. **双中心化去偏（Double-Centering，关键！）**：
   $$R_{m,(t,k)} = G_{m,(t,k)} - \mu - b_m - b_{t,k}$$
   去掉“某模型平均提升幅度 $b_m$”和“某补丁对大家都通用的平均收益 $b_{t,k}$”，剩下的纯交互残差矩阵 $R$ 如果依然呈现强低秩性，才能铁证**“不同模型对不同 Harness 补丁存在低维潜因子匹配规律”**。

#### 2. 微探针（Micro-Probes）怎么设计？
三条硬原则：**任务无关（防 Data Leakage）、极低成本（1–2 分钟跑完）、直击单维失败模式**：

| 探针组（每组 15–20 条轻量合成题） | 测什么“失败指纹”指标（连续值，不止 0/1） | 预期强预测哪类补丁 |
| :--- | :--- | :--- |
| **P1. 干扰工具选择** | 工具数从 5 增到 40 时的选对率衰减斜率 | `Tool Filtering` ($p_1$) |
| **P2. 严格 Schema / 编辑格式** | 嵌套 JSON / Diff 编辑的语法解析报错率 | `Tool Wrapper / Few-Shot` ($p_2, p_6$) |
| **P3. 报错诱导死循环** | 模拟工具返回 Error 后，模型重复相同错误调用的比例 | `Anti-Loop Hook` ($p_3$) |
| **P4. 长噪音指令保持** | 塞入 4k–16k 噪音观察后，遗忘 System 约束的比例 | `Context Compression` ($p_5$) |
| **P5. 多步拓扑依赖规划** | 4–5 步有先后依赖的小谜题中的步骤越序/提前终止率 | `Plan Scaffold` ($p_4$) |

**进阶加分设计（让探针本身有算法贡献）**：先建一个 100 题候选探针库，再用类似 `tinyBenchmarks`（IRT）或互信息/方差最大化的方式自动筛出 **Top 15–20 道“黄金探针”**，这样既省算力，又有方法论深度。

#### 二、怎么深度借鉴推荐系统技术？（拒绝浅层类比）

把问题严格映射到推荐系统：
* **User** = 新模型 $m$；**User Onboarding Interview** = 微探针体检向量 $x_m$（+ 架构/尺寸等静态元数据）
* **Item** = `(Task 特征, 原子补丁)`；**Rating** = 补丁增益 $G_{m,(t,k)}$

按“Pilot 先跑通 → 论文再拔高”的层次，有 **4 个极其贴合的经典 RecSys 技术**：

1. **偏置协同过滤 + 归纳特征映射（Bias-MF + Inductive Mapping / Dual-Tower）—— Pilot 首选**
   * 对历史模型做带偏置的低秩分解：$G_{m,(t,k)} \approx \mu + b_m + b_{t,k} + u_m^\top v_{t,k}$。
   * **冷启动桥接**：普通 MF 无法处理新模型，加一个轻量映射器 $f_\theta(x_m) \to \hat{u}_m$（线性 Ridge / 双塔 MLP，从微探针特征 $x_m$ 预测潜向量 $u_m$）。新模型跑完 2 分钟探针，直接算 $\hat{b}_{t,k} + f_\theta(x_{m_{\text{new}}})^\top v_{t,k}$ 即可 **0-shot 推荐补丁排序**。
2. **面试式主动冷启动（fMF: Functional Matrix Factorization, KDD'11 + IRT/CAT）—— 冲顶会大杀器**
   * 不让新模型把所有探针全跑一遍，而是把冷启动画像建成一棵自适应决策树/主动选点策略：每次动态挑**信息增益最大**的下一道微探针去问新模型，用 5–10 次交互就精准锁定其潜向量 $u_m$。
3. **补丁组合推荐（Slate Recommendation / Combinatorial Constraints）—— 解决组件 Trade-off**
   * CMU 论文指出多个补丁堆在一起会冲突（比如长 Plan + Few-shot 会恶化长上下文，多造 Tool 会恶化选工具）。借鉴推荐系统的 **Slate/Bundle 推荐**，在最大化预测总增益的同时加入互斥/Token/工具数约束，输出最优**补丁包**而非单个补丁。
4. **冷启动 → 温启动闭环（PMF-BO / Contextual Bandit）**
   * 借鉴 *Fusi et al. (NeurIPS'18) PMF for AutoML*：把推荐出的补丁包作为 0-shot 初始 Harness，随后在目标任务上只跑 1–3 轮真实评估，用观测到的少量真实反馈贝叶斯更新 $u_m$ 后验，完成极低成本的 Few-shot 温启动。

#### 三、4 张直观的可视化验收图（Pilot 验收标准 = 未来论文核心图）

跑完 Pilot 后，直接画这 4 张图，**每一张都能一秒判断“成没成”**：

1. **图 1：残差矩阵奇异值累计解释率图（Scree Plot + 随机置换基线）**
   * **验收对象**：低秩性是否真实存在。
   * **预期效果**：对去偏残差 $R$ 做 SVD，实线在 **Rank = 2~3** 时就迅速冲到 **70%–85%+**，显著拉开下方灰色“矩阵随机打乱 100 次”的随机基线带。
   * **警戒线**：如果实线几乎贴着随机带缓慢线性上升，说明交互接近噪声，需要检查补丁定义或任务区分度。

2. **图 2：模型 × (任务, 补丁) 聚类热力图（Clustermap of $R$）**
   * **验收对象**：模型短板是否跨任务一致、不同模型是否存在分化。
   * **预期效果**：肉眼可见清晰的**红蓝块状（Block）结构**：
     * 同一模型在不同任务上对同类补丁颜色一致（跨任务稳定）；
     * 不同模型自动聚成 2–3 类“画像簇”（例如：推理型模型如 DeepSeek-Distill 极需防死循环/格式约束但不需要显式 Plan；普通 8B 指令模型极需 Tool Filter + Plan Scaffold）。

3. **图 3：探针空间 vs. 真实增益空间的 2D 对齐散点图（PCA / Procrustes Alignment）**
   * **验收对象**：廉价微探针画像能否对齐真实任务上的 Harness 需求。
   * **预期效果**：用微探针算出的模型 2D 分布，与用真实任务增益矩阵算出的模型 2D 分布形状高度相似（连线短、簇结构一致，距离相关性 $\rho > 0.6$）。

4. **图 4：Leave-One-Model-Out 冷启动推荐对比图（重点打赢 Popularity 基线！）**
   * **验收对象**：微探针个性化推荐是否真有用。
   * **横轴/对比项**：对比 4 个方法在未见模型上的 **Top-1/Top-2 推荐补丁实测得分（或 Regret 离 Oracle 差距）**：
     1. `Random Patch`（随机选）
     2. **`Global Popularity`（最致命的基线！永远选所有历史模型平均收益最高的补丁）**
     3. `Leaderboard Baseline`（只用模型参数量/公开榜单总分预测）
     4. **`Ours (Micro-Probe + Inductive MF)`**
   * **预期效果**：`Ours` 必须**清晰拉开 `Global Popularity` 和 `Leaderboard Baseline`**——只要赢了 `Global Popularity`，就铁证了“细粒度个性化模型画像”不可替代！

#### 下一步怎么最小化试错？

<a name="q7"></a>

## 07　12-11　Antigravity · Profile调研(1214)

**提问**

> ok开始前还想问一个问题就是我们能否选一些比较好的Harness作为对比，譬如不宜太复杂或者一轮要跑很长时间，我希望我们的实验比较短小精悍，我们现在准备用的是什么harness呢？

**回复**

非常赞同“短小精悍”的原则！初步实验最怕引入**需要多次额外调 LLM 的重型 Harness**（比如多智能体辩论、Tree-of-Thought、每步用 LLM 做 Reflection/Summary），那不仅会让一轮耗时暴涨 3–10 倍，而且 CMU 论文也已经证明 **小模型根本驾驭不了多智能体/复杂编排**（全文 0 次成功）。

#### 一、我们准备用的底座 Harness 是什么？

采用 **极简、透明、确定性的单 Agent Tool-Calling Loop**（直接对齐 CMU 的 `software-agent-sdk` 精简结构，或用 ~150 行纯 Python 封装 OpenAI-compatible Tool Loop + Mock MCP 工具）：
* **底座（H0: Vanilla Base）**：`简单通用 System Prompt + 全部原始工具 + 标准 while 循环（硬上限 max_steps=20~25）`。
* 这样结构极干净，每个组件都可以像“乐高”一样独立插拔，且 8B 模型在 3090 上单题耗时稳控在 **3–10 秒**。

#### 二、推荐对比的 5+1 套“短小精悍”轻量 Harness

我们专门挑 **纯确定性 / 接口层改造、不增加额外 LLM 推理轮次** 的经典 Harness 范式做对比——它们**不仅不拖慢速度，反而比 Base 跑得更快**，而且正好与你前面要测的 **原子补丁 / 增益矩阵** 一一对应：

| 对比 Harness | 极简实现方式（0 额外 LLM 开销） | 针对的模型短板 | 相对 Base 耗时 |
| :--- | :--- | :--- | :--- |
| **H0. `Vanilla`** | 原始简短 Prompt + 全量工具 | 基线对照 | 基准 |
| **H1. `Lean-Tool`** | 剔除无关干扰工具 + 精简工具 Schema（类似 *AgentOccam*） | 工具多时选错工具、参数错 | **更快（-20%~40%）** |
| **H2. `Guardrail-Hook`** | 挂轻量 Python 钩子：拦截重复调用死循环 + 报错即刻给格式纠偏（类似 CMU `anti_loop_hook`） | 死循环、格式畸形、不守规则 | **更快（-30%~50%）** |
| **H3. `Plan-Skeleton`** | Prompt 中固化清晰分步骨架 + 1 条最小格式范例（类似 `AGENTS.md`） | 规划分解弱、漏步骤 | 基本持平或更快 |
| **H4. `Compact-Context`** | 规则化截断/提炼超长工具返回（保留关键字段/头尾，不做 LLM 总结） | 长上下文遗忘、被噪音带偏 | **更快（-20%~30%）** |
| **H5. `Macro-Tool`** | 把高频易错多步操作封装成 1–2 个高层复合工具（类似 CMU `query_mock_bigquery`） | 复杂工具组合、数据处理弱 | **显著更快**（1步顶5步） |

再加上 1 个 **Motivation 核心对照**：
* **H_transfer（跨模型直接迁移 Harness）**：直接把 CMU 论文里为 `Gemma-4` / `Qwen3-Coder` 优化好的完整复合 Harness 拿来套给不同 8B 模型，一眼就能测出“照搬整套 Harness 会不会水土不服/负迁移”。

#### 三、这套选型的最大好处
1. **快且省**：全都是单 Agent 轻量执行，没有 Reflection/Multi-Agent 的慢开销，单张 3090 一套配置 30 题只要 **2–4 分钟**。
2. **一鱼两吃**：H1–H5 既是清晰的**基线 Harness 对比组**，又天然构成了你的 **`Model × Patch` 增益矩阵列空间**，后面做低秩分解和推荐组合（Slate/Bundle）时完全无缝衔接。

1. 拉取 CMU 仓库（`malusamayo/migration-analysis`）检查现成任务与 Harness；
2. 顺手确认 `Qwen3-8B` 在单张 3090 上用 Docker 起 `vLLM` 服务的最小可行命令。

<a name="q8"></a>

## 08　12-11　Antigravity · Profile调研(1214)

**提问**

> 刚出错了，可以继续吗

**回复**

你可以直接点开下面这些已经生成好的文件进行验收：
* **完整实验验收报告（内含 4 张图与详细分析）**：[harness_migration_pilot_report.md](../../docs/history/harness_migration_pilot_report.md)
* **4 张独立验收图**：
  * 图 1（残差矩阵低秩奇异值谱 vs 1000× 随机基线）：fig1_low_rank_spectrum.png
  * 图 2（模型 × 补丁残差热力图 & 负迁移/非单调叠加对比）：fig2_gain_and_transfer.png
  * 图 3（静态微探针 vs H0 遥测空间对齐度）：fig3_probe_alignment.png
  * 图 4（LOMO & LOFO 冷启动推荐对比）：fig4_cold_start_lomo.png
* **完整统计原始数据**：summary.json

#### 核心结论速览（Conditional GO）
1. **绿灯（Motivation 强成立）**：去偏残差 $R$ 低秩性高度显著（**Rank-1 $p=0.001$，Rank-2 $p=0.011$**）；跨模型补丁正负号反转与非单调叠加显著（4/7 模型上盲目堆满所有补丁反而输给定向单补丁）；`Oracle` 相对 `Global Popularity` 有 **+35%（LOMO）到 +131%（LOFO）** 的提升空间。
2. **红灯纠偏（关键发现）**：纯静态单轮合成微探针无法预测多步闭环里的补丁驾驭能力，未能打赢 `Global Popularity`；而**跨任务协同矩阵补全（`Cross-Task MF`）在跨家族冷启动（LOFO）下已领先 `Global Popularity` +22.4%**（`+0.0928` vs `+0.0758`）。

你看完报告和 4 张图后随时告诉我——如果想顺着 **“交互式多步 Anchor Harness 冷启动面试 + 协同矩阵补全”** 这个修正方向继续深挖或扩充模型池，我们随时接着往下推进！

<a name="q9"></a>

## 09　12-11　Antigravity · Profile调研(1214)

**提问**

> 有点没看懂这个结果，可以解读一下吗？

**回复**

用大白话帮你把这整套实验结果翻译一下，其实核心就回答了**两个决定你能不能发顶会的“生死问题”**：

#### 一、先看总结论：两个赌注，**一赢一输，而且输的那个帮你省了两个月弯路**

你原本的 Idea 其实压了两个赌注：
1. **赌注 A（底层规律存在吗？）**：不同模型对不同 Harness 补丁的“适配度”，到底是真有隐藏规律（像推荐系统里看电影的品味标签），还是纯属随机玄学？
   * 👉 **结果：大赢！规律非常硬。**
2. **赌注 B（静态画像管用吗？）**：能不能靠一套和业务无关的“单轮静态体检题（微探针）”，给新模型做个 1 分钟体检，就猜出它在复杂多步任务里最适合哪套 Harness？
   * 👉 **结果：静态单轮体检行不通，但换用“真题交互试水（跨任务协同）”立刻跑出了正向信号。**

#### 二、4 张图逐张大白话解读

#### 1. 图 1（奇异值谱）：证明“推荐系统矩阵分解”在数学上真能用
* **我们测了啥**：把 7 个模型 × 15 种 `(任务, 补丁)` 的涨分表，减去“大模型天生分高”和“某些补丁对大家都好用”这两个大头，剩下的就是纯粹的**“模型个性偏好”**（残差矩阵 $R$）。
* **怎么看图**：
  * 灰色阴影是“如果模型偏好全是随机噪声”的曲线；
  * 蓝色实线是我们实测的曲线，**明显翘在灰色阴影上方**——只用 **2 个隐藏维度（Rank 2）** 就能解释 **74.5%** 的个性差异（Rank 1 显著性 $p=0.001$，Rank 2 $p=0.011$）。
* **人话翻译**：不同模型吃哪套 Harness **不是随机玄学**，背后真有 2–3 个核心隐性特征在支配（就像推荐系统里“科幻迷/文艺迷”那样），所以**用协同过滤/矩阵分解做跨模型迁移，数学地基是稳的！**

#### 2. 图 2（热力图 + 柱状图）：证明“不能一套 Harness 通吃，也不能无脑全堆”
* **看左图（图 2a，红=这个模型特别吃这个补丁，蓝=加了反而拖后腿）**：
  * 盯住 `anomaly:H5`（高层封装工具）那一列，颜色直接裂成两半：三个 8B 强模型（`Qwen3-8B`、`Qwen3-8B-Int4`、`Llama-3.1-8B`）一片**深红（涨 +0.30 到 +0.43）**；而小/弱模型（`Qwen3-4B`、`3B`）一片**深蓝（没用甚至倒扣 -0.07）**——因为弱模型连封装好的高级工具都用不明白。
  * 再看 `budget` 任务：**Llama 全系**最吃 `H5`（宏观工具），**Qwen3-8B** 最吃 `H2`（防死循环护栏），**Qwen2.5-3B** 最吃 `H3`（分步计划）。
  * 👉 **人话翻译**：换一个模型，最优 Harness 真的会彻底翻转，甚至出现**正负号反转（负迁移）**。
* **看右图（图 2b，红柱=只挑 1 个最对口的单补丁 vs 紫柱=把 5 个补丁全堆上去）**：
  * 在 `Llama-3.1-8B`、`Qwen2.5-7B`、`Qwen3-8B`、`Llama-3.2-3B` 这 **4/7 个模型**上，**红柱全都明显高于紫柱**！（比如 `Llama-3.1-8B` 精准选单补丁是 `0.34`，把所有补丁全加上反而暴跌到 `0.21`！）
  * 👉 **人话翻译**：补丁之间会互相打架（比如既加长规则又加工具，把小模型注意力搞崩了），所以**“按模型个性化挑补丁”真的比“全套豪华配置一锅炖”强得多**！

#### 3. 图 3（散点图）：为什么“静态微探针”没过关？（最值钱的排雷发现）
* **怎么看图**：横轴是“两个模型在体检题上的差异”，纵轴是“它们在真实任务上对 Harness 偏好的差异”。如果画像有效，点应该排成**左下 → 右上**的上升直线。
* **实测结果**：两条虚线都是平的甚至略向下（没对齐）。
* **为什么会这样？**：
  * `Qwen3-8B`、`Qwen3-8B-Int4`、`Qwen2.5-7B` 在单轮静态体检题里**全都考了满分 1.0**（根本拉不开差距），但一扔进十几步的真实 Agent 闭环里，有的模型疯狂死循环，有的模型完美驾驭宏工具，表现天差地别。
* **人话翻译**：好比招工程师，靠 10 道简单笔试选择题大家都拿 100 分，根本看不出谁写大项目会写出死循环。**静态单轮问卷画不出真实的“多步 Agent 行为画像”！**

#### 4. 图 4（冷启动推荐柱状图）：真正的突破口在哪？
先把图里几个词翻译成人话：
* **`Global Popularity`（红柱，最难打的基线）**：根本不管新模型是谁，永远无脑推荐“历史平均涨分最多”的大众补丁；
* **`Oracle`（绿柱，理论天花板）**：开天眼选出这个新模型真正最强的补丁；
* **左图 LOMO**（把 1 个模型藏起来测，但训练集里还有它同家族兄弟） vs **右图 LOFO**（把整个家族比如所有 Llama 都藏起来测，**最真实的全新模型冷启动**）。

看 **右图 LOFO（全新模型家族冷启动）**：
* 无脑推大众补丁（红柱）只能涨 **`+0.076`**，离天花板（绿柱 **`+0.175`**）差了一倍多——说明**个性化迁移的油水非常大**；
* 用静态问卷（紫柱）只有 `+0.071`，没打赢红柱；
* **亮点在青绿柱 `Cross-Task MF`（`+0.093`）**：它不看静态问卷，而是**先观察新模型在另外 2 个真实任务上“加哪个补丁涨分多”，再用推荐系统的矩阵分解去猜它在第 3 个全新任务上该用哪个补丁**——哪怕目前只有 7 个模型，它已经**反超大众补丁 +22.4%**！

#### 三、所以这个结果对你的下一步意味着什么？

一句话总结：**大方向非常稳（真问题、真低秩、大空间），但技术路线要微调一下：**
* ❌ **放弃**：拿一套静态单轮小测试题给模型贴静态标签，试图 0-shot 盲猜 Harness（已经实证撞墙）。
* ✅ **转向（更正宗的推荐系统冷启动！）**：改成 **“交互式真题面试冷启动（Interactive Onboarding / Cross-Task Matrix Completion）”**——
  新模型来了，不用静态问卷，而是挑 **2–3 个最有区分度的真实多步微任务 + 关键补丁（Anchor Harnesses）** 跑一下，直接拿到它对补丁的真实涨跌反馈，再用低秩矩阵分解算出它的潜画像，瞬间迁移/预测它在其他所有新任务上的最优 Harness（或者作为自动搜索的热启动起点）。

现在看懂之后，你觉得这个调整后的方向符合你的预期吗？如果想往论文继续走，我们可以接着讨论下一步怎么把模型池扩宽、以及怎么设计这个“交互式冷启动面试”算法。

<a name="q10"></a>

## 10　12-11　Antigravity · Profile调研(1214)

**提问**

> ok我们进行一下汇总，我们现在预期的学术贡献是什么？然后如果要验证能否跑通的话还需要什么实验？

**回复**

基于刚才跑出来的真实排噪数据，我们可以把**预期学术贡献**和**接下来验证“能否彻底跑通”的实验清单**收拢成一份清晰的路线图：

#### 一、修正后的预期学术贡献（4 条，全部踩在实证地基上）

1. **实证发现（Empirical Insights — Motivation 的硬证据）**
   * 在排噪后的多模型 × 多任务 × 模块化 Harness 交互实验中，系统揭示 3 个关键规律：
     1. **跨模型负迁移与非单调叠加**：同一 Harness 补丁跨模型会出现正负号反转，盲目叠加全套补丁在过半模型上反而不如精准单补丁；
     2. **低秩适配规律**：剥离模型强弱与补丁热门度后，纯交互残差矩阵 $R$ 呈显著低秩性（Pilot 中 Rank-1 $p=0.001$、Rank-2 $p=0.011$），证明跨模型协同迁移在数学上可行；
     3. **静态画像失效（反直觉洞察）**：单轮合成微探针 / Base 失败统计无法预测多步闭环里的“补丁驾驭能力”，必须改用**交互式多步响应反馈**来建画像。
2. **问题范式（Formulation — Harness 解耦 + 冷启动协同迁移）**
   * 将跨模型 Harness 迁移形式化为 **“任务骨架共享继承 + 模型特异补丁协同冷启动推荐”**，区别于只迁纯文本的 *PromptBridge* 和单模型孤立教学的 *SAT*。
3. **核心方法（Algorithm — Interactive Onboarding + Bundle / Warm-Start）**
   * **交互式真题冷启动（借鉴 RecSys `fMF` / `PMF for AutoML`）**：基于历史交互矩阵的 SVD 杠杆度 / 信息增益，自动挑选 **2–4 个高区分度真实微闭环 Anchor `(Task, Patch)`** 给新模型“面试”，实时反推其低维潜画像 $\hat{u}_{m_{\text{new}}}$；
   * **防冲突组合推荐与热启动（Slate + Warm-Start）**：显式建模补丁间冲突/Trade-off，为未见任务零样本输出最优补丁组合（避免 `FullStack` 退化），并作为 Meta-Agent 搜索的温启动初始解，大幅压缩换模型重搜预算。
4. **开源资源（Benchmark Artifact，投 ACL 强加分）**
   * 发布一套跨家族、跨尺寸、跨任务的 **`Model × Task × Modular-Harness` 交互矩阵与轨迹诊断数据集**。

#### 二、要验证“能否彻底跑通”，还缺哪些实验？（分两阶段）

#### 阶段一：最小生死验证（先跑这两项，确认方法稳定打赢强基线，再 All-in 写论文）

1. **把矩阵做宽、做均衡（解决当前 $M=7$、$T=3$ 样本太少的问题）**
   * **模型侧（7 → 15–20 个均衡跨家族模型）**：目前 7 个模型里 Qwen 占了 5 个，导致 LOMO 下 `Global Popularity` 占了家族偏斜的便宜，且 4–6 个训练模型拟合低秩矩阵方差太大。
     * *低成本扩充方案*：本地 3090 开源模型 + 廉价 API 补齐 **Gemma、Mistral/Ministral、Llama、DeepSeek、GPT-4o-mini、Claude-Haiku、Gemini-Flash**（按每模型轻量实例算，API 总开销可控在几十美元内）。
   * **任务侧（3 → 6–8 个跨领域任务）**：目前只有 3 个任务，Cross-Task 观测列太少（只拿 2 个任务反推潜向量噪声大）。
     * *现成扩充方案*：直接启用已拉下来的 CMU/LOCA-Bench 纯 Python 任务（`woocommerce_stock_alert`、`expense_reconciliation`、`ab_testing`）+ 外部领域（`AppWorld` 或 `τ²-bench`），凑足 **6–8 任务 × 5 原子补丁 = 30–40 列**。
   * **过关红线（Go / No-Go）**：在 **15–20 模型 × 6–8 任务** 矩阵上，仅测 **2–4 个 Anchor Patch**，你的 **`Active Onboarding + Inductive MF`** 必须在 **LOMO 和 LOFO 两个设定下都稳定、显著打赢 `Global Popularity` 和 `Random Anchor + MF`**。

#### 阶段二：达到 ICML / ACL 录用标准的完整闭环实验（阶段一过关后展开）

2. **补丁组合推荐（Bundle / Slate Recommendation）验证**
   * 不只预测“单个最优补丁”，还要预测 **2–3 个补丁的组合收益与互斥冲突**，证明能系统性解决图 2b 中发现的“盲目全堆 `C2_full_stack` 反而掉点”问题。
3. **端到端热启动降本曲线（Budget–Accuracy Pareto Curve，最打动审稿人的主图）**
   * 接入 CMU 的 GEPA / Meta-Agent 自动优化循环，对比横轴预算（\$0 → \$20）下的 4 条曲线：
     1. `From-Scratch`（从 Base 从头搜）
     2. `Naive Direct Transfer`（直接拿源模型 Harness 开改）
     3. `Prompt-only Transfer`（对标 PromptBridge 思路）
     4. **`Ours (Profile-Guided Warm-Start)`**
   * 目标展示：用 **15%–25% 的预算** 追平甚至超越从头搜 20 轮的性能。
4. **核心消融（Ablation）**
   * Anchor 面试预算 $K = 1, 2, 3, 5, 8$ 的收敛曲线（主动选点 vs 随机选点）；
   * 解耦迁移（继承任务骨架 + 画像重配补丁）vs 整套直接迁移；
   * 潜空间秩 $r$ 与不同预测模型（Inductive MF / GNN / Dual-Tower）的稳健性对比。

**建议节奏**：目前最值得立刻推进的是 **阶段一（扩到 15+ 均衡模型 × 6+ 任务，验证 `Active Onboarding + MF` 稳定碾压 `Global Popularity`）**——只要这条过关红线一过，后面阶段二的组合推荐和热启动曲线几乎就是水到渠成，论文框架就彻底稳了。你想先看阶段一的具体模型/任务名单与成本估算吗？

[下一章 · 从历史热门到能力探针](04-motivation.md)
