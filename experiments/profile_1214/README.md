# 跨模型 Harness 适配实验 · 2026-12-14

## 数据与复现

本目录保留了原始逐题结果、分析程序和本轮新增 ALFWorld 轨迹。脚本从本目录运行。离线环境使用 Python 3.12、NumPy、pandas、SciPy、Matplotlib。成本检查另需 tiktoken 的 o200k_base 词表。以下命令均不调用付费推理。

```bash
export OPENBLAS_NUM_THREADS=1
python replay.py >replay.log
python routing.py >routing.log
python sensitivity.py >sensitivity.log
python audit.py >audit.log
python warmstart.py test
python price.py >cost.json
python grid_warm.py >grid_warm.log
```

- [replay.py](replay.py) 从 [raw](raw) 导入原始引擎，按原作者的底座家族划分留一验证。DBBench 12 个模型 × 16 配置 × 40 题，50 个按题型分层的 20/20 划分。CMU 先从 3,564 行中过滤额外配置和非共同实例，保留 14 个模型 × 6 任务 × 6 配置 × 6 题，每任务穷举 20 个 3/3 划分。CMU 指标为 progress_score 相对 H0 的增益，H0 仅用于报告，选择器看到候选的绝对得分。历史模型可见同题，目标模型不可见测试结果。DB 采用四开关先验，CMU 无开关分解，采用收缩协方差。两者都按历史提示 token 估计探测成本。
- [结果](replay.json) 中 pop 是各任务历史均值最高的配置。oracle 同时用测试题选择和打分，因此只是乐观参照。half 将所有候选在开发半上排序，再到测试半评分。fullgap 是所有题上事后最优相对 Pop 的差值。recovery 为 (CAP − Pop) / (Oracle − Pop)，负值代表损失。各模型、任务和底座见 by_model.csv、by_task.csv、by_family.csv。
- 原两阶段例程对 B=5 的第二阶段做整数除法，实测只花 4 次。当前重放把剩余一次用于确认领先且仍有可用题目的候选。原始 CMU 报告的完整生成路径与保存脚本并不一致，不能直接据此断定原表数值实际花费。DB 在开发半随机打乱题序，CMU 轮转三种首题。旧 OnTask Random 的真实含义是五个补丁均在同一题上试一次，并以历史排名打破平局。legacy_screen 复现其旧题序。screen 按历史排名选前 B 个、在同一题上试一遍。random 不用先验，均匀抽 B 个候选并在并列者中均匀打破平局。randcap 保留后验与确认步骤，只随机化首轮锚点。
- [audit.py](audit.py) 是更严格的主对照。历史模型也仅用开发题，外层留出底座家族。CMU 遍历全部六种题序，每个划分两遍，DB 对每个划分打乱 12 次。每行是同模型同任务同划分上的均值。random 指随机锚点加相同后验，independent 指对角偏好先验，top3 只试前三名。stored_order 是原题序、历史全题的对照，不能与其它列混用。成对区间按模型均值 bootstrap 20,000 次，不将划分当作独立样本。模型可能共享底座，区间仅供描述。
- [routing.py](routing.py) 对一题筛选做留一题验证，其余全部题评分。gate 用历史底座间交叉验证估计有无筛选收益。另列排除两个问题模型、按任务排除有 API 错误模型的敏感性分析。[sensitivity.py](sensitivity.py) 限制历史模型可见题目，并剔除探测题或测试题包含 API 错误的目标样本。不同分析的划分和分母不同。
- [grid_warm.py](grid_warm.py) 用离线矩阵模拟有限搜索。每轮在 3 个新开发题上比较当前配置与 4 个单比特邻居，只接受严格提升。两轮的 6 题与前 3 道探测题互斥。Direct 在每个留出模型上对所有可用来源的单模型最优配置分别评估后取均值。按模型等权汇总。此处没有生成新代码，也不能用来断言生成式 RSI 加速。

## ALFWorld 工程

来源为 [Life-Harness](https://github.com/Tianshi-Xu/Life-Harness/tree/4844bbb09e78e3d4c86eeb44309e6d61a31881fa)，保留相关源码子集和许可于 [vendor](vendor)。评估入口增加了 H2 关闭时恢复原始 action 解析的开关，删除与本轮 vLLM 设置不一致的强制 parallel_tool_calls 参数。原仓库未修改。

远端实验目录为 ~/harness_pilot/profile1214。使用已解压的 AgentBench/data/alfworld 和原版 src、configs、scripts/native。环境为 Python 3.12、alfworld 0.4.2、textworld[pddl] 1.7.0、agentrl-worker 0.4.0。用官方 smoke_alfworld.py 检查六类游戏。模型由本地 vLLM 提供，仅绑定回环地址，温度 0、seed 1214、单次上限 192 token、每题最多 50 步，Qwen3 关闭思考。模型为 Qwen2.5-3B-Instruct、Qwen3-8B 和 Qwen3-14B-AWQ。[alf.py](alf.py) 调用原生任务与 FourHookSession，替换通信层。20 题从 new_std 固定分层抽取，加热和冷却各 4 题，其余各 3 题。该子集用于探索，后续确认性试验需换未用题。四个二进制位依次为 H2、H3、H4、H5。

serve.sh（本地留档） 和 launch.sh（本地留档） 为这台双卡服务器的专用脚本。单模型文件支持按配置和题号续跑，重跑须核对模型和协议。热启动使用原生 AgentBench 的 baseline 参数，四位编码由 [warmstart.py](warmstart.py) 生成。空配置使用公开的无操作协议，其他配置启用发布版中对应的钩子。smoke.sh（本地留档） 只验证原生 TRAIN 题 157 的两种初始化。[price.py](price.py) 检查真实轨迹、输入体量及估价。上游默认提案器使用独立 CLI，不能据此推断已连通付费模型。未授权时不运行付费提案。

## 本地模型热启动验证

```bash
export OPENBLAS_NUM_THREADS=1
python local_test.py
python local_loop.py
python alf_controls.py >alf_controls.log
python charts.py
```

默认使用 proposal_cache（本地留档） 里的回复，可离线重算。执行新的模型推理时需要显式使用 local_loop.py --local，只连接本地 127.0.0.1:18615 的 Qwen3-14B-AWQ。生成温度为 0，最多 10 个输出 token，关闭思考。原有 14B 首批 10 个完整游戏来自 0 号卡，因热降频其余 310 个迁移至 1 号卡。8B 初次完成 5 个后减小并发，从第 6 个续跑。未使用付费推理。

[alf_controls.py](alf_controls.py) 和 [local_loop.py](local_loop.py) 用底座家族和题目双重留出。每次按任务类型分出 10 道开发题和 10 道测试题，100 对互补划分。3B 的历史数据来自 8B 和 14B，8B 和 14B 共享 Qwen3 底座，历史数据仅来自 3B。CAP、独立先验、随机锚点均为 8 次探测。随机锚点每个划分做 12 次重复。Top3、Screen 各在第一题对前 3 或 8 个候选打分。Pop 按编码升序打破并列，另列均匀随机、反序和最低历史提示 token 成本。固定 1010 用过全体结果，只能做事后参照。

受限热启动取上述前 10 对互补划分，3 个模型 × 20 个划分 × 5 种起点，共 300 条优化轨迹。每轮优化器收到当前四位配置、7 道开发题的任务类别、成功与否、步数、工具调用次数、最后三个动作、各钩子干预次数及先前尝试。前 3 道开发题仅供 CAP 探测，7 道评价题与这 3 题互斥。提案只能切换一位，要求在同一批 7 道题严格提高成功数才接受。无效或重复提案消耗提案轮次，但不重复计算 Solver 评估。Direct 从可用来源逐对轮换，采用来源模型在开发题上最优的配置。Pop 按可用来源的平均分选取。Scratch 全关，Full 全开。相同提示共用模型回复。历史开发结果和每次提案对应的评分均来自固定的 960 条缓存，额外只计算提案推理。episodes 是等价目标任务评估次数，含初始 7 次评价和 CAP 的 8 次探测。solver_tokens 仅为输入，local_tokens 包括提案输入和输出。每个起点单独记账，缓存共享不抵扣。这里不训练模型，也没有让模型生成或执行新代码。

[price.py](price.py) 的参考价格为每百万输入/输出 token [GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) 2/10 美元、[GPT-5.6 Sol](https://developers.openai.com/api/docs/models/gpt-5.6-sol) 5/30 美元。假设每次单轮提案用 50,000 输入和 4,000 输出，汇率按 7 估算。未计算中转倍率、缓存、多次工具调用或重试。渠道未返回实际价格。

第一轮运行发现本地提案器会重复选择已测候选，于是增加了去重敏感性试验。执行 `python local_loop.py --mask` 从 masked_proposal_cache 重放。生成时对 Qwen tokenizer 的 17 至 20 号 token 施加允许列表，只能输出对应未尝试邻居的一个数字。每个起点固定评估三种新配置，合计 28 次 Solver 评价，CAP 加上 8 次探测共 36 次。两组均保存，不从中择优。由于配置由提案决定，即使评估次数相同，Solver token 开销也不一定相同。

执行 `bash verify_cache.sh` 核对两组回放是否逐字节复现，执行 `python warm_analysis.py` 比较相同预算的最后一个可用配置。模型供应端只对本地回环地址开放，临时服务已停止。原工作站自带的 8B 保留，远端本轮临时下载的 3B、14B 权重分片已释放。离线验证无需权重。新推理须恢复对应的 Qwen/Qwen2.5-3B-Instruct 和 Qwen/Qwen3-14B-AWQ 权重。
