# 1214 工程预实验

本目录包含本轮独立的 4 模型、3 环境、8 配置筛选。以 report.md 为结论入口，protocol.md 给出分析口径。保留原始模型输出，未保留完整环境逐轮观测。out 中 smoke 文件是接入检查，native 和 native_db 是补做的配对对照。其余 12 个文件构成主面板。只按成功返回环境评分的唯一键计数，模型格式失败、无效动作、达到步数上限均保留。

## 离线复核

在本目录用带 numpy、pandas、scipy、matplotlib 的 Python 运行以下命令。无需模型、API、MySQL 和远程服务器。

```bash
python3 test_analysis.py
python3 analyze.py
python3 controls.py
python3 robustness.py
python3 provenance.py
python3 chart.py
```

同级存在旧的 profile_1214 目录时，provenance.py 额外检查 DB、ALF 题号与旧面板的交集。表格 arm、best 等字段为位串，读取时显式保留字符串。summary.csv 中 matched 是按题型配平，category 是整类划分，ALF 整类划分仅有 6 个方向。score 是主指标。ScienceWorld 的 peak 与 completion 是敏感性分析。own、pool、other 分别采用本模型开发集、四模型开发集合并、排除本模型家族后开发集合并的平均分选配置。相同最高分均匀打破平局。p10 和 p90 是所有开发集划分下 own 减 pool 的经验分位数。rho 是两半配置排名 Spearman 的可定义项均值。若任一侧为常量则标缺失，同时报告可定义比例。interaction_corr 为两半剔除模型与配置主效应后残差的整体归一化内积。interaction_cv_product 是两半残差乘积的均值，单位为分数平方。负数代表本次未测到可重复信号。

## 重新推理

适配已有 GPU 工作区 ~/harness_pilot。pilot1214 目录包含本目录脚本和 out。兄弟目录 profile1214 提供原 ALFWorld 环境、完整游戏、.fallback 及旧的 alf_Qwen3-8B.jsonl，external_audit/DBBench 提供 standard.jsonl 和 MySQL 任务，results_dbbench/db_Qwen3-8B.jsonl 用于排除旧题。vendor 保存本次所用环境源码和配置快照，未附带模型和外部数据集。复跑需独立空 out 目录，原输出存在时会按已完成键跳过。使用本机现有 Docker 镜像 csl_q8b:latest，vLLM 0.9.2，RTX 3090，MySQL 8.0.46，依赖版本见 findings.md，权重和原始样本列表的 SHA256 见 weights.sha256。

- fetch.py 从 ModelScope 拉取 3 个模型，另一个沿用已有 Qwen3-8B。serve.sh 将服务限定在回环地址。mysql.sh 使用临时密码和 tmpfs 创建专用的全新数据库容器。模型生成的 SQL 只在该测试实例里执行。
- run.sh 接收 GPU 号、模型名、任务名，以及可选的 smoke。alf 和 db 使用 .fallback 的 Python 3.12，dbdeps 额外包含 mysql-connector-python，sci 使用 .science 下的 ScienceWorld 1.2.3 和 Java 8。先运行 mysql.sh，再运行 serve.sh 1 模型名，随后运行 run.sh 1 模型名 alf、db、sci。完成后停止本实验的模型容器，切换模型。最后停止本实验的数据库容器并移除临时密码。不要与已有实验重名。
- 主面板温度 0，seed 1214，Qwen3 关闭思考。统一单用户消息和单行文本，ALF 与 ScienceWorld 上限 32 个生成 token，DB 上限 160。上下文 12,288 token，超长截左侧。ALF 保留 50 步和环境重复判停。DB 保留 15 轮，命令解析见 db.py。ALF 和 DB 使用已有 Life-Harness 的 H2–H5 模块。
- ScienceWorld 用官方 easy 简化环境和 test 变体，限定 20 步。第 4 步起同一非等待动作连续出现 3 次提前结束。记录带负分的终局分、峰值、是否达到 100 分。H2 在同动词下修正接近有效动作的拼写，H3 添加命令示例，H4 添加步数、已访问房间和重复提醒，H5 提供通用步骤建议。这四个模块是本次实现的对应机制。提示中不使用金标准路径、目标进度或分数。
- 新增原生接口对照使用结构化对话和工具，单轮上限 192 token。脚本为 native.py 和 native_db.py。原生 ALF 只测 Llama。DB 测 Qwen3 和 Llama，每类取主面板抽中的第一题。补测只能检验接口整体差异，无法单独归因解析器、消息结构或输出长度。
- 采用并发推理和按键续跑，不保证重新生成时逐 token 一致。时长包含等待与降温，不能直接当作独立推理时延。汇总 token 只计入落盘的正式轨迹，未完成的请求和接入检查另计。没有使用付费 API。
Llama 原生工具历史会去掉空调用字段、多调用拆开序列化，保留原始模型输出。避免继续出现严格单调用模板错误。
