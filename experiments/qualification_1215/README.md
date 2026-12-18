# 跨模型组件收益验收 · 2026-12-15

本目录独立于两个 1214 面板。历史诊断与本轮新推理分开。冻结规则见 [protocol.md](protocol.md)。没有调用外部推理服务或训练 CAP。当前工程只评估固定配置，尚未训练模型到配置的映射。

## 组件与组合

[design.py](design.py) 的十位字符串从左至右如下，各位可独立关闭。默认保留最近6步，显示最新观测、任务及可选动作。没有任何开关直接替模型执行动作。

| 位 | 名称 | 条件和操作 |
|---|---|---|
| 1 | short | 超过两步后将近期窗口缩至两步，可调 window |
| 2 | ledger | 附最近16次操作清单 |
| 3 | recall | 从当前窗口前取回一条观测 |
| 4 | loop | 连续两次相同动作后提示换动作，可调 repeat |
| 5 | goal | 当前观测后再展示目标 |
| 6 | budget | 显示剩余轮次 |
| 7 | subgoal | 提醒先识别未完成的子目标，无额外模型调用 |
| 8 | recovery | 上一步无变化或报错时提示纠错 |
| 9 | advice | 用可见信息生成一条候选动作或操作建议 |
| 10 | contract | 解释工具或环境规则 |

原 H4 中监控、进度提示、预算和动作建议现在分别可控。该实现是功能重构，未完整移植原 H4 的世界模型或强制完成逻辑。每项的触发代表提示实际注入或窗口规则生效，不保证模型采纳。short 和 recall 共享窗口长度，交互正是比较对象之一。子目标与反思目前是单次推理中的指令。建议规则带环境知识，无模型身份分支。零背景、全开、随机背景 1010001110 以及两组逐位翻转共 23 个配置。样本同题配对，背景差值反映与其余位的联合交互。

## 接口与边界

- [AgentSpec](https://github.com/chenjix/AgentSpec/tree/f558379e4ef1b39d39bff46e34cd3923e468c550) 的 MiniGrid babyai_scene_description 及常量抽取至 scene.py，保留 MIT 许可。复用模块分层思想和观测，不依赖其整套 LLM 调度代码。MiniGrid 3.0.0 与 Gymnasium 1.1.1，4类布局，局部视野和朝向，最多24步，相同观测出现四次后再次进入该观测判停。局部观测可能重名，不能视为真实状态。任务奖励为正算通过。
- [Life-Harness](https://github.com/Tianshi-Xu/Life-Harness/tree/4844bbb09e78e3d4c86eeb44309e6d61a31881fa) 任务代码沿用 1214 的快照。ALFWorld new_std 使用 TextWorld 实际环境、可选命令、原 won 评分、50步与重复判停。DBBench 使用独立临时 MySQL 8，沿用原任务答案比较和更新题的表哈希，统一提供表结构，最多6轮。基线同样提供结构。与旧实验输出协议不同，不横向比较绝对分。
- MiniGrid 和 ALF 用字母约束解码，DB 用 SQL 或 FINAL，记录解析率。格式可靠性由各组统一的调用协议保障，不能将高解析率归结为模型能力。全部轨迹可查看 prompt、原始输出、实际动作、触发、反馈、token 与状态。未把测试答案、专家路径或环境内部进度提供给模型。
- 采用 6 款模型和 4 个家族，Qwen3-8B 从原始权重转换。llama.cpp b6100 Q4_K_M，温度0，seed 1215，Qwen3 增加 /no_think。CPU、CUDA 可选，每模型锁定后端。缓存命中按逻辑 token 成本计。不同环境的调用数、生成长度不适合直接比较。

## 复核

本机可在本目录运行 python3 test_design.py 和 python3 test_flow.py。后者仅用临时目录的人工正、负对照检查统计程序，任何输出都不计入实验结果。python3 history.py 和 python3 historical_validation.py 需同级 profile_1214 和 pilot_1214，依赖 numpy、pandas。旧数据重复划分结果为描述性统计。

远程执行目录为 ~/harness_pilot/qualification1215。沿用同级 profile1214、pilot1214、external_audit/DBBench、results_dbbench 的已有数据及 Python 环境，py 为入口。模型不打包。依赖 ModelScope 权重、csl_q8b:latest、MySQL 8 镜像、本地 llama.cpp b6100 源码放在 llama、CMake 3.31.6 在 builddeps。build.sh 和 build_cuda.sh 编译，convert.sh 转换单个模型。题号已保存在三个 JSON 文件中，samples.py 可按相同环境重建。campaign.sh 控制顺序、隔离服务和清理，阶段完成后 stages/*.ok 标记，重复运行跳过已完成键。不得把不同设置混到同一 out 目录。

阶段输出依次为 screen.csv、active.json，effects.csv、interactions.csv、development.csv、blind.json，最后是 summary.csv、by_model.csv、cells.csv 和逐条记录。完整轨迹文件名由环境、模型和 split 组成，每行单独 gzip 压缩。可用 python3 records.py 审计，之后依次运行 python3 qualify.py screen、freeze、evaluate（每次带上脚本名），已有冻结文件若发生改变将拒绝覆盖。收益均为百分点。汇总仅针对所测模型，跨题配对区间没有把模型视为独立抽样单位。

首次进入本次执行时已启动首批任务。运行中的阶段日志见 sync.log，首批固定数据摘要见 first.md，历史复核见 report.md。若后台进程正常完成，本地 sync.sh 将取回结果并生成 results.md 和上一级的 qualification_1215_results.zip。完成标记为远程 stages/done。若主机重启，需核查日志后在远程同目录重新运行 bash campaign.sh。cpu.sh 和 cuda.sh 构成实际推理路径。serve.sh 仅是显存不足时已放弃使用的 vLLM 测试入口。

DB 接口 v1 的首个模型 40 条开发数据在 db_v1，修订后重跑，两批均可由 db_check.py 复核。dbadapter.py 和 normalize.py 为 v2。重放时对首个模型的 DB 临时使用同一权重的第二个 CPU 服务，避开 ALF 单字母生成与长 SQL 请求互相阻塞。之后的模型均按环境顺序执行。
