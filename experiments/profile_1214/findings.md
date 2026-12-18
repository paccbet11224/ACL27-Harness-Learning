既有项目在远端 harness_pilot，工作站没有 nvidia-smi。

已取回 11244 行，CMU 有额外实例。旧 Random 对全部五个候选逐个测同一道题，并用历史平均打破平局。
离线阶段完成，旧 CMU 5 次两阶段实际只执行 4 次。重放改用绝对分数、平衡题序并给领先者补第 5 次。
模型价格仅按标准价估算。每轮 50k 输入、4k 输出，美元 0.14，按 7 元/美元约 0.98 元。官方说明见 https://developers.openai.com/api/docs/models/gpt-6.2-sol 。本地 Life-Harness 版本 4844bbb09e78e3d4c86eeb44309e6d61a31881fa，采用 evolution/agentbench_loop.py 的 baseline 接口。官方 release 的插件与冻结原生入口的 baseline 哈希一致。
敏感性分析见 sensitivity.log。历史和目标测试题分离时，CMU top-3 比全五少 0.18 pp；剔除受影响的目标切片后差 0.29 pp。
严格双重留出见 audit.log。原题序 DB CAP 重放 45.192%，但随机顺序及留出测试题后降至 44.125%，Pop 达 44.442%。CMU CAP 比 Pop 高 3.35 pp，相对随机锚点没有稳定增益。
0 号卡不再参与本轮。服务由 localhost 端口提供。
ALFWorld 的 960 条原始轨迹三个文件的 SHA256 已在 GPU 服务器与本地逐一比对，完全一致。H4 在三个模型上均有大幅作用，8B 开启 H4 后全部配置逐题成败相同。共享 1010 是事后选择的参考。
三轮禁止重复的约束下，Scratch 最终 76.17%，CAP 最终 76.00%。最值得强调的是更高的起点，早停值得研究。
