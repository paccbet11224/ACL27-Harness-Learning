# Harness 研究会话

[项目首页](../../README.md) · [交接手册](../HANDOFF.md) · [研究任务树](../../experiments/task_plan.md) · [组会汇报](../harness_transfer.html)

2026 年 12 月 10 日至 18 日，4 个会话，166 组问答，分为 13 章。想了解研究为什么停在 A1，先读下面三个问题。查原始讨论时按章节查阅，章首有问题跳转和实验报告。

| 接手时最重要的问题 | 当时的讨论 | 当前证据 |
|---|---|---|
| 换模型后值得重新选配吗？ | [个性化收益](12-oracle.md#q1) · [为什么任务比例会改变结论](12-oracle.md#q3) · [42 组比较](12-oracle.md#q11) | [四模型、八配置的确认实验](../../experiments/environment_1215/oracle_1216/RESULTS.md)支持六类 SQL 题等权时按模型选配。按题源比例重加权后优势消失。 |
| 行为相似的模型需要相同的组件吗？ | [画像怎么构造](13-profile.md#q5) · [历史偏好是否稳定](13-profile.md#q12) | [同为 48 局](../../experiments/environment_1215/profile_1217/REPORT.md)，画像推荐 60.33%，直接试配 63.42%。 |
| 旧模型可以帮新模型少做评估吗？ | [为什么转向选题](14-selection.md#q2) · [选题实验](14-selection.md#q3) · [为什么选对更多却不涨分](15-slides.md#q19) | [A1 二选一](../../experiments/environment_1215/a1_1217/REPORT.md)的历史选题与分层随机差 0.007 个百分点，节省预算的假设尚未得到支持。 |

## 章节索引

| 章节 | 会话来源 | 问答 |
|---|---|---:|
| [01　研究假设与初筛](03-pilot.md) | Antigravity · Profile调研(1214) | 10 |
| [02　从历史热门到能力探针](04-motivation.md) | Antigravity · Profile Motivation(1213) | 11 |
| [03　探针、先验与离线验证](05-design.md) | Antigravity · Profile调研(1214) | 6 |
| [04　DBBench 组件与迁移基线](06-dbbench.md) | Antigravity · Profile调研(1214) | 16 |
| [05　独立讨论映射假设与反转机制](07-critic.md) | Codex · Profile Critic(1216) | 4 |
| [06　论文定位与热启动](08-warm-start.md) | Codex · Profile Actor2(1218) | 13 |
| [07　模型能力还是接口差异](09-interface.md) | Codex · Profile Actor2(1218) | 22 |
| [08　拆分组件与验证等效性](10-components.md) | Codex · Profile Actor2(1218) | 15 |
| [09　反转机制与确认方案](11-reversals.md) | Codex · Profile Actor2(1218) | 7 |
| [10　Oracle Gap、任务分布与反转结果](12-oracle.md) | Codex · Profile Actor2(1218) | 22 |
| [11　模型画像能预测偏好吗](13-profile.md) | Codex · Profile Actor2(1218) | 12 |
| [12　研究任务树与 A1 选题迁移](14-selection.md) | Codex · Profile Actor2(1218) | 8 |
| [13　汇报结构与逐页答疑](15-slides.md) | Codex · Profile Actor2(1218) | 20 |

## 阅读说明

- 各章按主题分组，章内按北京时间排列。标题括号中的数字沿用原会话名。两个 Codex 分支的共同开头只收录一次。
- 这是便于交接的问答节选。删除了闲聊、重复催询、运维细节、凭据和私有路径。少量被中断的追问与接续回复合并，个别提问按上下文缩写。未包含工具日志、附件原件或应用内部记录，不能导入应用恢复原会话。
- 每章的“交接注”为整理时补充。回复保留当时对可行性、成本、文献和实验结果的判断，可能与后面的验证不同。文献未在本次归档中逐篇复核。涉及数字时优先使用[汇报与实验对照](../../README.md)和对应阶段的复算报告。
