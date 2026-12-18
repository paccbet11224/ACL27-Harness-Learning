# Harness 跨模型迁移实验

**换一个语言模型，能否借助历史模型的实验数据，少试几次就选出合适的 Harness？**

[16 页组会汇报](docs/harness_transfer.html) · [研究任务树](experiments/task_plan.md) · [研究会话](docs/sessions/README.md) · [交接与运行说明](docs/HANDOFF.md) · [数值快照](results/metrics.json)

汇报可在克隆后直接用浏览器打开，按左右键翻页。想先看证据，建议从第 9、12、15 页读起。

**目前能证明的部分**　模型之间确实有配置偏好差异。在四个模型、八套配置、六类 SQL 题等权的条件下，开发集按模型选配比共用一套高 **3.82 个百分点**。按题源比例重加权后差值变为 **−0.86 个百分点**。当前画像推荐和历史选题均未稳定超过同预算的简单试跑。研究任务树停在 A1，尚无证据支持进一步放大实验规模。

![主要结果对照](results/overview.png)

## 从已有数据复算

在 Linux、Python 3.12 下执行。安装依赖后可以离线运行，无需 GPU、数据库或 API 密钥。

```bash
git clone --branch dev1 --single-branch git@github.com:Rath-Team/ACL27-Harness-Learning.git
cd ACL27-Harness-Learning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py --full
```

看到 `PASS: 26 checks` 即表示主要指标与[预期值](results/expected.json)一致。新生成的图、表和日志都在 `build/`。先看 `metrics.json`、`overview.png`、`panels.png` 和 `oracle.html`。

- 去掉 `--full` 可快速复算。矩阵分解读取已有拟合结果，跳过公开面板分析和交互图生成。
- 使用 `--verify-only` 只检查[输入文件摘要](inputs.sha256)。完整模式会重新拟合矩阵分解，热启动仍使用保存的优化器回复。所有模式都不发起模型推理。

## 汇报与实验对照

| 页码 | 实验与入口 | 如何读结果 |
|---|---|---|
| 4–6 | [早期 CMU 和 DBBench 面板](experiments/profile_1214/raw) · [热图](results/panels.png) | CMU 的 30 个任务与补丁组合中，25 个在不同模型上同时出现超过 2 点的正负增益。DBBench 的 12 个模型中，9 个的最佳子配置胜过全开。均为样本内观察。 |
| 7–8 | [单开关反转](experiments/environment_1215/oracle_1216/h3/holdout_edges.csv) | 42 组比较中开发集出现 19 组反转，12 组在新表保持方向，3 组三轮都保持，Holm 校正后 0 组显著。 |
| 9 | [Oracle Gap 和配对验证](experiments/environment_1215/oracle_1216/RESULTS.md) | 96 题事后个性化上限与最佳共享差 5.82 点。480 题按开发集选配的实际差值为 +3.82 点，95% 区间 [1.82, 5.80]。 |
| 10 | [ALFWorld 热启动](experiments/profile_1214/report.md) | 画像初始化用了 8 局探针和 7 局初评，得分 78.17%。历史热门配置仅初评 7 局就有 75.83%。这是固定候选池上的回放。 |
| 11、14 | [跨任务矩阵分解](experiments/profile_1214/raw/engine/analyze_phase1.py) · [SVD 拆半验证](scripts/reproduce.py) | 留出模型家族时，矩阵分解相对基础配置增益 7.62 点，历史热门增益 8.24 点。前三维在样本内解释 65.14% 的残差，跨题预测仅解释 14.36%。 |
| 12–13 | [画像推荐](experiments/environment_1215/profile_1217/REPORT.md) | 留一模型，48 局探针得到的画像推荐为 60.33%，同样 48 局直接试配为 63.42%。 |
| 15 | [历史选题 A1](experiments/environment_1215/a1_1217/REPORT.md) | 每次在两套配置间选择，历史选题 61.00%，分层随机 60.99%，未取整的差为 +0.007 点。 |

**注意口径**　第 9 页比较开发集选出的共享配置，允许使用四个模型的开发成绩。第 12 页轮流留出一个新模型，历史热门只看另外三个。第 15 页只做二选一。三项的候选范围、可见数据和预算不同。画像与选题实验复用了研究者已查看的测试面板，属于探索性回测。

## 接手入口

- 想更换推荐算法，从 [predict.py](experiments/environment_1215/profile_1217/predict.py) 和 [score.py](experiments/environment_1215/profile_1217/score.py) 开始。想更换选题策略，先看 [select_pairs.py](experiments/environment_1215/a1_1217/select_pairs.py)。
- 想重新采集轨迹、查看工程修复、早期预实验和第三方依赖，参阅[交接说明](docs/HANDOFF.md)。历史笔记保留了当时的方案和失败记录，当前结果以本页和对应实验报告为准。
