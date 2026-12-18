# 实验交接

先按[首页](../README.md)跑通离线复算。只改推荐或选题策略时，用仓库里的逐题表即可。采集新轨迹才需要模型服务和数据库。

要追溯实验设计和方向调整，可以从[研究会话索引](sessions/README.md)查找 Antigravity 和 Codex 的相关问答。

## 先找到数据

下表路径相对 [experiments/](../experiments)。目录中的日期代表实验阶段。同名缩写在不同阶段可能有不同含义。

| 目录 | 数据与用途 | 复算范围 |
|---|---|---|
| [profile_1214](../experiments/profile_1214) | `raw/results` 为 CMU，复算取 3,024 条完整交叉记录。`raw/results_dbbench` 为 12 模型 × 16 配置 × 40 题。另有 CAP、筛选、迁移基线和 ALFWorld 热启动。 | 主面板、SVD、热启动均可回放。`--full` 重拟合跨任务矩阵分解，图在 `build/mf/`。 |
| [pilot_1214](../experiments/pilot_1214/report.md) | ALFWorld、DBBench、ScienceWorld，1,920 局主实验和 80 局接口对照。 | `--full` 复算并逐表检查 8 份 CSV。非空输出用哈希保留相等关系，工具调用只留数量。不可据此分析回复语义。 |
| [qualification_1215](../experiments/qualification_1215/report.md) 与 [environment_1215](../experiments/environment_1215) | MiniGrid、ALFWorld、DBBench 资格检查，参考实现、动作接口、组件拆分、状态更新修复及阶段 7–8。 | 代码和工程证据归档。旧接口结果不能直接拼入后来的 SQL 面板。 |
| [reversal_1216](../experiments/reversal_1216/mechanisms.md) 与 [oracle_1216](../experiments/environment_1215/oracle_1216/RESULTS.md) | 单开关反转、个性化空间、按题型重加权。另有[公开榜单分析](../experiments/environment_1215/oracle_1216/public/REPORT.md)。 | 从逐题得分复算主结果。公开面板的 `panel.npz` 在完整模式下单独评估。 |
| [profile_1217](../experiments/environment_1215/profile_1217/REPORT.md) | 固定配置探测。`features.csv` 为已提取的开发集行为，`predict.py` 作留一模型预测，`score.py` 读确认集计分。 | 从特征表开始。完整的原始对话不在库内。 |
| [a1_1217](../experiments/environment_1215/a1_1217/REPORT.md) | 历史模型挑选有区分度的题，目标模型用 12 局比较一对配置。`pairs.csv` 为逐对结果。 | 从开发集重新选题，独立计分并检查全 28 对和历史前四。 |
| [ae_filter_pilot](../experiments/ae_filter_pilot) | 早期注意力熵试验，见[预实验报告](research/AE_filter_pilot_results_2026-11-26.md)。 | 单独归档，依赖外部模型、任务数据和评分环境。 |

[早期报告与原图](history)和[调研笔记](research)用于追溯思路。旧笔记中的机器路径、压缩包、校验值或命令只对应当时工作区。标为“本地留档”的材料未随仓库发布。当前复算入口是 [scripts/reproduce.py](../scripts/reproduce.py)。

## 解读和修改主实验

- **SQL 输入** 位于 [oracle_1216/h3](../experiments/environment_1215/oracle_1216/h3)。`dev.csv` 含 48 题 × 4 模型 × 8 配置。`confirm1.csv` 至 `confirm3.csv` 每轮包含 96 题全交叉，`*_all.csv` 在此基础上增加 384 题的锁定对比，不能把两套 CSV 相加。每轮 5,376 局。三轮重复的是同一批题，抽样单位为页面。
- **配置编码** 读取 CSV 请使用 `dtype={"mask": str}`。三位依次控制 H3 的工具描述、系统说明、用户问题中的表结构提示。固定关闭 H2、开启 H4 和 H5，采用六套三位组合。另两套参考配置 R1110、R1111 的四位依次对应 H2–H5。[实现](../experiments/environment_1215/oracle_1216/h3/switch.py)与[确认方案](../experiments/environment_1215/oracle_1216/h3/confirmation.md)给出全部约束。
- **热启动** 用保存的 3 模型 × 16 配置 × 20 任务 ALFWorld 成绩和优化器回复，回放至多三次单开关提案。横轴计入探测及开发评估局数，不代表耗时或美元。不能据此推断开放式代码优化会加速。
- **新方法** 优先复用留一模型、相同试跑次数和相同平局规则。把新输出写到独立目录，保留当前数值快照。若改变探针或调参，应另留新题做最终确认。只有有意更新基准时才运行 `python scripts/manifest.py` 并审核摘要差异。

## 可选流程 · 重新采集 SQL 轨迹

以下命令针对原四模型的锁定方案。没有包含权重、数据库、整套题库、原始提示词轨迹或任何服务凭据。请使用专用、可丢弃的本地 MySQL 8 实例。每局会创建、执行 SQL 并清理数据库，不能连接生产库。

1. 在仓库根目录激活 Python 3.12 环境，安装 `python -m pip install -r requirements-sql.txt`。从 [WikiSQL](https://github.com/salesforce/WikiSQL) 解压数据，定位同时含 dev/test 的 `.db`、`.jsonl`、`.tables.jsonl` 的 data 目录。

```bash
python scripts/prepare_sql.py /path/to/WikiSQL/data
```

脚本按冻结的题号重建 48 道开发题和 480 道确认题，验证两份 SHA-256 后写到 `build/live/`。如该目录已存在，先把上一轮结果另存。仓库里的同名 JSONL 仅含索引和元数据。

2. 在本机启动兼容 OpenAI 工具调用的模型服务。历史运行使用 GGUF Q4_K_M、每路 12,288 上下文、关闭自动移窗、Qwen3 关闭思考。参考 [serve.sh](../experiments/environment_1215/oracle_1216/gpu/serve.sh) 和 [GPU 记录](../experiments/environment_1215/oracle_1216/h3/gpu.md)。它是原实验的 Bash 启动样例，需要自行准备兼容的 llama-server、容器运行时、GPU 和权重。更换模板或后端后应重新测接口。

| MODEL_ID | 服务 /v1/models 返回的模型名 |
|---|---|
| 0 | Qwen2.5-3B-Instruct |
| 1 | Qwen3-4B |
| 3 | Qwen3-8B |
| 4 | Hermes-3-Llama-3.1-8B |

3. 示例端口按本机服务调整。先单独跑每类一道题，检查工具调用、错误和超限。密码只进入当前终端环境。

```bash
cd build/live/environment_1215/oracle_1216/h3
export DBPORT=13306 LOCAL_PORT=8080 PARALLEL=2
read -rsp 'MySQL password ' MYSQL_ROOT_PASSWORD && echo
export MYSQL_ROOT_PASSWORD
MODEL_ID=1
ENGINE=pilot REFERENCE='' python expanded.py "$MODEL_ID" pilot
```

4. 每次切换到与 MODEL_ID 对应的服务，分别运行下面一段。每个模型执行一次。此流程复用原始[选配记录](../experiments/environment_1215/oracle_1216/h3/choices.json)，新增模型或重做选配应另建方案，不能沿用硬编码的配对列表。

```bash
export ENGINE=msq4cuda
(
  set -e
  for ref in '' R1110 R1111; do
    REFERENCE="$ref" python expanded.py "$MODEL_ID" dev
    for rep in 1 2 3; do
      REFERENCE="$ref" python locked.py "$MODEL_ID" "$rep"
    done
  done
)
```

5. 四个模型跑齐后，在同一目录解析记录。先检查开发集有 1,536 局，每轮确认集有 5,376 局。最后一步会检查开发赢家和历史锁定结果是否一致，发生差异时应保留新结果并排查模型版本和运行设置。

```bash
python inspect_extended.py dev refs
python read_locked.py
python paired.py
python validation.py
unset MYSQL_ROOT_PASSWORD
```

## 早期环境与来源

- 早期 DBBench 16 组合可从仓库根目录运行 `python experiments/profile_1214/raw/external_audit/run_dbbench.py --help`。使用同样的本地端口和密码变量，另指定 `DBBENCH_DATA` 为原 DBBench 的 standard.jsonl。只连接已启动的模型，结果写入 `build/dbbench/`。该实验与改编自 WikiSQL 的确认集分开。
- 早期 CMU 推理需要另备含 src 和数据的 migration-analysis 工程并设置 `CMU_REPO`。ALFWorld、ScienceWorld 和 MiniGrid 在线采集需要各自的环境和数据。旧启动脚本仅供查阅，离线复算不需要这些环境。
- 对照来源有 [Life-Harness 固定版本](https://github.com/Tianshi-Xu/Life-Harness/tree/4844bbb09e78e3d4c86eeb44309e6d61a31881fa)、[AgentSpec 固定版本](https://github.com/chenjix/AgentSpec/tree/f558379e4ef1b39d39bff46e34cd3923e468c550) 与 [Harness Leaderboard](https://huggingface.co/spaces/harness-hub/harness-leaderboard)。第三方代码及数据遵循各自许可，仓库保留所用代码子集对应的许可文件。
