# 复算与审计

[总体结果](RESULTS.md)　[异常记录](STATUS.md)

## 独立确认

在本目录使用 Python 3、NumPy、pandas、SciPy。原始文件和中间表保存在本地。以下命令不联网，不重新推理。运行分析会重写同名派生表。复算首先验证已保存的快照，模型生成不需要重做。

```bash
sha256sum -c --quiet findings.sha256
export OPENBLAS_NUM_THREADS=1
cd h3
for f in decision.sha256 preconfirm.sha256 broad.sha256 runtime.sha256 half.sha256; do
    sha256sum -c --quiet "$f" || exit 1
done
python3 corroborate.py
python3 read_locked.py
python3 paired.py
python3 validation.py
python3 more.py
python3 strata.py
cd ..
python3 build_view.py
```

- 只需核查核心数字时，运行 h3 下的 `python3 corroborate.py`。该脚本从原始 .json.gz 独立计数，核验每个原始错误均有对应完成文件，用另一随机种子和单独的统计代码核查区间。它使用保存的最终二元分。read_locked.py 另外从原提交内容复算评分，调用仓库内的 DBResultProcessor，并检查首轮消息、工具、H4 更新和每轮全部键。提交里的列表只做字面量解析。
- 逐题压缩记录位于 h3/runs/msq4cuda/confirm1 至 confirm3。归档为 第一、二轮（本地留档）和第三轮及日志（本地留档）。锁定数据（本地留档）中有 480 个适配任务和 720 个候选的资格结果。命名为 idx_mask，0–95 是完整面板，96–479 是双边比较。前者每类型 16 道，后者每类 64 道，均按 AVG、SUM、MAX、MIN、COUNT、select 顺序。三轮分开，先在每格内部取均值。
- 复算主指标时，令每页每个模型的开发选配分减去共享 R1110 的分数。3B 在两端相同，差为零。四个模型等权，按页在类型内取均值，六类再等权。另按 MySQL 前的筛选比例（本地留档）重加权，分子为 183、193、391、383、986、7944，分母 10080。分层配对百分位区间以不同页面作为近似独立单元，seed 1216。没有把模型、三轮或者同页八种配置当独立题。
- 96 页的 Oracle Gap 等于每个模型最佳列的成功率均值减去列均值中的最大值。令 E 为分层重采样的得分矩阵减原矩阵，逐模型配置相对共享配置的最大平均误差为逐行最大 E 的平均减最小列均值。再与 −E 的同一函数取大并取 95 分位数，构成同时带。另一版对每个模型的所有配置差计算同时误差带，自身差固定为零，逐行最大、模型平均、共享列最小依次运算。强共享的下界使用已锁定的个性化策略与各列之差的单侧最大误差。详见[矩阵函数](h3/analysis.py)和[确认分析](h3/validation.py)。
- 结果文件包括 [480 页配对差](h3/paired.csv)、[96 页对照](h3/holdout_summary.csv)、[反转枚举](h3/holdout_edges.csv)、[得分与执行](h3/holdout_qdiag.csv)、[用量](h3/holdout_cost.csv)。反转表中 on_pp 是打开开关的收益，off_pp 是另一个模型关闭的收益，正值都代表符合开发方向。观察同一个开关打开的效果时，需把 off_pp 取负。
- 交互页使用上述真实均值。两种主权重显示配对重采样区间。自定义滑块与事后四类聚合按钮采用独立页分层标准误的正态近似，不能把多次调权得到的区间解释成同时置信区间。

## 开发与公开数据

```bash
cd h3
export OPENBLAS_NUM_THREADS=1
python3 inspect_extended.py pilot refs
python3 screen.py pilot
python3 inspect_extended.py dev refs
python3 screen.py dev
python3 analysis.py
python3 size.py
python3 diagnosis.py
python3 execution_metric.py
python3 limits.py
```

首次运行分析前可用 开发归档（本地留档）核对源轨迹。检查项目、参考实现和本地数据位置保持一致。公开长程任务见[复算小节](public/REPORT.md)，历史面板见[早期清单](README.md)。原始权重、服务器和生成环境见 推理日志包（本地留档），仅包含元数据、构建与服务日志，没有权重本身。温度 0、seed 42，动态并发和 GPU 算法可能导致重复输出不同。三轮反映同一推理协议下的重复性。

## 限制

试验采用 WikiSQL 问题和执行标签，适配到已有 DBBench 接口，数据转换和官方比较规则都会影响效果。标签本身可能含语义歧义。候选中 19 个方言不一致的任务按预先规则剔除。只按能核对到的项目记录和标题、表内容、问题做隔离，无法排除模型预训练见过原题或表之间的语义相关。开发中通过独立工具检查的四个模型固定到确认结束。公开数据和新推理的估计目标不同，没有合并成一个均值。
