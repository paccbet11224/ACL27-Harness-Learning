本地无 nvidia-smi，磁盘余 3.2G。
AgentSpec HEAD f558379e，已有3套可用权重及Qwen3-8B int4。GPU1 剩余约14GB。
AgentSpec MIT 可抽取 babyai_scene_description。ALF new_std 109条，扣旧 40 剩69。
两卡均有其他作业，各余约4GB。准备CPU备用路径并先验收历史数据。
历史8640行已核，按模型划分的全背景配对H4 ALF平均+65.21pp，DB H3 跨模型 −6.56~11.56pp，逐模型比统一跨题 ALF +0.59，DB −3.92pp。与新实验分开。
改为统一用 llama.cpp b6100 Q4_K_M，CPU 与 CUDA 运行同一 GGUF。8B 文件别名沿用最初的 GPTQ 标识，实际来自 Qwen3-8B BF16 转换，后续更正别名。
H5 反转在既有 DBBench 1000 对半方向的77.2%中重现，不能把重叠划分当作独立样本。
MiniGrid Qwen2.5-3B 20对，基础0，全开6，平均输入token 1065.85 对 2365.55，动作次数5.80 对8.85。此为开发集联合干预，不能推论单开边际收益。
DB修订前后聚合解析率 78/121 到 110/123。40条逐题成败均相同。
初筛快照：MiniGrid 4/120→26/120，DB 0/120→2/120。Qwen3 两模型 DB 解析率为零，Grid 4B 恒选 A，8B 581/599选 A。ALF Llama 1940/1963选 I。应修正接口并验证字母偏好后再做能力解释。
