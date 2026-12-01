# 固定候选全程评分实验 v1

用户已授权本轮实现、全量生成、评分、分析、计时和推送；不训练新头。
基于15f3051419dd7416b9af9c778c50b0eb5366cd00，先读该提交report.zh.md、delivery_verification.json、source_integrity.json和引用解码源码。

候选方案：改历史入口、复制最小解码器、复用诊断快照引擎。选择复制阈值解码器，只增加fixed评分分支及扩展阈值范围；历史入口保留为可执行对照。风险为混淆候选与评分、拒绝后历史、结构刷新和计时开销，分别用原入口比较、p替换恒等、139状态、无日志路径一致性验证。

A=nohead，B=fixed（y_p仅由主模型抽样、旧头全词表只计算q(y_p)），C=trained旧头完整路径。保持global/K4/batch1/seed42、T=.2/top_p=.9和T1合法全词表阈值。slot0唯一豁免，断链锚点不豁免，原结构和长度预算不变。B每次允许旧头参与时都执行旧头，即使off也不省略其实际成本。没有假想y_q，不能触发头结构刷新。

开发为1033行/164题；主指标题内平均后题等权。三组同预定off/.80/.85/.875/.90/.925/.95/.975；精确配置历史结果复用，实测时间重跑。K1及原K2四点保留。合格门槛K1−1pp。若无独占卡，仅按前向筛选待计时点，不能称为实际最快工作点。冻结名单先于独立验证。配对95%区间按基础题整组重采样，不把重复计时当新题。

放行率诊断预先固定：历史164题计时面板（每题字典序第一行），A/.95完整轨迹所有合格普通词机会；每状态同y_p记录p/q，不挑分歧。A匹配阈值最小化放行率差，平手取最接近B阈值、再取较大阈值；A匹配点完整重跑。自然轨迹接受率另报。影子头不进正式计时。

GPU实际只有映射0；用户已允许共享卡上正确性和生成，故覆盖旧AGENTS默认2,3。不干预他人PID。正式真实时间要求独占；共享探索性计时也按164题×至少3次、按题旋转方法顺序、预热、同步并覆盖完整decode。模型加载、评分、日志、影子评分排除。

命令（工作目录为本实验worktree）：
`CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.fixed_candidate.run --phase develop`
日志：`analysis_outputs/dreamon_fixed_candidate_20261201_v1/local/develop.log`；事务：同目录results.sqlite；紧凑结果：上一级quality.jsonl.gz。终止条件：实现验证失败、基础设施错误或OOM；不重抽普通失败/3秒超时。保留事务继续，不覆盖旧实验。

reviewer_gate_disabled：项目禁止子代理；本地diff review与fresh验证。此实验改变的是评分策略，没有廉价新头，实际旧头成本计入时间。
