## 2026-12-18 UTC · 单行评分头多行评测完成

S_D 的 33,708 条训练状态全部为单行，旧 KL 头有 182,697/200,000 条训练转移来自跨行。未补训或调阈值。HumanEval 跨行 4,782 个填空中，新头通过 2,404 个，B_9 和 M128 各通过 2,451 个。按 127 题等权，新头低 1.53 个百分点，95% 区间 [−2.62, −0.58]。多通过 25 个、损失 72 个。相对 M128 前向减少 10.03%，共享 H200 上的 127 例平均每批省 26.29 秒。损失集中在 2–7 行，不能确认质量在 1 个百分点容差内，保留 M128。没有开启新训练。

[中文报告](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/report.zh.md) · [训练来源与跨行打分](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/opencoder.zh.md) · [汇总](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/summary.json) · [独立复核](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/verification.json) · [命令](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/protocol.zh.md)

分支 exp/dreamon-scalar-multiline-20261217-v1，基点 0320e0f，GPU 执行代码 86e555f，工作树 /home/shx/.codex/worktrees/dreamon-scalar-multiline-20261217-v1/dllm_infilling。PID 2717360 于 06:38:05 UTC 正常退出，代码 0，未留运行中的工作。17,445 条新生成、355,892 次评分与本机原始结果一致。已核对 40,705 条结果、1,476 次计时，58 项测试通过。原始记录和数据库在 analysis_outputs/dreamon_scalar_multiline_20261217_v1/local/，权重位置见 inputs.json。重新分析仅需按协议运行 multiline_report 和 multiline_check verify。reviewer_gate_disabled。
