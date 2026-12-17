# DreamOn 单分数头 v1

## 2026-12-17 上海时间 · DreamOn 单分数头 v1 已完成

分支 `exp/dreamon-scalar-confidence-20261216-v1`，基点 `b59d0ca`。共享 H200 NVL 0，DreamOn-v0-7B，HumanEval 单行，固定候选 0.90。真实教师通过 954/1,033，Q 86.588%，R 5,327、J 6,131。按预设规则 TRAIN。只用 OpenCoder 训练和选型，13 条训练曲线，`b8f231b` 预先锁定 S_D、S_D1 和匹配阈值。

首种子 S_D 通过 947/1,033，Q 84.777%，R 5,542、J 0。相对 B_9 救回 2、改错 10，少 494 次 R。对 B_9 和 M128 的 ΔQ 均为 −1.427 [−3.066, −0.305] 个百分点，−1 容差未决。匹配 p、q 对照分别少用 115、140 次 R。每批 164 行相对 B_9 少用 4.517 秒，对 M128 和 K2_9 的整段优势未决。保留 M128，B_9 作质量参照。计时结论限于本次共享窗口。

教师、学生、监督均以 0 退出。16,528 行和 150 组区间独立复算通过。2026-12-17 UTC [服务器复核](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/server_readback.json)通过。78 份检查点复算的 13 个选轮结果全部一致，129,844 个预测无动作差异。10,330 条自主轨迹与原始数据库、4,100 次整段计时与原始日志一致。全套 50 项测试通过，未补训或追加计时。

[中文报告](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/report.zh.md) · [开训决定](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/decision.json) · [OpenCoder 选型](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/opencoder.zh.md) · [逐项明细](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/details.zh.md) · [协议和恢复命令](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/protocol.zh.md) · [复核](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/verification.json)

本次授权执行已结束。服务器留存根目录为 `/home/shx/.codex/worktrees/dreamon-scalar-confidence-20261216-v1/dllm_infilling/analysis_outputs/dreamon_scalar_confidence_20261216_v1/local/`。本次没有正在执行的模型任务。只建议下一轮从原 OpenCoder 训练源组按真实 0.90 策略自然采集，核实降分时的错放，未自动启动。reviewer_gate_disabled，本地 diff 与独立复算已完成。
