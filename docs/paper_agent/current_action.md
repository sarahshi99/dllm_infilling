# 2026-12-15 第一阶段局部评分 v1 已完成

按[协议](../../analysis_outputs/dreamon_local_score_20261215_v1/protocol.zh.md)和[计划](../superpowers/plans/2026-12-15-dreamon-local-score.md)执行完毕。[报告](../../analysis_outputs/dreamon_local_score_20261215_v1/report.zh.md)记录 M128 的独立质量、评分及端到端数据。[复核](../../analysis_outputs/dreamon_local_score_20261215_v1/verification.json)通过。推理与后处理均已退出，不启动第二阶段。

# 已完成：有限阈值轨迹回放与受控分叉

2026-11-16，用户固定清单已完成，status=delivery_completed、交付验收passed。

专用分支codex/dreamon-threshold-trace-fork-20261112-v1；实际工作区/home/shx/projects/dllm_infilling/git_workspace/.worktrees/dreamon-threshold-trace-fork-20261112-v1。来源285f8f1/660f296；回放418e73e、分叉4e48940、原入口技术复核b743a41。

- 5168自然路径（5165+3）、2920分叉（2048面板+512头专项+360规则）、64主教师、54从头种子全部完成。
- 114初步技术对照、106快照恢复、11共同状态、5168原入口详细对照、同64状态log空间复核、28CPU测试与交付审计全部通过。
- 139首个return同词评分跨.95，单次干预总63→3，八延续稳定；其余3事实调用取消无生成效果。
- 80个头状态当前候选均不变：候选变化/交互未识别。126延后删除救回但更贵；80同类操作省计算却全部改错，反对统一结构禁令。
- 总主模型前向108241、物理头计算33570；记录耗时6.335小时，共享H200 GPU0、单模型顺序，无重试，不作为端到端加速结论。

报告与恢复：[report](../../analysis_outputs/dreamon_threshold_trace_fork_20261112_v1/report.zh.md)、[resume](../../analysis_outputs/dreamon_threshold_trace_fork_20261112_v1/resume.md)、同目录delivery_verification.json。原始数据留local，不入普通Git。本任务模型与tmux均退出；不扩展研究方向，不训练/搜索/合并。reviewer_gate_disabled，本地diff review与fresh verification。
