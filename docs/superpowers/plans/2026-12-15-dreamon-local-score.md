# 无训练局部评分实施计划 v1

方案、具体命令和验收数字见[实验协议](../../../analysis_outputs/dreamon_local_score_20261215_v1/protocol.zh.md)。

1. tests/threshold_eval/test_local_score.py 先验证公式、稳定性、并列、掩码及固定候选。在 experiments/local_score/ 实现评分和独立解码入口，提交代码与协议。
2. run.py 和 timing.py 顺序执行六例、全量 B 复现、独立评分计时和锁定。按结果选择条件执行自主生成、回放验收及计时。保留专用 local/，提交可复核的压缩数据。
3. analyze.py 分组、五折对照、按题重采样及慢尾复核。检查本地差异，复跑测试并核对导出内容，提交中文报告和进度。只推送实验分支。
