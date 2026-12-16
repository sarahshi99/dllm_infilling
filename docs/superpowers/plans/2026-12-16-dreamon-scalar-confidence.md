# DreamOn scalar confidence v1

[执行协议、判断标准与命令](../../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/protocol.zh.md)。按顺序串行实施、就地审阅和验证。

- experiments/scalar_confidence/split.py 先核对固定数据划分，测试写在 tests/threshold_eval/test_scalar_confidence.py。
- decoder、teacher、replay、stats 与独立入口，验证六例、分支、B 全量、教师常规前向和开训决定。单独提交代码和教师证据。
- 数据、训练和选型，做分层对齐、特征隔离、零初始化、过拟合、在线对照和锁定。独立提交。
- 逐行质量、同卡计时、分析与独立复算。压缩结果和中文结论分开提交，推送本分支，不合并。
