# 2026-12-16 DreamOn 单分数头 v1

在独立实验分支按[协议](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/protocol.zh.md)串行执行。先识别教师一次干预和全程的不同效应，再按预设否决条件决定是否训练，最后分开判断前向量与同步墙钟。当前先只读检查来源和划分，编写 experiments/scalar_confidence 与 tests/threshold_eval/test_scalar_confidence.py。旧目录只读，禁止干预其他进程。reviewer_gate_disabled，采用本地差异审阅与独立复算。

已运行 bash experiments/scalar_confidence/launch.sh teacher，tmux dreamon_scalar_20261216_teacher，PID 1670175，日志 analysis_outputs/dreamon_scalar_confidence_20261216_v1/local/teacher.log。实现提交 e25a7ac 已推送。六例 35 个评分通过，B 的完整复现进行中。下一项是在独立目录实现标量头、H1 读取和选型。用同一测试文件验证特征隔离与数值，正式训练需有 TRAIN 决定。无修改研究主张。

学生在 725 个验证源组恢复原单行缺口。训练按种子逐轮打乱、满 128 批更新，尾数不补齐。部署用 CUDA Graph 对每种实际槽数执行同一套 PyTorch 计算，每次复制当前输入，计入全部在线成本。只缓存计算图及工作区，不缓存概率或词表投影。先核对分数与动作再作计时。CPU 合成测试沿用协议命令。

统计与本地复核。新增 analyze.py、verify.py 和测试。对照原 164 题、1033 个填空和独立计时集合，重算动作分歧、错放错拒、质量与前向、慢尾和计时配对区间。测量未完成以前只测试计算逻辑，不产生提前的学生结果。

B_9 已恢复，228 状态和 1824 分支核对，独立脚本复算通过。按原计划继续自主教师，保留 111/L9 异常轨迹。当前不作全程推断。

教师 23:20 以 0 退出，决定 TRAIN。学生恢复进程 2090550 从已核对的来源开始，验证训练集、选型集、校准集隔离，权重只写 local/。计时前不对端到端速度作推断。

学生选型 S_D，对照 S_D1，首种子 20261216。三种子训练结束并锁定 p/q 匹配阈值。持续监督自生成、回放、9 组 HumanEval 和计时。所有命令均由已启动的 resume.sh 串行驱动。

2026-12-17 00:01 上海时间。自生成与单动作回放已完成。按锁定的 generation_plan.json 进行全量评测。输出 opencoder.zh.md 汇总样本、公共状态、自生成、身份消融和被动校准诊断。程序 analyze 与独立 verify 从压缩文件复算，不把同状态结果写成全程收益。
