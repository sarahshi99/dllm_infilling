# 单行评分头迁移到 HumanEval 多行填空

2026-12-17 UTC。从单行实验 0320e0f 建立 exp/dreamon-scalar-multiline-20261217-v1。目标是检验单行训练的轻量头能否减少多行生成的常规前向并保留通过率。优先评估跨行 4,782 个填空、127 题，另列完整 5,815 个填空、164 题和缺口长度 1、2–3、4–7、8+。同一 HumanEval 题的不同缺口相关，与单行任务共享题目。不能外推到全新题库。reviewer_gate_disabled，采用本地审阅与独立复算。

- 不补训、不重选、不调阈值。固定 S_D 20261216 第 4 轮，与 B_9 和融合 M128 同题分别从初始输入生成，按题轮换顺序。旧实验 cf33d33 的 64 掩码版本只读，复用 K1、K2_9、A_9 和 C_9 逐例结果。C_9 会重新选词，单独标识。新生成只有完整多行 ID 和输出一致才复用官方判定，其他以 88062ff、3 秒、bwrap 隔离评测。
- 单进程单卡 H200 NVL 0，显存不足等待。DreamOn 8ccc747 BF16，旧头 KL/full/best FP32。复用 scalar_confidence.decoder，固定原候选，K4 全局熵、T=0.2、top_p=0.9、解码种子 42、阈值 0.90、初始掩码 64、扩展 64、256 轮。学生 J=0 且无旧头调用。先用历史跨长度样例核对 A_9，数据、版本、输出或计数错误先定位。不中断其他任务。SQLite 逐例恢复。
- 以 Q（各基础题内先平均，题间等权）、通过数、每填空常规前向 R 和结构操作为主。按基础题配对重采样 10,000 次，种子 20261215。差值为学生减对照。Q 差的 95% 区间下界 ≥−1 个百分点才支持容差，前向差上界 <0 才支持减少。预先固定历史多行面板 164 例作首批，含 127 个跨行和 37 个单行回退。三方法同进程预热后循环换序，逐例 CUDA 同步，三轮保留同题重复，单列 127 例。共享负载下的计时仅作窗口内比较。
- 工作树 /home/shx/.codex/worktrees/dreamon-scalar-multiline-20261217-v1/dllm_infilling。输出为本目录，local/ 保留数据库、原始日志、缓存。旧权重直接读原工作树，所有新写入独立。恢复按相同命令重启，已完成的质量记录跳过，中断计时整窗重测。

```bash
export PY=/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$PY" -m pytest -q tests/threshold_eval/test_scalar_multiline.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$PY" -m experiments.scalar_confidence.multiline prepare
bash experiments/scalar_confidence/multiline.sh
```
