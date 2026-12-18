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

## 复算与观察

2026-12-17 10:35:46 UTC，3557099，tmux 会话 dreamon_scalar_multiline_20261217，进程 2665384。日志 local/run.log、local/gpu.jsonl，进度 local/progress.json，退出码 local/run.exit。启动时同卡只有 9,139 MiB 空闲，每 30 秒复查。实际命令为 CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.scalar_confidence.multiline run。

在多行工作树复核。统计时按实际出现的基础题整组重采样，检查原始计数恒等式、评分次数、回放输出和官方判定。以下命令均只用 CPU。先用测试样例验证等权、零普通提交轮和计时配对。多行全量汇总保存在 summary.json。
```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$PY" -m pytest -q tests/threshold_eval/test_scalar_multiline.py tests/threshold_eval/test_scalar_confidence.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$PY" -m experiments.scalar_confidence.multiline_report
```

历史对照的 CPU 汇总在本机 NumPy 大页分配明显变慢，复算进程设置 NUMPY_MADVISE_HUGEPAGE=0，不改系统。隔离评测器检查与独立校验采用下列命令。前者从 A_9 的四个预设样例核对输出判定，后者从实际逐例记录复算；不用于改变任何结果。
```bash
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' "$PY" -m experiments.scalar_confidence.multiline_check smoke
CUDA_VISIBLE_DEVICES='' "$PY" -m experiments.scalar_confidence.multiline_check verify
```

10:47:49 UTC 首次加载时空闲量从约 23 GiB 降至不足 10 GiB，另一个进程开始占用约 13 GiB，模型加载 OOM。没有产生质量数据。原日志保留在 local/run.log，先前退出码转存为 local/run.exit.时间。改为同一卡三次连续观测达到原空闲要求，间隔 15 秒，空闲不足仍等 30 秒。新增瞬间空闲后回落的测试，沿用原启动命令。未改模型、输入、生成或计时实现。

## 辅助检查 · OpenCoder 跨行验证集

GPU 等待期间单独在 CPU 读 H1 留出的跨行状态。K4、global、Z4/H4-old 两种原轨迹、1 至 3 个可见前词，每格 625 个，共 3,750 个。按原键恢复候选，剔除特殊词。检验来源与训练组无交集，另用各格前 10 条单行有效记录检查 CPU 复算候选及概率。主模型旧分 A_9、完整旧头 B_9、M128 的非融合参考实现、新头 S_D 均读取同一候选。比较每状态对缓存真实教师的平均绝对误差和 0.90 阈值下的决策一致率、错放、错拒。验证来源可与原单行选型或校准重合。只描述指定状态分布，不能换算成生成通过率、前向或耗时。输出 opencoder.json 和两份逐状态压缩记录。没有更新参数。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 TOKENIZERS_PARALLELISM=false "$PY" -u -m experiments.scalar_confidence.multiline_opencoder
```

首次 CPU 核对 60 条单行记录时，所有候选一致，但 CPU 原生 FP32 softmax 在完整词表上的最大概率偏差为 0.000129104，超过 0.00002 的检查界限。以 FP64 交叉核对后定位为归一化求和误差。辅助检查将分母改用显式 FP32 指数求和，学生输入用同一候选、八项竞争质量与余量重新归一化，并逐行比对显式实现。保留原容差。M128 各项的共同分母在末次归一化时相消。GPU 生成代码不变。

## 首批多行生成

12:54:01 UTC，PID 2717360 在 H200 NVL 0 开始加载，12:54:53 已写入首个三方法配对结果。13:47:31 完成预设 164 例，13:48:17 开始同进程三轮计时。面板从同一个质量数据库只读导出，164 题各一个缺口，其中 127 题为跨行。面板是全量的一个子集，不作为额外独立样本。输出 panel.json 与 panel.jsonl.gz。三轮累计时间字段使用 all_rounds，避免沿用单行实验五轮的字段名。

```bash
NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m experiments.scalar_confidence.multiline_report --panel
```

## 全量复核

2026-12-18 06:31:44 UTC 完成全部 4,782 个跨行缺口，继续同一套件剩余的单行项。事后诊断仅比较 S_D 与 B_9 的共同历史直到第一个放行分歧，核对轮次、位置、槽、候选词与可见前词数，不比较分歧后的分数。crossline_flips.jsonl.gz 仅列通过判定变化的跨行缺口。对照完整逐例结果复核首批面板。计时与生成均退出后单卡执行回归测试。独立复核与汇总均在 CPU 上进行。

```bash
export PY=/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES='' "$PY" -m experiments.scalar_confidence.multiline_report
CUDA_VISIBLE_DEVICES='' "$PY" -m experiments.scalar_confidence.multiline_check verify
CUDA_VISIBLE_DEVICES=0 "$PY" -m pytest -q -p no:cacheprovider tests/threshold_eval/test_scalar_multiline.py tests/threshold_eval/test_scalar_confidence.py tests/threshold_eval/test_fixed_candidate.py tests/threshold_eval/test_local_score.py
```

2026-12-18 06:38:05 UTC，三方法各 5,815 条，进程 2717360 正常退出，local/run.exit 为 0。逐例数据库与压缩材料按方法及任务 ID 顺序关联，把 decisions 合回后 17,445 个字典完全一致，合计 355,892 个打分事件。四组回归测试共 58 项全部通过。最初的显存不足未产生结果。保留 local/environment_2717360.json、local/results.sqlite、local/gpu.jsonl 与 local/run.log。[完整中文报告](report.zh.md)。
