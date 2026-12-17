# DreamOn 单分数头实验 v1 · 2026-12-16

目标是分开检验同链教师的决策价值、学生能否保留或改进前向收益、实际生成能否更快。先做教师，再对比一维校准、历史和目标隐状态，首选假设是 S_C 能减少误拒。风险包括历史无阈值分布偏移、少数慢例和共享 GPU 抖动。仅本开发集，不更改论文主张。reviewer_gate_disabled，本地 diff 与独立复算。

工作树 /home/shx/.codex/worktrees/dreamon-scalar-confidence-20261216-v1/dllm_infilling，分支 exp/dreamon-scalar-confidence-20261216-v1，基点 b59d0ca1439437b1493558e87e85bfd4da9b8b95。分叉取 4ee74bf078b3fb62aa58f47bc5f4743cb4f3bd29，H1 读取参照 9aff4553c3ec955b96704e8f404a0cd785a5a272。所有新结果位于本目录，local/ 保存日志、权重、张量、SQLite 和会话。旧试验只读。单进程单卡，共享 H200 NVL 0，UUID c55d478c-6944-066f-7e9a-8af248e4f6f1。显存不足等待，遇 OOM、错位、跨组、复现漂移或异常评分保留现场，修复后续跑。正式计时同一窗口，不跨进程拼接。

## 固定定义

沿用 ../dreamon_fixed_candidate_20261201_v1/protocol.json 的 Dream-org/DreamOn-v0-7B @ 8ccc74750e43177327f29dab9e91882ba759e194 BF16、原分词器、KL/full/best.pt FP32 rank 256 系数 1，均冻结。单行 global entropy K4、batch 1、seed 42、T=.2、top_p=.9、64 掩码、扩展预算 64、最多 256 轮。候选固定取轮初样本，评分只替换 fixed_score，合法完整词表 T=1。可见普通同链前词 1–3 个，只把这些词写入 X0 副本，目标仍遮住。分数转 Python 标量 ≥.90 才提交。首槽豁免，其他非评分位照旧，保留结构、拒绝传播和独立新轨迹。分列常规 R、评分重算 J 与实际 R+J。核对 R=O−S+Z。

1. 先测 PILOT 六例 p/q 恢复 A/B、f 重算与阈值。逐例核验 B 和 6769 次评分。复核 228 状态 1824 分支，延续 42–45 先求状态均值，主面板 164 题和针对性 64 题分开。q 回放为零，p 主面板应改 25 个、多 28 次前向且无翻转。全程教师 1033 行独立生成，复用同填空 ID 同输出的官方判定，其他用 88062ff 限 3 秒。
2. 默认 TRAIN。仅完整核验且相对 A_9 和 B_9 均满足 ΔQ 区间上界 < −1 pp、每行 ΔR 区间下界 > 0，且主面板平均通过差 ≤ 0、平均剩余前向差 ≥ 0 时 STOP_CURRENT_RECIPE。技术故障不能否决。
3. OpenCoder 只读 H1 队列，K4 global single、Z4/H4-old、历史 1–3，按 shard/offset 原键重抽 y，最多 37500/3750，保留两种动作。先按原 split 核对分组和排除。725 个验证源组排序后 Random(20261216) 打乱，前 363 组选轮及选型，后 362 组只校准。每组沿用原单行缺口，在真实 B_9 和入选学生上采全部合格事件。校准仅用 B_9，另报自生成状态。验证组内比较完整与最近前词的教师。训练缓存来自无阈值轨迹，需分层还原验证。
4. S_A/B/C/D/E/C0/C1 同种子同预算。输入依次为原概率、加共享词投影和历史槽、加目标隐状态、B/C 加前八竞争摘要、C 去全部或只留最近前词身份。共享冻结嵌入投影 32，目标 64，MLP 128/64 SiLU，末层全零。FP32 BCEWithLogits(logit(p)+d, f)，AdamW 3e-4、weight decay .01、有效批 128、5 轮。以缓存选型组每源组等权损失选轮（含 0，平手早），以真实 B 公共状态同一组等权损失、动作分歧、评分耗时、参数数依次选型。D/E 胜出补对应身份消融。最简对照按同规则从指定严格子集中选，A 胜出另复核最佳其他模型。训练种子 20261216/17/18，首个为主。只在独立校准组按学生放行数选 p/q 实际分数切点，同差取最近 .90 再较大。先锁定再看学生 HumanEval。
5. 主学生、可训练对照三种子、S_C 首种子及两匹配对照独立生成，重复配置复用。对比 K1/K2_9/A_9/B_9/C_9/M128/教师。计时独立取 timing_cases 164 行，先相同 B 输入评分，再主学生、B、融合 M128、A、K2 同进程预热后逐题轮换五轮，CUDA 同步，含全部在线开销。无简化版或匹配版速度主张。差均为新减旧。按基础题整组配对 bootstrap 10000 次，种子 20261215。Q 为题内均值再题间等权，ΔQ 下界 ≥−1 pp 才支持容差，上界 <−1 才判超出。ΔR 或整批时间差上界 <0 才称相应优势。慢尾报告分位、最长及多 ≥3 轮的贡献。

## 实际命令和恢复

从工作树根运行。入口持独占文件锁，逐例或阶段恢复。tmux 会话与日志按阶段命名，见 local/。命令按执行顺序保留。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.split
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_scalar_confidence.py
bash experiments/scalar_confidence/launch.sh teacher
bash experiments/scalar_confidence/launch.sh student
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.analyze
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.verify
```

### 实施细节

GPU 阶段实际内部命令如下，外层脚本建立 tmux 会话、进程锁与日志。首次仅启动器在自身会话中提前返回，e25a7ac 修复后正常加载。各阶段检查 local/{teacher,student}.log、local/progress.json、local/{teacher,student}.exit，重复调用相同命令续跑，计时中断重做整个计时窗。若仅计时需重试，可用 bash experiments/scalar_confidence/launch.sh timing。设置 DREAMON_SCALAR_OUT 为新空目录并从 split 开始可独立重跑。

```bash
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.scalar_confidence.run teacher
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.scalar_confidence.run student
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_scalar_confidence.py tests/threshold_eval/test_fixed_candidate.py tests/threshold_eval/test_local_score.py
```

H1 对照原始 manifest 与排除名单，按 split、来源、历史、expand_masked 各抽至多 6 条复核，遇特殊 y 过滤。相对距离 1、2、3 各一个槽，输入有效位、距离与词向量，无效槽归零。p 用 FP32 全词表 softmax 取得，计算 logit 时以 FP64 限到 [1e−12,1−1e−12]，转 FP32 后加修正。损失和优化器使用 FP32。每种子每轮同一打乱顺序，完整 128 条更新，不补最后不足 128 的尾批。平手计时用选型源组前 128 个有评分组的首个事件。实际部署以 CUDA Graph 缓存相同形状的计算图，每次传入当前数据，包含 logits 复制、归一化、特征提取、嵌入与投影、回传、判断。不缓存评分或投影词表。按原解码已有稳定排序取竞争摘要，完整 M128 使用原融合实现。整批与评分各独立预热。质量基准及旧头选词规则沿用原协议。

### 连续执行

当前工作树运行下列监督命令会加入已启动的教师进程，等待它真正退出。若 TRAIN，先用单卡跑完整回归，随后启动 student。计时完成后串行执行 analyze 和 verify。监督日志在 local/resume.log，退出状态在 local/resume.exit。模型锁和监督锁分开。普通中断后执行同一命令即可。

```bash
tmux new-session -d -s dreamon_scalar_20261216_follow -c "$PWD" 'bash experiments/scalar_confidence/resume.sh'
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_scalar_confidence.py tests/threshold_eval/test_fixed_candidate.py tests/threshold_eval/test_local_score.py
```

第二行由第一行内部执行，勿在模型运行时另起一份。聚类抽样按基础题编号升序，时长五轮合并与每轮平均同时报告。慢例另报 R≥20，和相对 B_9 多用至少三轮的净贡献。等放行数诊断按分数从高到低排列，相同分数沿用已固定的组和事件顺序，不借用教师标签排序。错放、错拒均以所在分组全部合格事件为分母。

### 首次分歧状态的独立复核

为避免把全程教师已分岔后的 f 误配给学生，窗口结束并通过 verify 后，从 4ee74bf 的 natural B_9 快照恢复相对 B_9 的救回、改错和多用至少三轮案例首次分歧处的实际状态。验证采样键、候选、链历史、p、q，按唯一状态重算 f。全程教师有共同前缀时再次逐值核验。此时所有学生选择、生成、判定和计时已结束。单独报告这些诊断调用，不计入任何正式轨迹的 R、J 或墙钟。结果只用于定位，不能单独归因为首次动作。

```bash
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.scalar_confidence.focus >> analysis_outputs/dreamon_scalar_confidence_20261216_v1/local/focus.log 2>&1
```

### 结果复算与测试

本轮已结束，教师、学生与监督进程退出码均为 0。恢复已有运行用上文的监督命令，计时窗口齐全时会跳过 GPU 阶段。仅复算文档时，在分支工作树根目录依次执行下面四条 CPU 命令。输出写本目录，逐事件压缩文件和历史参照均在本分支。最后一条为使用 GPU 的独立回归测试。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.analyze
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.focus --summarize
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.verify
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.details
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_scalar_confidence.py tests/threshold_eval/test_fixed_candidate.py tests/threshold_eval/test_local_score.py
```

计时结束后，e39d411 在 89 个不同的首次分歧状态上重算 f。修正 1acab63 对匹配对照用实际放行方向进行事后分类。运行 focus --summarize 时直接读 focus.jsonl.gz 中的分数，不加载主模型。verify 从分支、判定、逐例轨迹、训练曲线和计时记录复算，另按各自分数切点检查标签。details 生成[附表](details.zh.md)。[主报告](report.zh.md)说明权重、SQLite、服务器日志、实际运行提交和结论。

最后一次回归共 49 项通过。此前为重现匹配阈值的事后分类问题，单独执行过下列聚焦测试，先失败后通过。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_scalar_confidence.py -k focus
```

### 2026-12-17 UTC 服务器留存复核

从同一实验工作树的 `67206d3` 恢复时，教师、学生和监督均已正常结束。对该提交的可移植结果单独解包，运行上面的四条 CPU 复算命令后，所有文件与提交版本一致。另用 H1 只读队列和原始清单重建划分，7,996 个源组与记录逐项相同。复核未启动新训练、生成或计时窗口。新增回归覆盖源组等权和 Python 标量阈值边界，全套 50 项通过。

以下为服务器专用复核命令。前半段只写入独立临时目录。最后一行在原输出下读取 `local/`，仅向标准输出打印 JSON，使用时请保持 `DREAMON_SCALAR_OUT` 未设置。原运行期的 `local/` 不随 Git 分发。只需压缩结果的复算可用前一节的 `verify`。

```bash
set -euo pipefail
export PY=/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset DREAMON_SCALAR_OUT
O="$PWD/analysis_outputs/dreamon_scalar_confidence_20261216_v1"
AUDIT="$(mktemp -d "$O/local/readback-XXXXXXXX")"
DREAMON_SCALAR_OUT="$AUDIT/split" "$PY" -m experiments.scalar_confidence.split
cmp "$O/split.json" "$AUDIT/split/split.json"
cmp <(gzip -dc "$O/groups.jsonl.gz") <(gzip -dc "$AUDIT/split/groups.jsonl.gz")
"$PY" -m pytest -q tests/threshold_eval/test_scalar_confidence.py -k server
CUDA_VISIBLE_DEVICES=0 "$PY" -m pytest -q tests/threshold_eval/test_scalar_confidence.py tests/threshold_eval/test_fixed_candidate.py tests/threshold_eval/test_local_score.py
"$PY" -m experiments.scalar_confidence.verify_server
```

[服务器复核](server_readback.json)逐条对照原始 SQLite、动作轨迹、官方判定和同一进程的计时日志。复算只读取冻结模型的输入嵌入、缓存特征和 13 组第 0 至 5 轮权重。计算选轮损失用 361 个保留了合格样本的源组，1,599 条事件。核对所选轮次的预测用全部 725 个验证源组。复用学生网络定义，在 CPU 上对照原 GPU 预测，以 Python 标量口径核对动作。这项检查不能独立证明特征抽取或教师标签的正确性，后两项的检验见六例小测与 124 条分层重算。原始复核日志保存在 `local/readback-20261217-0829/`。
