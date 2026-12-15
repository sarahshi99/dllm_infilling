# DreamOn 局部评分实验协议 v1

2026-12-15。仅限第一阶段。工作树 ~/.codex/worktrees/dreamon-local-score-20261215-v1/dllm_infilling，分支 exp/dreamon-local-score-20261215-v1，从 4ee74bf078b3fb62aa58f47bc5f4743cb4f3bd29 建立。质量对照 7c0043990ba4e661ad88212a341b5323373013d5，回放设计参考 b093a8cad2e125e4add258654077e5747885f46a。独立入口，保留历史解码器和所有旧输出。

## 问题和选择

审稿人需要区分归一化近似、决策传播与实际加速。比较不修正的 p、仅修正候选的 M0 和加入竞争词的 M8/M32/M128。先用 PyTorch 分步计算，再复用部署时已有稳定排序并融合取行投影，检查动作和数值一致性。假设少数头部词足以近似 q，主要风险是尾部累积修正、边界动作放大以及 GPU 同步和共享负载抵消计算节省。完整投影只用于 B 或离线诊断。

沿用 ../dreamon_fixed_candidate_20261201_v1/protocol.json 的 cases、timing_cases、权重、抽样和合法性。Dream-org/DreamOn-v0-7B @ 8ccc74750e43177327f29dab9e91882ba759e194 BF16，旧 rank256 KL/full/best.pt FP32，系数 1。HumanEval 单行全部 1033 填空 164 题，global entropy，K4，阈值 0.90，batch 1，seed 42，T=.2、top_p=.9，64 初始掩码、64 扩展、256 轮。保留首位豁免、同链拒绝传播和结构操作。不训练，不调整正式阈值。

1. 先按顺序验证 37/L2、105/L16、155/L3、143/L1、99/L2、134/L1，再全量自然 B_9，只有 q 控制动作。对照 ../dreamon_candidate_timing_quality_20261208_v1/candidate_pool.jsonl.gz 逐事件和历史最终词元。预期 955 通过、6036 前向、6769 评分、1027 填空、3996 放行、2773 暂缓。p 基线额外放行 83、暂缓 1320。用已有 folds.json 按题留一折，其余四折在观测 p、0、.9、1 中最小化动作分歧数，同分取最近 .9 再取较大阈值。只作诊断。
2. 局部头只读 S 中的行，用原合法 z 的 FP32 softmax，按降分及升序 ID 选 m 个非 y 词。保留合法结构词和原输出掩码。R 直接累加 S 外原概率，避免相减消去。真实 T 仅离线使用，比较替换 R 后误差。记录每次分数、覆盖、动作、首分歧和近阈值、升降分、可见前词数及槽位分组。排序复用逐事件与 z 对照。
3. 评分面板仅用 timing_cases 的 164 行（1395 前向、1281 评分），按真实输入逐调用计时。完整旧头与四种局部各自独立，含前词获取、索引保留及筛选、归一化、取行与投影、标量同步和判断。预热后轮换五轮。保存优化前后记录。按优化后总耗时严格小于 B 过滤，再依次最小化全部动作分歧、耗时、m，落盘后才可开始局部生成。
4. 入选时从头独立解码 1033 行。相同填空相同输出可复用 B 官方评分，变化输出用原 88062ff 评测器 3 秒。质量对照 K1、K2_9、A_9、B_9、C_9。核验 F=O−S+Z，S 为各轮超出首个的普通提交之和。追踪改错、前向增加至少 3 的填空和慢尾。无入选时仅做 B 与回放诊断。
5. 同 GPU 同进程逐题相邻串行，B、入选、A、K2、B 回放，顺序左移 (题序+轮次) mod 5，五轮。仅 B 与回放则轮换四轮。回放须逐轮等价且真实头调用零。预热、测试、诊断插桩和日志排除在 CUDA 同步墙钟外，另测模块。中断的正式计时整窗重做，逐例生成由 SQLite 续跑。按 164 题整组配对 bootstrap 10000 次，种子 20261215，百分位 95% 区间。质量主指标题等权，相对 B、K1 的下限须不低于 −1 pp 才支持该容差。时间差区间跨零不声称稳定加速。共享 H200 保留负载记录，不外推独占结论。

## 命令与边界

使用本机唯一映射且与历史相同的 H200 0，显存不足时等待。不干预其他进程。历史记录不符、非有限分数、越界读取、回放不一致、OOM 或评测基础设施异常时保留现场排查。输出本目录，local/ 保留私有日志、状态和原始张量。完成后停止，不进入训练。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_local_score.py tests/threshold_eval/test_fixed_candidate.py
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.local_score.run
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.analyze
```

## 低显存时的附加复核

若模型尚无法装入显存，先对上一工作树 local/snapshots 中真实 B_9 运行的完整张量重算头、排序和局部量，六例在先，文件放在本目录 local/archive_check/。仅有历史快照时不把继承的词元、前向和测试数算作新生成。正式流程重新运行模型并从当次自然轨迹获取状态，历史快照不输入自主生成或正式计时。

```bash
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.local_score.archive_check
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_local_score.py
```

若快照复核已完成且仅能容纳头，run 会先在同一进程中对这些输入做独立附加计时，原始文件仅存 local/archive_check/。主模型可加载时，另做正式复现和计时。两组从不合并。T 在自然生成结束后逐填空计算。两种实现分别在独立正式计时之后对前 64 次评分另插 CUDA 事件，记录组件耗时。组件间存在嵌套，不能简单相加。回放读本题按实际调用顺序保存的 Python 浮点 q，不执行头投影。

```bash
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.analyze --archive
```

## 独立复核

```bash
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.verify --archive
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.verify
```

复核脚本直接从压缩数据重算。按 p 整组由低到高移动阈值检查五折拟合，核对四种局部集合嵌套、历史键、分子分母与首次动作分歧。计时完成时再校验每次调用配置次序及汇总耗时，重新选择并核对已锁定结果，逐行核对词元、官方判定、前向恒等式、回放和轮换。

正式运行退出 0 后按下列顺序从本目录的可移植结果生成报告。若中断则先重跑同一 run 命令，检查 local/progress.json 和 local/run.log。不要同时启动第二个模型。

```bash
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.analyze
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.verify
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.report
```

## 从已发布分支重新生成

默认目录已有全量时间记录时，run 直接退出。重新生成时在同一服务器的实验工作树根目录执行下列命令，使用新的服务器本地目录。中断后继续使用同一个 DREAMON_LOCAL_SCORE_OUT。归档快照复核是可选的独立诊断。正式复现只依赖固定的本机权重、环境、数据和仓库内的历史精简文件。

```bash
mkdir -p analysis_outputs/dreamon_local_score_20261215_v1/local
export DREAMON_LOCAL_SCORE_OUT="$(mktemp -d "$PWD/analysis_outputs/dreamon_local_score_20261215_v1/local/rerun-XXXXXXXX")"
cp analysis_outputs/dreamon_local_score_20261215_v1/protocol.zh.md "$DREAMON_LOCAL_SCORE_OUT/"
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.local_score.run
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.analyze
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.verify
OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.local_score.report
```

推理代码见 b8d8f56。模型等待前的进程版本为 b8d8f56，environment.json 的 execution_commit 是装载时查询的 b61b11a，期间的改动只涉及分析、核验、报告、文档与历史记录。正式运行后新增了输出重定向和复核、报告细节。正式推理、计时、阈值及选择实现均未改变。
