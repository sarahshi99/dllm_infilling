## 2026-12-17 UTC · 单行评分头多行迁移评测

新头 S_D 的 33,708 条训练状态均为单行。旧头 200,000 条训练转移中 182,697 条来自跨行。OpenCoder 留出 3,529 次跨行普通词判断。新头对教师的平均绝对误差由完整旧头的 0.10314 降至 0.06943，错拒从 1,074 降至 383，错放从 24 增至 144。未补训或调阈值。[状态评测与限制](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/opencoder.zh.md)和[协议](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/protocol.zh.md)。

预设面板于 13:47:31 UTC 完成。127 个跨行填空，新头 72 通过，2,203 次前向，B_9 和 M128 各 75 通过，2,474 和 2,476 次前向。新头相对 B_9 通过率差 −2.36 个百分点，95% 区间 [−5.51, 0.00]。三次退步、零次救回。已复核 492 条记录。[首批生成结果](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/panel.zh.md)。同进程计时和其余填空仍在进行。

工作树 /home/shx/.codex/worktrees/dreamon-scalar-multiline-20261217-v1/dllm_infilling，分支 exp/dreamon-scalar-multiline-20261217-v1，基点 0320e0f。首次加载时共享显存骤降，发生 OOM，无生成数据。执行代码 86e555f，tmux dreamon_scalar_multiline_20261217 于 10:48:40 UTC 重启，进程 2717360。12:54:01 UTC 已加载，13:48:17 UTC 启动三轮计时，详见 analysis_outputs/dreamon_scalar_multiline_20261217_v1/local/progress.json、run.log 与 run.exit。只在异常退出后复调 bash experiments/scalar_confidence/multiline.sh。待生成完成后按协议执行 multiline_report、multiline_check verify 并更新中文报告。四例官方评测通过。CPU 测试 29 项通过，1 项需 CUDA。reviewer_gate_disabled。

## 2026-12-17 上海时间 · DreamOn 单分数头 v1 已完成

分支 `exp/dreamon-scalar-confidence-20261216-v1`，基点 `b59d0ca`。共享 H200 NVL 0，DreamOn-v0-7B，HumanEval 单行，固定候选 0.90。真实教师通过 954/1,033，Q 86.588%，R 5,327、J 6,131。按预设规则 TRAIN。只用 OpenCoder 训练和选型，13 条训练曲线，`b8f231b` 预先锁定 S_D、S_D1 和匹配阈值。

首种子 S_D 通过 947/1,033，Q 84.777%，R 5,542、J 0。相对 B_9 救回 2、改错 10，少 494 次 R。对 B_9 和 M128 的 ΔQ 均为 −1.427 [−3.066, −0.305] 个百分点，−1 容差未决。匹配 p、q 对照分别少用 115、140 次 R。每批 164 行相对 B_9 少用 4.517 秒，对 M128 和 K2_9 的整段优势未决。保留 M128，B_9 作质量参照。计时结论限于本次共享窗口。

教师、学生、监督均以 0 退出。16,528 行和 150 组区间独立复算通过。2026-12-17 UTC [服务器复核](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/server_readback.json)通过。78 份检查点复算的 13 个选轮结果全部一致，129,844 个预测无动作差异。10,330 条自主轨迹与原始数据库、4,100 次整段计时与原始日志一致。全套 50 项测试通过，未补训或追加计时。

[中文报告](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/report.zh.md) · [开训决定](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/decision.json) · [OpenCoder 选型](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/opencoder.zh.md) · [逐项明细](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/details.zh.md) · [协议和恢复命令](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/protocol.zh.md) · [复核](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/verification.json)

## 2026-12-15 局部评分 v1 已完成

分支 `exp/dreamon-local-score-20261215-v1` 从 `4ee74bf` 建立。正式推理版本 `b8d8f56`。见[中文报告](../../analysis_outputs/dreamon_local_score_20261215_v1/report.zh.md)、[协议与复现命令](../../analysis_outputs/dreamon_local_score_20261215_v1/protocol.zh.md)和[逐项复核](../../analysis_outputs/dreamon_local_score_20261215_v1/verification.json)。

- H200 NVL 单卡，DreamOn-v0-7B，HumanEval 单行。自然 B_9 完整复现，6769 个事件全部核对。独立生成前锁定 M128，955/1033 通过，题等权 86.204%，相对 B_9 救回和改错均为 0。6050 次前向保留 98.07% 的前向收益。
- 同窗 164 题五轮，M128 评分加速 2.738 倍，端到端相对 B_9 每轮省 0.195 秒，配对 95% 区间为 [0.106, 0.289] 秒。相对 K2_9 的耗时差和质量差区间均含零。相对 K1 无足够证据支持 1 个百分点质量容差。
- 运行和后处理均以 0 退出。27 项测试通过，17 个配对区间复算通过。reviewer_gate_disabled，采用本地差异检查和复算。服务器实验目录的 `local/` 保留原始张量、运行账本和日志。第一阶段结束，无在跑任务或待续步骤。未训练、未修改权重或正式阈值、未合并主分支。

<!-- dreamon_threshold_20261104_v1 -->
# dreamon_threshold_20261104_v1 checkpoint

状态：completed；质量生成35122/35122、评分35122/35122、统一计时16728/16728。
执行版本：660f2960ff65fb216f762a1eca0183835de2afbb；原始账本与心跳：/home/shx/projects/dllm_infilling/threshold_eval_20261104_v1。
报告：analysis_outputs/dreamon_threshold_20261104_v1/report.zh.md；审计：同目录integrity_audit.json。
恢复：bash /home/shx/projects/dllm_infilling/threshold_eval_20261104_v1/start_worker.sh --role nohead / trained；pipeline见resume.md。正常在跑时只读状态，禁止重复模型实例。共享GPU，不排队、不等待外部任务退出。
本轮单seed开发评测，历史结果不混算；未完整时不声称完成。

<!-- /dreamon_threshold_20261104_v1 -->

# Paper Agent Dashboard

## 2026-10-13 最终结论与收尾修复

- 完整10330行、十组各1033，164基础题；16行检查通过，缺失/重复/失败均0；累计GPU作业约0.802小时。没有启动后续实验。
- 训练贡献 D−C：global +9（帮助/伤害15/6），frontier +18（29/11）；路径 C−B：global 0（0/0），frontier −5（6/11）。原 D−B +9/+13 分解为 +9+0 / +18−5，不能归因为路径的正收益。
- 关闭诊断、剔除评测和写盘后，KL头相对匹配K1纯生成速度 global=1.657×、frontier=1.818×（时间减少39.66%/45.01%）；无头K2=1.712×/1.899×。共享H200且配置按行轮换，外部负载仍可能影响计时。
- 真重算 E−D：global +25（28/3）、frontier +41（48/7）；E−C +34/+59。A对/B错人口救回：D=11/55、21/75；E=33/55、59/75，其他人口相对B新增伤害D=6/11、E=1/6。
- 统计限制：global头收益行加权95%区间含零，frontier头收益基础题等权区间跨零；E相对D的global基础题等权区间跨零，frontier两种权重均为正。重复开发人口、单生成种子，不能推广为独立测试结论。
- 下一轮最值得改的是右词修正的近似质量，依据E还能额外救回；E成本接近K1，仍不能当成可加速的正式验证器。建议只写入队列，不启动新方法。
- 后台生成/分析退出0；自动commit前因ledger末尾空行失败。已修复末尾换行和报告对两种权重区间的措辞，保留原生成版本与计时数据，补做focused commit/push。

## 2026-10-13T02:32:58.796268+00:00 K2 诊断后台任务：完成并停止

- 用户后续授权共享 H200；十配置串行、按行轮换，GPU 背景负载另存。共享负载可能影响纯生成耗时，不能称空卡测量。
- 状态 `completed_generation`，退出码 `0`；成功行 `10330/10330`，smoke `passed`，完整性 `passed`，GPU 作业累计 `0.8017h`（上限12h，排队等待不计）。
- 代码 `a55b1fd78795ae5f83845302a76f31780dda8cd2`；报告 `analysis_outputs/dreamon_markov_k2_diagnosis_20261013_v1/report.zh.md`，全部配对结论见报告。
- 本轮全部完成；没有后续 GPU 作业。方法建议只写入报告，不自动运行。

## 2026-10-13 用户授权共享 H200 后台执行

- 本条取代之前“有其他进程即停止”的资源限制；不抢占、不终止其他进程。等待可用显存至少32GiB后开始，等待阶段不加载模型、不计GPU预算。
- exact command：`tmux new-session -d -s dreamon_markov_k2_diagnosis_20261013 'bash scripts/background_dreamon_markov_k2_diagnosis_20261013.sh > analysis_outputs/dreamon_markov_k2_diagnosis_20261013_v1/background.log 2>&1'`（diagnosis 工作树内）。
- 47项CPU检查通过。后台顺序：16行开关检查→估时/12h预算→10330行→聚类分析/完整性审计→更新compact记录→focused commit/push→停止。协议差异/预算/异常会保存阻塞，不改参数或范围。
- tmux=`dreamon_markov_k2_diagnosis_20261013`；日志与结果目录=`analysis_outputs/dreamon_markov_k2_diagnosis_20261013_v1/`。无需持续人工监督。共享背景负载记录保留，报告明确计时限制。
- 旧阻塞产物移入同目录 `before_shared_gpu_authorization/`；原人口、头、种子和方法不变。

## 2026-10-13 DreamOn + Markov K2 诊断：代码已保存，GPU 资源阻塞

- 分支 `codex/dreamon-markov-k2-diagnosis-v1`；实现提交 `66c5c2b`，结果目录 `analysis_outputs/dreamon_markov_k2_diagnosis_20261013_v1/`。从已审阅 `b8d6e58` 后最新 `0e97f61` 复用，原工作区和旧结果未改动。
- A/B/C/D/E × 两策略 runner/analyzer 已实现；C 为同类同秩零输出投影、lambda=1；E 只填原左词、保留原右位与未来 mask；真正关闭概率/排名/replay/画布诊断，分离 CUDA 同步生成、评测、写盘计时。
- 46 项 CPU 检查通过（含随机采样 RNG/诊断一致性、事务恢复与去重、合成十组完整统计链）；真实模型 16 行检查 **未运行**，正式批次 **0/10330**，完整性 **incomplete_or_invalid**。CPU 检查不是实验完成。
- 已实际执行 `bash scripts/manual_run_dreamon_markov_k2_diagnosis_20261013.sh`，退出 `3` / `blocked_gpu_busy`：唯一 H200 上仍有 6 个其他进程、约 91761 MiB 占用。没有加载模型、消耗 GPU 预算或抢占进程。
- 当前结论收窄：旧 D−B 的 +9/+13 净行数尚未隔离路径贡献，不能全归训练头；旧 wall 不能回答公平纯生成速度；E 恢复能力未测量。旧报告保留作为历史证据，不宣称过去所有收益都是假的。
- 唯一恢复项：空闲 H200 上运行同一入口，先固定稳定 ID 的 16 行开关等价性/估时，通过且不超过累计 12h 后自动全量十组。若资源仍忙，入口退出；不缩小人口，不留下 watcher。
- 下一方法建议等待 D−C / C−B / E−C,D 证据后决定。本轮不启动训练、上下文头、正式验证器、K4/K8 或其他新方法。

## 2026-09-20 机器重启后的 v2 恢复

- v2 transition bank 已完成 `240000/240000`；机器重启后重新执行全量 SQLite 审计并通过：`errors=[]`、SQLite `quick_check=ok`、18 个 strata 配额正确、unique sample keys=`240000`、excluded intersection=`0`、per-problem-policy max=`16`。
- 上一轮自动 watcher 只在审计入口因 `ModuleNotFoundError: experiments` 退出，TV/KL 尚未开始；已修复导入路径和 `reference_token_id=-1` 合法 sentinel 判断。
- 当前恢复入口：新 tmux 中运行 bank 后续 watcher，直接进入 common init/microbatch/TV/KL；不重建 bank、不复用旧 v1 权重。

<!-- dreamon-markov-v2-training-20260910 -->
## 2026-09-10 DreamOn Markov v2 运行中

- `prepared_data_reaudit.json` 已通过：OpenCoder `118278`，prepared `106491`，split=`86019/10547/9925`，HumanEval 候选关联组交集 `0`，group 跨 split `0`，逐 token 复算 mismatch `0`。
- 实现/恢复 commit=`f40241c` 已 push；相关 27 tests 通过。transition bank 在 `dreamon_markov_v2_k2_eval:bank-v2` 使用 H200 GPU0 运行，训练 watcher 在同 session 的 `train-v2` 等待。
- 自动链：bank exact `200000/20000/20000` → actual-bank audit → TV → KL → validation 选共同 head/λ → 非零 deployable gain 才打开外部分布测试。
- 2026-09-10T04:59Z：train processed=`858`，selected=`20248`，GPU util约`75%`、ECC=`0`，无 OOM/traceback。
- K=2 两设计与六组 1033 条评测尚未完成；训练门通过后继续，不把本状态写成实验全部完成。

<!-- markov-training-audit-20260908 -->
## 2026-09-08 当前状态：训练完成，协议偏差已确认

- 决策：`iterate`；原训练提交 `32e8004`，修正分支 `codex/dreamon-markov-training-audit-fix-20260908`。
- 完整冻结清单存在跨集重复：代码 1,239 组，题目文本 3,102 组（两者重叠，不可相加）。不能再声称严格隔离。
- 已修复无头报表；保守剔除后的外部测试保留 13,387 条，TV/KL 距离缩小 26.69%/27.79%，是事后敏感性结果，不是新的独立测试。
- 旧权重仍属小批次参考损失均值版本；整批归一化已修复代码但未重训。两条训练候选代码与 HumanEval/13 的标准最大公约数实现匹配，实际是否训练需查服务器 SQLite；其余单断言候选需人工复核。
- 下一步：执行 `analysis/audit_markov_bank_membership.py`；实现固定左前沿双词元与全局 top-2 相邻短链。仅在基准隔离问题澄清后，用原验证选定 KL、λ=1 完成 1,033 条 Pass@1/速度比较。确认污染则保留实现与外部检查，暂停正式 HumanEval，不自行重训。
- 权威报告：`analysis_outputs/dreamon_markov_head_training_20260901_v1/report.zh.md`；原权重、原始诊断与冻结清单保留不动。以下旧日期条目仅作历史记录，不是当前运行指令。


## 历史记录（已完成）：2026-09-01 DreamOn 外部 Markov 头训练 v1 启动状态

- 状态：`running_in_tmux`；session=`dreamon_markov_head_training_v1`，实现 commit=`987979d`。
- 当前阶段：共享 OpenCoder transition bank 正式生成；H200 launch audit used/free/util=`16571/126586 MiB/73%`。
- 数据已冻结：revision=`7d28f40d...`，seed=`20260901`，train/validation/external-test=`85426/10738/10776`，HumanEval 仅去重。
- 工程 smoke：33 tests OK；真实 bank=`240/240`；micro-batch=`16`；32-transition loss=`0.2163 -> 0.1088`；DreamOn 未变化。
- launcher 将自动串行执行 TV、释放显存、KL、条件外部测试、审计、后续 commits 与 push。日志：`logs/paper_agent/20260901_dreamon_markov_head_training_v1.log`。
- 当前不支持任何 HumanEval Pass@1 或 K=2 改善主张。

更新时间：2026-07-31 UTC

## 2026-07-31 DreamCoder MultiLine Matched-Control Freeze Override

- 新增准确标签：`DreamCoder Fixed4/8/16/32/64 under DreamOn sampling/decoder, MultiLine`；复用现有 pinned generator与benchmark-only dataset profile，不修改每例算法。
- population=`5079/148`，smoke=`12/12`，manifest hashes与DreamOn MultiLine相同；fixed key独立，row seed key与对应dynamic minL arm对齐。
- freeze commit=`497737e`已push，CPU preflight通过。五个smoke/resume与五个full watcher均已建立；统一要求free≥60GiB连续3次20秒采样，smoke顺序=`64→4→8→16→32`，full按smoke、对应DreamOn arm和前一fixed arm完整性门释放。
- Fixed64 smoke queue tmux/pane=`dreamcoder_dreamon_fixed64_ml_smoke_queue_20260731/2773397`；其余queue PIDs见runtime。当前不读任何partial accuracy。Frozen test=`sealed/0`。
- `2026-07-31T17:58:11Z`：DreamOn MultiLine min4=`1277/5079`（ETA约3h45m），min8=`916/5079`（约3h54m）；LR MultiLine Fixed64=`3448/5079`（约1h44m）；均failure=`0`。GPU0 free=`14439 MiB`，ECC=`0`。
- LR paired analyzer watcher已启动：tmux/pane=`lrdllm_multiline_paired_analyzer_wait_20260731/2857187`；仅在Fixed64=`5079/5079`、failure=0、final audit通过后运行冻结analyzer。最新`18:04:15Z`进度为min4/min8/LR=`1428/984/3542 of 5079`。

## 2026-07-31 DreamOn MultiLine Benchmark-Only Adapter Launch Override

- 准确标签：`DreamOn official-source MultiLine reproduction via benchmark-only adapter`。Adapter只改变 dataset/manifest/evaluator-row namespace，逐例 `decode_one`、pinned generator、sampling、seed、model forward和evaluator不分叉。
- immutable population=`5079 rows/148 clusters`；smoke=`12 rows/12 clusters`，SHA256=`5bd2d19b...`，forbidden/sealed/outcome fields=`0`。
- min4/8/16/32/64 smoke与resume no-op全部通过：每臂`12/12`、missing/duplicate/error/failure/accounting=`0`、resume writes=`0`。
- min4 full tmux/pane/Python=`dreamon_ml5079_min4_20260731/1829390/1829424`；min8 queue已于`2026-07-31T17:06:36Z`释放并运行Python=`2151434`；min16/32/64保持独立predecessor+free-memory queues。当前只监控progress/failure/OOM/ECC，不读partial accuracy。
- 当前日期：Friday, July 31, 2026。Frozen test=`sealed/0`；不进入M5/PPT/ExecRepoBench final。

## 2026-07-31 DreamOn SingleLine Completion Override

- `DreamOn official-source single-H200 reproduction` 五个 released-source arms 已完成 `927/927` 并经冻结 analyzer 分析。min4/8/16/32/64 row Pass@1=`88.4574/90.3991/90.7228/91.2621/91.6936%`；task-macro=`78.1111/81.3313/83.1788/83.0372/85.1299%`。
- 五项 final canonical audit 均为 missing/duplicate/error/accounting=`0`。min32/min64 各保留 1 条并发显存 OOM failure journal，原地 resume/dedup 后完成；历史 raw/failure 不覆盖。
- 当前没有 DreamCoder DreamOn-matched fixed controls，因此不计算 paired delta/help-harm；paper Lmax128 未运行。正式报告：`docs/paper_agent/experiments/20260731_dreamon_singleline_result.zh.md`。
- LR RandomSpan/MultiLine Fixed64 controls继续运行。Frozen test=`sealed`，`test_evaluation_count=0`；不进入M5/PPT/ExecRepoBench final。

## 2026-07-31 LR-DLLM RandomSpan Paired Override

- `paper-guided, author-unverified reimplementation of LR-DLLM` RandomSpan primary row/macro=`18.3784%`；same-key Fixed64=`33.5135%`。
- primary−Fixed64 row help/harm=`104/328`，cluster=`19/107/22`，task-macro delta=`-15.135pp`，95% CI=`[-17.905,-12.365]pp`。该结果明确为负，不输出跨dataset Mean。
- MultiLine Fixed64继续运行。DreamCoder DreamOn-matched Fixed64/32/16/8 full运行，Fixed4显存门控等待；Frozen test=`sealed/0`。

## 2026-07-31 DreamOn vs DreamCoder Fixed8 Override

- DreamOn min8/max64 vs DreamCoder Fixed8：row=`90.3991% vs 60.7335%`；task-macro=`81.3313% vs 48.0879%`。
- paired row help/harm=`286/11`；cluster=`111/1/36`；macro delta=`+33.243pp`，95% CI=`[+28.390,+38.417]pp`。
- 这是 training-based released DreamOn system 与 DreamCoder base fixed-canvas control 的整体差异，不是纯动态长度、纯训练或 compute-matched effect。Fixed16/32/64运行，Fixed4 36GiB门控等待。

## 2026-07-31 DreamOn vs DreamCoder Fixed16 Override

- DreamOn min16/max64 vs DreamCoder Fixed16：row=`90.7228% vs 73.1392%`；task-macro=`83.1788% vs 69.2358%`。
- paired row help/harm=`194/31`；cluster=`81/9/58`；macro delta=`+13.943pp`，95% CI=`[+9.618,+18.405]pp`。
- 完整系统对比边界不变。Fixed4/32/64与LR MultiLine Fixed64运行，failure=0，Frozen test=`sealed/0`。

## 2026-07-31 DreamOn vs DreamCoder Fixed4 Override

- DreamOn min4/max64 vs DreamCoder Fixed4：row=`88.4574% vs 25.1348%`；task-macro=`78.1111% vs 19.6466%`。
- paired row help/harm=`590/3`；cluster=`124/0/24`；macro delta=`+58.464pp`，95% CI=`[+53.091,+63.720]pp`。
- 完整系统对比边界不变。Fixed32/64与LR MultiLine Fixed64运行，failure=0，Frozen test=`sealed/0`。

## 2026-07-31 DreamOn vs DreamCoder Fixed32 Override

- DreamOn min32/max64 vs DreamCoder Fixed32：row=`91.2621% vs 63.2147%`；task-macro=`83.0372% vs 63.9771%`。
- paired row help/harm=`286/26`；cluster=`89/9/50`；macro delta=`+19.060pp`，95% CI=`[+13.661,+24.447]pp`。
- 完整系统对比边界不变。只剩 Fixed64 control 与LR MultiLine Fixed64运行；Frozen test=`sealed/0`。

## 2026-07-31 DreamOn vs DreamCoder Fixed64 / SingleLine Closure Override

- DreamOn min64/max64 vs DreamCoder Fixed64：row=`91.6936% vs 59.1154%`；task-macro=`85.1299% vs 63.9190%`。
- paired row help/harm=`327/25`；cluster=`90/7/51`；macro delta=`+21.211pp`，95% CI=`[+15.657,+26.692]pp`。
- DreamOn SingleLine五个 matched controls现已全部完成；所有 paired CIs高于0，但均为training-based released system vs base fixed control的完整系统差异，不作纯动态/compute-matched归因。
- DreamOn min64 canonical raw与accounting完整，但保留1条已恢复的并发显存OOM journal；Fixed64 control failure=`0`，历史journal不覆盖。
- MultiLine min4/min8 full运行，后续arms队列；LR MultiLine Fixed64运行。当前日期Friday, July 31, 2026；Frozen test=`sealed/0`。

## 2026-07-31 Baseline Closure Execution Status

- 权威分支：`codex/ccfa-execution-sprint-v1@6195157`（DreamOn result commit 的 parent），remote/local一致，是用户指定 `b42ba303` descendant。Phase 0与既有 adapters/manifests不重做。
- CAL SingleLine：primary vs official_fixed32 same-key macro delta=`+1.898pp`，CI=`[-2.233,+5.759]pp`，row help/harm=`130/96`；CI跨0。Fixed64 sensitivity完成，但不称equal-compute。
- LR-DLLM：唯一标签=`paper-guided, author-unverified reimplementation of LR-DLLM`。SingleLine vs Fixed64 macro delta=`+0.796pp`，CI=`[-6.746,+8.178]pp`，row help/harm=`246/114`；RandomSpan primary row/macro=`18.3784%`；MultiLine primary row=`31.9945%`、macro=`37.1082%`。RandomSpan/MultiLine Fixed64 controls运行中。
- CAL authors’ DAEDAL FIM adaptation：SingleLine dynamic−Fixed8 macro=`+0.410pp`，CI=`[-2.062,+2.734]pp`；MultiLine=`+0.455pp`，CI=`[-1.375,+1.791]pp`。两项CI均跨0，Fixed8不称equal-compute。
- DreamOn：official-source SingleLine min4/8/16/32/64的12-case smoke、resume gates与五个927 full全部完成；paper Lmax128未与source max64混合。
- GPU0 单张H200；2026-07-31T15:20Z LR 两个 controls 运行，外部两进程不抢占，free约79GiB、ECC=`0`。Frozen test=`sealed/0`。
- 不进入M5、PPT、ExecRepoBench final或frozen evaluation。

## 2026-07-31 Official CAL MultiLine 4,990 解盲

- 准确标签：**official-source CAL, initial length 32, on the 4,990-row / 143-cluster project-non-frozen CAL-Rest common subset**。
- integrity：`4990/4990` exact unique，missing/extra/duplicate/error/failure=`0/0/0/0/0`，arm/config/source/evaluator 与 preregistration 精确匹配。
- row Pass@1=`1643/4990=32.9259%`；equal-weight task-macro=`27.8471%`，10,000 cluster-bootstrap 95% CI=`[24.3313%,31.2715%]`。
- total search/decode/forward calls=`76,807/156,841/233,648`；token-forwards=`63,545,173`；mean wall=`3.8762 s/row`；peak memory=`15.42 GiB`。
- 同 4,990 keys 上没有 completed `official_fixed32`，因此不报告 paired delta/help-harm；Fixed64 不称 equal-compute。
- 正式报告：`docs/paper_agent/experiments/20260731_official_cal_multiline_4990_result.zh.md`。下一动作是 SingleLine 838 technical smoke；DreamOn cache blocker 不阻塞 CAL。

## 2026-07-31 External Baseline Closure 术语与协议覆盖

- 当前权威 baseline matrix：`docs/paper_agent/baseline_population_and_protocol_matrix.current.zh.md` / `.json`。
- 历史 `CAL-lite` 当前统一写作 `local uncalibrated short-range selector`；`Dream-Coder primary/simple/offline oracle` 分别写作 `DreamCoder + local uncalibrated short-range selector`、`DreamCoder + local bounded-repair selector`、`reference-length diagnostic`。历史 raw/path 不改。
- 上述本地方法都不是 Fixed64、official CAL、DreamOn 或 LR-DLLM。Fixed64 是标准 fixed-length baseline，但没有实际 matching forward/token budget 时不得称为 CAL/DreamOn/LR-DLLM equal-compute control。
- CAL SingleLine seed-42 Rest∩non-frozen manifest 已 outcome-blind 冻结为 `838 rows/143 clusters`；MultiLine CAL-Rest common 保持 `4990 rows/143 clusters`。frozen test=`sealed/0`。

## 2026-07-29 完成度审计与审批入口

- 完整中文状态报告：`docs/paper_agent/experiments/20260729_experiment_completion_status_and_next_stage.zh.md`。
- 下一阶段待审批 prompt：`docs/paper_agent/prompts/20260729_next_stage_approval_prompt.zh.md`。
- 审计结论：M1--M4 的 148-group formal decisions 均已完成且无人晋级；296/927/selected-only-5079 是按科学 gate 主动停止。official CAL full 完整性为 `4990/4990`、0 missing/error，但 final outcome analysis 待 outcome-blind analyzer freeze。DreamOn GPU reproduction、ExecRepoBench evaluator smoke 未完成；rho-EOS/LR-DLLM 保持协议 blocker。当前没有 GPU 作业，frozen test=`sealed/0`。

## 2026-07-28 Execution Sprint V1 — Authoritative Snapshot

- 权威分支：`codex/ccfa-execution-sprint-v1`。M1--M4 唯一当前状态登记是 `method_portfolio.current.json`；四条 V0 都已 reviewed/not promoted，当前没有 paper primary，frozen controller test=`sealed/0`。
- M1 RandomSpanLight fair full−generic=`-0.68pp`、help/harm=`0/1`；M2 是 `constraints_activated_no_reliable_grouped_advantage`；M3 birth-death−uniform=`-4.05pp`、help/harm=`8/14`，lower-token 但 lower-accuracy。
- M4 必须使用的 `40,632=5,079×8` MultiLine bank 与 RandomSpanLight visible context 匹配=`0/164`，故使用 committed 148-group MultiLine-Core manifest；technical `148×3` passed，fair assembly−best=`-12.84pp`、help/harm=`0/19`。机制 hash 改变存在，但 M4 不进入 296/927/5079、retune 或 fusion；M4 与 M1/M3 不是 apples-to-apples cross-source ranking。
- official CAL 的标签固定为 **official CAL reproduction on the 4,990-case non-frozen common subset**：smoke `12/12`、full `4990/4990`，missing/error=`0/0`。运行期间未读取 partial accuracy，final outcome analysis 尚未打开。
- DreamOn official source `8a0a549` 已 CPU 审计，存在 genuine FIM HumanEval-Infilling dynamic-expansion route，但为 training-based、official full 是 8-GPU，未启动 GPU smoke。rho-EOS `69992ca` 是 completion-only、无 suffix/FIM 或 HumanEval-Infilling evaluator，不得冒充本项目 infilling baseline。
- 当前 H200 空闲、ECC=`0`；所有授权 long runs 已完成。当前 Claim Readiness=`not_ready`：无 paper primary、无 fresh positive method、未完成 external benchmark/complete external baseline pack。

## Canonical CCF-A Route

- 唯一权威路线：`docs/paper_agent/ccfa_master_roadmap.zh.md`；当前动作：`docs/paper_agent/current_action.md`。
- P0 已按当前证据同步；P1 official baseline pack、P2 `6707 spans / 148 base-task clusters` 的 grouped statistics、P4 non-HumanEval real-code evaluation 仍 open。
- 早期 1033 rows 是 development population，不是 held-out；local CAL/CAL-lite 不是 official CAL。
- 四个正式方法为 M1 Abductive Program-State Bridge、M2 Constraint-Homotopy、M3 Birth--Death Canvas Diffusion、M4 Semantic Particle Assembly。Phase 5 只完成 M1-D0/M4-D0/A1 diagnostics。
- 独立 premise diagnostics 可以共享冻结 bank 并行；方法不得 fusion。探索 full 仅受技术完整性 gate，论文 promotion 才使用严格性能 gate。

## Phase 5 H200 shared bank 与 AST/def-use proxy gate（2026-07-12）

- 唯一基线：`45bead22e3d21daa707be724cf2bdcbbf776592a`。
- 状态纠正：此前 approval-service `422` 发生在任何 GPU 进程启动前，正确口径是 `infrastructure_blocked / scientific_pending`，不是科学失败。用户授权 manual launch 后 infrastructure blocker 已解除。
- Candidate bank：`148` 个 allowed cases，base `1332/1332`，deployable `1184`，oracle-ceiling diagnostic `148`；zero missing/duplicate/extra/error/frozen。F2 alpha auxiliary `728/728`，覆盖 `91` 个 reference-verified tasks，同样 zero error。
- F1：平均 unique candidate hashes `4.0`，平均 unique parsable AST hashes `3.3243`；`61` 个 all-fail tasks 中 `6` 个存在 complementary correct semantic units，仅作 diagnostic。
- F2：equivariance AUC 增量 `0.0143`，95% CI `[-0.0550, 0.0829]`，结论为 `f2_equivariance_not_independently_predictive`。
- F3/F4：deterministic combined proxy cross-canvas within-task accuracy `0.6273`；选择相对 fixed64 为 `23/8`、net `+15`，相对 confidence 为 `27/13`、net `+14`，短桶 net 均非负。
- Gate：未满足“相对所有 deterministic baselines 的 grouped-bootstrap delta lower bound 均 >0”；conditional V0 verdict 为 `killed_corrected_within_task_gate_failed`。没有 supervised fallback、heuristic substitution、fusion 或额外生成。
- Frozen test：`sealed`，`test_evaluation_count=0`。
- Phase 5 decision：`iterate`。当前固定 proxy 不能晋升；后续若继续，必须是新的独立预注册机制，不能在本轮 outcomes 上调当前公式。

## Phase 4 泛化审计与论文骨架（2026-07-08）

当前 framing 已转为 `diagnostic-driven mixed paper`，不再继续 Controller V4，也不再在人类 validation split 上调新 policy。Controller V3 route decision 为 `weak_validation_signal_test_sealed`；frozen test 仍为 `sealed`，`test_evaluation_count=0`。

Phase 4 compact artifacts：

- Second-backbone feasibility：`analysis_outputs/second_backbone_feasibility_20260708_phase4_v4/`，verdict `recommended_backbone_available`。推荐 `Dream-org/Dream-Coder-v0-Base-7B`，因为本机 cache、official-canvas runner 和历史 full SingleLine evidence 均存在。
- Second-backbone diagnostic：initial extraction `analysis_outputs/second_backbone_diagnostic_20260708_phase4_v4/` 已由 fresh oracle run `analysis_outputs/second_backbone_oracle_diagnostic_20260708_phase4_fullaccess_v3/` 补齐；结论是 mixed second-backbone evidence，不是 model-agnostic confirmation。
- Second-regime feasibility：`analysis_outputs/second_regime_feasibility_20260708_phase4_v4/`，verdict `blocked_missing_multiline_randomspan_dataset_files`。仓库有 MultiLine/RandomSpan aliases，但本机 `data/` 缺少 loader 需要的 JSONL；后续 synthetic diagnostic 不能替代 official benchmark。
- LR-DLLM final attempt：`analysis_outputs/lrdllm_final_attempt_20260708_phase4_v4/`，verdict `blocked_missing_algorithmic_detail`。没有 protocol-matched official/local Stage I/II adapter，不称为 reproduction。
- Paper skeleton：`paper/diagnostic_mixed_draft/`。

CCF-A readiness 结论：当前可开始正式写作，但不是 positive controller paper，也不是 submission-ready SOTA claim。最需要补的 CCF-A blocking experiments 是 second-backbone fresh oracle diagnostic 或 second-regime minimal diagnostic。

Phase 4 continuation（2026-07-08）：

- Dream-Coder fresh oracle diagnostic 已完成：`analysis_outputs/second_backbone_oracle_diagnostic_20260708_phase4_fullaccess_v3/`。15-case subset 上 primary/control `7/15`，best simple policy `7/15`，oracle-sufficient canvas `14/15`；missed-long oracle recoveries `3`，triggered-long oracle recoveries `3`，short regressions `0`。Qualitative agreement mixed，不可写成 model-agnostic confirmation。
- Second-regime unblock 已完成一次实际尝试：`analysis_outputs/second_regime_unblock_20260708_phase4_continue_v3/` 构造 `synthetic_second_regime_minimal`，18 cases，short/medium/long 各 6；官方 MultiLine/RandomSpan JSONL 仍缺。
- Second-regime minimal diagnostic 已在 synthetic subset 上完成：`analysis_outputs/second_regime_diagnostic_20260708_phase4_fullaccess_v1/`。Control fixed、best deployable cal-lite、oracle-sufficient canvas 均为 `18/18`，canvas-limited fraction `0.0`，deployable gap `0`。该结果是 synthetic unblock/sanity evidence，不是 official benchmark。

## H200 新服务器迁移状态（2026-07-05）

当前状态：`PARTIAL — H200 REPRODUCTION OR CONTROLLER V2 INCOMPLETE`。

Bootstrap artifacts：

- `docs/paper_agent/new_server_h200_bootstrap.zh.md`
- `analysis_outputs/h200_bootstrap_20260705_103617/report.md`
- `analysis_outputs/h200_bootstrap_20260705_103617/environment_manifest.json`
- `analysis_outputs/h200_bootstrap_20260705_103617/copied_artifact_hashes.csv`

Bootstrap verdict：`host_h200_available_sandbox_gpu_hidden`。默认 Codex 沙箱内看不到 `/dev/nvidia*`，所以 sandboxed `nvidia-smi` 失败且 `dllm_env` 中 PyTorch 报告 `cuda_available=false`；approved host/unsandboxed check 中 `nvidia-smi` 正常，H200 空闲，`dllm_env` 报告 `cuda_available=true`、`gpu_count=1`。

Tier 1 H200 core baselines 已完成，compact audit 为 `analysis_outputs/h200_repro_audit_20260707_tier1_v2/`，verdict 为 `h200_material_outcome_drift`。结果：Control `787/1033`，Midcons `794/1033`，Route2 `795/1033`，V6 `796/1033`，Local CAL `769/1033`。Route2/V6 相对旧 A6000 均为 `-6`，CAL 为 `-5`；该 drift 已被研究者接受为新 evidence-base 决策，不再阻塞 Controller V2。

H200 action bank 与 Controller V1 replay 也已完成：

- Action bank：`analysis_outputs/controller_action_bank_h200_20260707_tier1_offline/`，`927` tasks，`4635` action rows，test rows `0`，benefit/harm non-KEEP `193/1237`。
- Controller V1 replay：`analysis_outputs/controller_validation_h200_20260707_v1_replay/`，selected zero-intervention controller，validation `89/127`，wins/losses `0/0`，gate failed，test decision `sealed`。
- Comparison audit：`analysis_outputs/h200_repro_audit_20260707_action_bank_v1/`，old-vs-H200 action-bank outcome agreement `94.95%`，server verdict remains `h200_material_outcome_drift` as reproducibility caveat。
- Material drift triage：`analysis_outputs/h200_material_drift_triage_20260707_material_drift_triage/`，pre-acceptance material drift audit，core public-split flip rows `53`，action-bank flip/label-change rows `267`，row-level test details suppressed。
- Evidence-base decision：`docs/paper_agent/h200_evidence_base_decision.zh.md`。后续 controller、validation、action bank 和论文主表以 H200 rerun 结果为准；A6000 保留为 historical reference。

Phase 3 H200 Controller V2 已完成 train/calibration/validation。Feasibility audit `analysis_outputs/controller_feasibility_h200_20260707_phase3_v2_feasibility/` verdict 为 `mixed_controller_failure`。Controller V2 validation `analysis_outputs/controller_v2_h200_20260707_phase3_v2_validation/` verdict 为 `risk_certification_limited_test_sealed`：`ordinal_only + probe_trace_fused` 是唯一非零信号，validation `90/127`，wins/losses `5/4`，interventions `41`，但 population harm upper95 `7.06%` 且净增仅 `1`，未通过 gate。Frozen test 继续 sealed。

GitHub 状态：SSH deploy key 已生效，`ssh -T git@github.com` 认证成功；`git ls-remote origin refs/heads/codex/risk-controlled-dynamic-rescue` 返回 `2b0662bfe9fdab787a5249dc9cbefea12d683af1`，与本地 HEAD 一致。见 `analysis_outputs/h200_bootstrap_20260705_103617/GITHUB_REMOTE_VERIFICATION.md`。

Frozen test：仍为 `sealed`，`test_evaluation_count=0`。

## Codex Phase 2 frozen controller 更新（2026-07-03）

当前阶段：`Frozen Risk-Controlled Canvas Controller`。

最新 central claim：

> Unknown-length DLLM infilling exhibits two coupled but separable regimes: canvas inadequacy and rescue inadequacy. Missed true-long failures are substantially trigger/canvas-limited, whereas already-triggered failures remain rescue-limited under the current longer-trajectory and trace-remasking action family. The main deployable opportunity is therefore risk-controlled, non-oracle prediction of when and how much to expand.

中文：unknown-length DLLM infilling 至少有 canvas inadequacy 与 rescue adequacy 两个耦合但可分离的 regime。missed true-long failures 在 oracle-sufficient canvas 下有明显可恢复空间；already-triggered failures 在当前 E/F/G action family 下仍然 rescue-limited。当前可部署机会是风险受控、非 oracle 地预测何时扩展以及扩展到多长。

Phase 2 compact artifacts：

- C/E/F/G attribution：`analysis_outputs/oracle_canvas_attribution_20260703_phase2_attr_v2/report.md`
- frozen protocol/test lock：`docs/paper_agent/frozen_controller_protocol.zh.md`，`analysis_outputs/frozen_controller_20260703_phase2_freeze/test_lock.json`
- deployable action bank：`analysis_outputs/controller_action_bank_20260703_phase2_bank_merged/report.md`
- controller validation：`analysis_outputs/controller_validation_20260703_phase2_controller_validation_v3/report.md`
- LR-DLLM audit/sanity：`docs/paper_agent/lrdllm_protocol_audit.zh.md`，`analysis_outputs/lrdllm_same_protocol_sanity_20260703_phase2_lrdllm_sanity/`

核心结果：

- C already recovers `29/89` hard cases; E/F/G add only `2` incremental hard recoveries over C.
- Missed failed-long recoveries under oracle-sufficient canvas：`31/56`; triggered failed-long recoveries：`0/33`。
- Action bank covers train/calibration/validation only：`927` tasks × `5` actions = `4635` rows; test remains sealed.
- Validation oracle action-bank upper bound：`104/127 = 81.89%` with `14` wins and `0` losses.
- Current logistic controller cannot pass calibration risk control: no nonzero-intervention point satisfies 5% harm upper bound.
- Validation-selected controller is zero-intervention: `90/127 = 70.87%`, equal to V6, `0/0` wins/losses.
- Frozen test was not run: `test_status=sealed`, `test_evaluation_count=0`.
- LR-DLLM verdict：`protocol_mismatch_blocked`; no full run.

Controller verdict：`no_validation_signal_test_sealed`。这不是 deployable success；它是一个受控 negative result，说明当前 inference-visible logistic controller 无法安全选择 action-bank 中的恢复空间。

## Codex Phase 1b distinct-candidate ceiling 更新（2026-07-02）

Codex 已在 `codex/risk-controlled-dynamic-rescue` 完成 Phase 0 审计、Phase 1 action-ceiling dry-run scaffold、严格限定的 3-case A/B/C/D GPU pilot、旧 pilot action-equivalence 审计，以及 Phase 1b distinct-candidate generation ceiling pilot。审计记录见 `docs/paper_agent/codex_repository_audit.zh.md`，最新交接见 `docs/paper_agent/codex_handoff.latest.zh.md`。

审计结论：`paper-agent-overnight` 是当前最新研究分支，领先默认 `main` 26 个 commits；V6 `802/1033` 是当前 LLaDA-Base 最高 full result，但只是 selector polish；V7/V8 是全局比例放长路线负结果；下一步最有决策价值的是 small, pre-registered true-long action-ceiling matrix，而不是继续参数 sweep。

Phase 1 dry-run scaffold：`experiments/action_ceiling/action_ceiling_matrix.py`，dry-run 输出 `analysis_outputs/action_ceiling_20260702_dryrun/report.md`。Dry-run 覆盖 `9` 个 cases、`36` 个 planned actions，case pool 为 positive controls / triggered failed-long / missed failed-long；其中 `25+` cases 为 `6` 个。

Strict 3-case GPU pilot：`analysis_outputs/action_ceiling_20260702_3case_pilot_gpu/pilot_report.md`。Verdict 为 `positive_control_only`：`116/L0` replay A=fail/B=pass 且 C/D pass；`85/L0` 与 `113/L3` 在 A/B/C/D 下均 fail。Determinism check 通过，historical replay mismatch 为 `[]`。后续 action-equivalence 审计 `analysis_outputs/action_ceiling_20260702_3case_pilot_gpu/action_equivalence.md` 显示旧 D `steps96` 与 C 在三例中输出等价，因此不再把单纯增加 step budget 当作有效新 action。

Phase 1b distinct-candidate pilot：`analysis_outputs/distinct_candidate_ceiling_20260702_phase1b_distinct_pilot/pilot_report.md`。Verdict 为 `candidate_diversity_without_correctness`。Action-distinctness gate 在 `85/L0` 通过，因为 E 禁用 early commit 后确实执行更多 forward、F remasked `4` 个 token 并执行 refinement；但 `85/L0` 最终 hash 仍与 C 相同并保持 `SyntaxError`。正式三例中，`116/L0` C/E/F 三个 seeds 全 pass 且只有一个 hash；`85/L0` C/E/F 三个 seeds 全 fail 且只有一个 hash；`113/L3` 的 E 产生第二个 hash，但 C/E/F 三个 seeds 全为 `UnitTestFailure`。没有 non-positive-control correct candidate，不建议扩展当前 generation family 到 9 cases 或 full benchmark。

## 当前研究目标

将当前 DLLM 代码 infilling 项目推进为有竞争力的 CCF-A 论文：把已有 LCAL/LCAS 经验进展转化为有原则的 length-control 贡献，并配套可复现实验证据。

## 当前 central claim

DLLM 代码 infilling 的 inference-time length control 不能简化为单一长度预测问题。当前最可信的主张是：保守长度控制与 selective rescue 可以低风险修复一部分 medium/near-long under-selection；但对 true-long cases，length sufficiency is necessary but often not sufficient，剩余失败同时受 trigger recall、rescue generation quality、candidate selection 和 backbone capability 约束。

术语口径：文档中的 previous/local baseline 或 local control 是本项目早前跑出的用户自有方法/控制版本，不是 CAL、LR-DLLM 或 DreamOn 方法的本地复现。论文报告值应与“我们之前的方法”和“当前方法”放在同表比较，但列名必须区分。

## 当前实验方案版本

当前处于 Phase 1b：`Distinct-Candidate Generation Ceiling`。上一轮 `positive_control_only` 已被接受；旧 A/B/C/D matrix 不扩展到 9 cases；`96/128` 等单纯增加 step budget 停止作为新 action。Phase 1b 结果为 `candidate_diversity_without_correctness`：当前 E/F 可以产生可审计轨迹变化或个别新 hash，但未在 hard cases 中产生正确候选。下一步不应是 full benchmark，而应分析错误类型或设计更强、预注册、有限的 candidate generator。

`v8`：用户提出的“直接改 CAL-like 公式、让长长度按比例获得更大 reward”已完成 GPU1 sequential full runs。结果为 negative：V8a `786/1033 = 76.09%`，V8b `781/1033 = 75.61%`，V8c `782/1033 = 75.70%`，均低于 current `midcons` `795/1033 = 76.96%`、Route2 precision `len32` `801/1033 = 77.54%` 和 V6 short override `802/1033 = 77.64%`。当前 best LLaDA-Base follow-up 仍是 V6 short override。比例思想不能作为全局 scoring reward 继续；若保留，只能作为 under-selection detector / risk guard 下的局部机制。

## 本次会话已完成

- 阅读了 `AGENTS.md`、近期计划、结果报告、run registry、文献记录，以及核心 clean runner/analysis 代码。
- 创建了 `paper-agent-overnight` 分支。
- 确认 GPU 0,1,2,3 已有其他 Python 任务占用；未启动重型 GPU 实验。
- 初始化了双语 `docs/paper_agent/` 研究跟踪结构。
- 新增经过测试的 evidence snapshot builder，并从本地 raw outputs 重新生成当前 A6000 evidence snapshot。
- 新增经过测试的 probe-curve signal audit；它没有找到 strict viable single-feature threshold，并确认当前 outputs 没有保存 stopping traces。
- 使用 `8` 个 focused tests、compile checks、audit regeneration、JSON assertions 和 `git diff --check` 验证了 probe-curve milestone。
- 已进入优雅暂停流程；新增 `docs/paper_agent/pause_checkpoint.current.md`，未启动新的研究或 GPU 实验。
- 以低 token 模式恢复，并将已过期 checkpoint 与当前 strict-split probe diagnostic files 对齐。
- 新增并运行 CPU-only strict-split probe-score diagnostic。它未通过 held-out safety gate，因此当前 probe-curve fields 本身不足以支持 GPU smoke run。
- 恢复后核对 dashboard/checkpoint verification 状态，并对 strict-split diagnostic 完成 fresh focused verification：unit test、py_compile、audit regeneration、JSON assertions 和 `git diff --check` 均通过。
- 已完成用户确认的 `GSAI-ML/LLaDA-8B-Instruct + midcons` full cross-model run；第一次直连 HuggingFace 因网络不可达中断，成功 run 使用 `HF_ENDPOINT=https://hf-mirror.com`。
- 核对 CAL、LR-DLLM、DreamOn 的 source PDFs，并将 literature-backbone rerun matrix 写入 `docs/paper_agent/experiments/20260609_cross_model_literature_backbone_plan.md`。
- 用户批准沙箱外执行后，DreamCoder Base 和 DreamCoder Instruct 2-sample smoke 均通过；随后完成两个 full `1033` sample runs，Base 在 GPU2，Instruct 在 GPU3。
- 通过 `/tmp` 下的本地 Git/LFS checkout 下载/探测 `Dream-org/Dream-v0-Base-7B`，完成 2-sample smoke 后启动并完成 Dream-7B full local same-backbone pair：cal_lite baseline 在 GPU2，LCAL official bounded-repair candidate 在 GPU3。
- 通过已配置 proxy 的 Git/LFS 路径在 `/tmp` 下载/探测 `apple/DiffuCoder-7B-Base`，完成 2-sample smoke 后启动并完成 DiffuCoder-Base full local same-backbone pair：cal_lite baseline 在 GPU2，LCAL official bounded-repair candidate 在 GPU3。
- 通过已配置 proxy 完成 `GSAI-ML/LLaDA-1.5` metadata/API/local-weight probe。该 repo 直连 HuggingFace 比 `hf-mirror.com` 更可靠；6 个权重分片已下载到 `/tmp/llada15_probe_20260609` 并完成 byte-size 校验。
- 完成 `GSAI-ML/LLaDA-1.5` 2-sample smoke pair 和 full local same-backbone pair，使用共享 GPU `2/3`。Baseline 在 GPU2 完成，candidate 在 GPU3 完成；两条日志均 exit `0`，两个输出目录均有 `1033` 个 valid rows 和 `summary.json`。
- 完成 `inclusionAI/LLaDA-MoE-7B-A1B-Base` 下载恢复、local API/weight validation、flash-attn 环境根因排查、2-sample smoke gate 和 full local same-backbone pair。Candidate `801/1033 = 77.54%`，local `cal_lite` baseline `777/1033 = 75.22%`，pairwise `31` wins / `7` losses。
- 在不使用 Superpowers skills、subagents、reviewer discovery 或 Goal tools 的约束下完成 trace-long-rescue Task 1/2/3。Action brief/current action 通过 markdown hygiene；已实现 trace feature extraction、route analysis 和 report renderer；focused verification 通过 `Ran 6 tests` / `OK`、py_compile 和 `git diff --check`。
- 完成串行 Task 4 full trace collection：previous local method trace run 在 GPU `2` 上得到 `769/1033 = 74.44%` 和 `35257` trace rows；current `midcons` trace run 在 GPU `3` 上复现 `795/1033 = 76.96%`，并得到 `35768` trace rows。两条日志均以 `COMMAND_EXIT_CODE="0"` 结束，两个 trace files 均覆盖 `1033` 个 task ids。
- 完成 Task 5 offline Route 1/2/3 analysis。Route 1 和 Route 2 在两个 trace sources 上均触发 `0` 行；Route 3 因 single-canvas traces 且 Route 1/2 没有信号，不足以支持 multi-canvas policy cost。
- 按 `superpowers:executing-plans` 串行实现并运行 CPU-only `trace_feature_audit_v2`。最终输出 `analysis_outputs/trace_feature_audit_v2_20260613_204721`；decision 为 `diagnostic_only`：previous source 有 policy-level 候选，midcons source 只有 diagnostic-only，跨源稳定性不足。
- 在用户确认继续后，用现有 tracked runner `clean_scripts/run_route2_trace_rescue.py` 完成两条 LLaDA-Base Route 2 trace-gated long-rescue full follow-up runs。Broad plateau 为 `801/1033 = 77.54%`，pairwise `7/1/794/231`；precision top1/conf 为 `800/1033 = 77.44%`，pairwise `5/0/795/233`。两条日志均 exit `0`，两个输出均有 `1033` valid rows 和 `summary.json`。
- 按用户紧急要求将 precision `len32` follow-up 切换为 GPU3-only clean full run；GPU1 partial run 在约 `405/1033` 被中断且不作为证据。GPU3-only run 成功完成：`801/1033 = 77.54%`，pairwise `6/0/795/232`，trigger `57`，trigger true-long precision `61.40%`，avg sec including probe `5.4622`。
- 按 Superpowers local fallback 完成 Route2 error analysis Discovery V3 的 CPU-only 诊断。实现 `analysis/route2_error_analysis.py` 和 `tests/test_route2_error_analysis.py`，输出 `analysis_outputs/route2_error_analysis_20260617_165806`。诊断复现 `1033` joined rows、pairwise `6/0/795/232`、`33` triggered failed-long、`56` missed failed-long、`31/33` triggered failed-long rescue length >= oracle；decision 为 `mixed_rescue_quality_and_gate_recall`。本动作未启动 GPU。
- 按用户要求继续 true-long signal search，完成 Discovery V4 literature brainstorm 和 executable plan。新增 `docs/superpowers/specs/2026-06-17-discovery-v4-signal-model-design.md`、`docs/superpowers/plans/2026-06-17-discovery-v4-signal-model-plan.md`、`docs/paper_agent/experiments/20260617_discovery_v4_literature_brainstorm.md`。本动作未启动 GPU。
- 实现并运行 CPU-only `analysis/discovery_v4_signal_audit.py`，测试 `tests/test_discovery_v4_signal_audit.py` 通过 `Ran 5 tests` / `OK`。输出 `analysis_outputs/discovery_v4_signal_audit_20260618_000000`，记录文档 `docs/paper_agent/experiments/20260618_discovery_v4_signal_audit.md`。真实数据 dry run 暴露并修复 `true_long` 和 `triggered_rescue_failure_*` 两类泄漏 candidate；最终 V4 decision 为 `route2_polish_only`，不启动 GPU。
- 按用户要求完成导师汇报材料和 CCF-A readiness 评估。输出 `docs/paper_agent/presentations/20260618_advisor_project_report.pptx`、同名 Markdown/HTML 讲稿，以及 `ccfa_readiness_assessment.zh.md`。结论为 `weak_candidate`：项目有清晰问题和局部正结果，但还未达到 CCF-A submission-ready。
- 完成比例式长度放宽 V7 的 CPU audit、expanded-grid GPU smoke、runner 边界修复、guard smoke 和 clean full run。Clean full 输出为 `outputs_clean/full_v7_prop_widen_expgrid_gridfix_gpu2_20260701_001430`，结果 `792/1033 = 76.67%`，相对 current `midcons` 净损 `-3` tasks；比例 promotion `10` 行但 true-long promotion `0` 行。
- 完成 V8 proportional CAL score 公式级 full runs。三条均在 GPU1 串行完成并写出 `1033` 行和 `summary.json`：V8a `786/1033 = 76.09%`，pairwise vs `midcons` `3/12/783/235`；V8b `781/1033 = 75.61%`，pairwise `7/21/774/231`；V8c `782/1033 = 75.70%`，pairwise `6/19/776/232`。V8c 的 cap 是 reward cap，不是候选长度 hard cap。

## 最新结果摘要

- A6000 control：`787/1033 = 76.19%`。
- A6000 `midcons`：`795/1033 = 76.96%`，相对 same-hardware control 为 `+8` wins、`0` losses。
- Long buckets 仍未改善：`17-24 = 20.73%`，`25+ = 16.13%`。
- Offline long-underestimate sweep 没有从当前 result fields 中找到安全 heuristic rule。
- 最新 snapshot：`docs/paper_agent/evidence_snapshot.md`，由 `analysis/build_paper_agent_evidence_snapshot.py` 生成。
- Probe-curve audit：`4106` 个 thresholds，`0` 个 strict viable；最佳 short-risk 为 `8.70%`，高于 `5%` GPU gate。
- Strict-split probe-score audit：`5` 个 deterministic task-id folds、`24` 个 features、aggregate held-out `63` triggers、`47.62%` true-long precision、`32.97%` failed-long recall、`22.22%` short-risk、`7.94%` current-pass risk；`strict_heldout_pass=False`。
- Verification：早前 probe-curve audit 的 `8` 个 focused tests 通过；strict-split diagnostic 在 2026-06-04 fresh verification 中通过 `Ran 3 tests` / `OK`、py_compile、audit regeneration、JSON assertions 和 `git diff --check`。
- LLaDA-Instruct cross-model run：`815/1033 = 78.90%`，低于同 backbone 历史 LCAS-v3 baseline `817/1033 = 79.09%`。Pairwise：`17` wins、`19` losses、`798` tie-pass、`199` tie-fail。Runtime 从 `6.8661s` 降到 `4.1766s` per sample including probe，但这是 negative transfer evidence，不是 claim upgrade。
- Literature-backbone plan：`docs/paper_agent/experiments/20260609_cross_model_literature_backbone_plan.md`。
- DreamCoder Base smoke：有效沙箱外 smoke 已通过，`2/2`，前两题与 same-backbone baseline 为 `2` tie-pass，avg total sec including probe `3.1439`。
- DreamCoder Instruct smoke：有效沙箱外 smoke 已通过，`2/2`，前两题与 same-backbone baseline 为 `2` tie-pass，avg total sec including probe `3.0555`。
- DreamCoder Base full run：`832/1033 = 80.54%`，高于同 backbone 本地 official-canvas cal_lite baseline `825/1033 = 79.86%`；pairwise 为 `27` wins、`20` losses、`805` tie-pass、`181` tie-fail；avg total sec including probe 为 `3.7763`，baseline 为 `3.7847`。这是小幅 local positive result，但还不是强 claim。
- DreamCoder Instruct full run：`834/1033 = 80.74%`，低于同 backbone 本地 official-canvas cal_lite baseline `848/1033 = 82.09%`；pairwise 为 `21` wins、`35` losses、`813` tie-pass、`164` tie-fail；avg total sec including probe 为 `3.8472`，baseline 为 `3.8657`。这是 negative transfer evidence。
- DreamCoder 文献位置：Base 高于 CAL DreamCoder-Base anchors（`70.2` average、`76.2` best shown），低于 LR-DLLM DreamCoder-7B `81.6`；DreamOn DreamCoder `92.1` 是 training-based 结果。这些是 anchors，不是 protocol-matched claims。
- Dream-7B local pair：candidate `803/1033 = 77.73%`，本地同 backbone cal_lite baseline `802/1033 = 77.64%`；pairwise 为 `28` wins、`27` losses、`775` tie-pass、`203` tie-fail；avg total sec including probe 为 `3.7337`，baseline 为 `3.6494`。这是 near-tie / slight local positive，不是强 claim。
- Dream-7B 文献位置：candidate 高于 LR-DLLM Dream-7B single-line anchor `76.7`；DreamOn Dream-7B `88.6` 是 training-based 且明显更高。这些是 anchors，不是 protocol-matched claims。
- DiffuCoder-Base local pair：candidate `839/1033 = 81.22%`，本地同 backbone cal_lite baseline `838/1033 = 81.12%`；pairwise 为 `25` wins、`24` losses、`814` tie-pass、`170` tie-fail；avg total sec including probe 为 `3.7538`，baseline 为 `3.6562`。这是 near-tie / slight local positive，不是强 bounded-repair improvement claim。
- DiffuCoder 文献位置：本地两条结果均高于 CAL DiffuCoder-Base anchors（`68.0` average、`74.8` best shown），但 DreamOn DiffuCoder-7B `92.2` 是 training-based 且明显更高。这些是 anchors，不是 protocol-matched claims。
- LLaDA-1.5 probe：本地路径 `/tmp/llada15_probe_20260609`；architecture `LLaDAModelLM`；`model_type=llada`；config `mask_token_id=126336`；tokenizer 中 `<|mdm_mask|>` 解析为 `126336`，但 `tokenizer.mask_token` 为 `None`；6 个 shards byte-size 全部匹配，总大小 `16,031,197,144` bytes。这只是 API/download result，不是 pass-rate result。
- LLaDA-1.5 local pair：candidate `818/1033 = 79.19%`，本地同 backbone `cal_lite` LCAS-v3b baseline `817/1033 = 79.09%`；pairwise 为 `18` wins、`17` losses、`800` tie-pass、`198` tie-fail；avg total sec including probe 为 `6.6453`，baseline 为 `5.4224`。这是 near-tie / slight local positive，不是强 claim。Candidate 在 oracle `<=8` 净损失 `6` 个任务，在 oracle `>=13` 合计净增 `+7`，official-repair true-long precision 只有 `10.91%`。
- LLaDA-MoE local pair：candidate `801/1033 = 77.54%`，本地同 backbone `cal_lite` LCAS-v3b baseline `777/1033 = 75.22%`；pairwise 为 `31` wins、`7` losses、`770` tie-pass、`225` tie-fail；avg total sec including probe 为 `10.6107`，baseline 为 `8.7025`。所有 oracle buckets 均为正增益或持平：`<=8 +9`、`9-12 +5`、`13-16 +4`、`17-24 +6`、`25+ 0`。这是当前最强 local transfer result，但仍不是 external SOTA。
- LLaDA-Base full trace diagnostics：previous local method trace `769/1033 = 74.44%`、`35257` trace rows；current `midcons` trace `795/1033 = 76.96%`、`35768` trace rows。Route 1/2/3 在 offline accounting 下均未通过 Gate A 或 Gate B；不应创建 route-specific GPU policy runner。
- Trace feature audit v2：final output `analysis_outputs/trace_feature_audit_v2_20260613_204721`，decision `diagnostic_only`。Previous source：`1033` rows、`113` true-long、`96` failed-long、source decision `policy_candidate`；midcons source：`1033` rows、`113` true-long、`91` failed-long、source decision `diagnostic_only`。最有希望的 midcons 候选是 `top1_last <= 0.667969 AND max_remaining_plateau_steps >= 16`，held-out 上 `18` triggers、`9` failed-long、`2` short-risk、`0` current-pass risk，但仍不足以支持 full GPU policy run。
- Route 2 trace-gated full follow-up：baseline `midcons` 为 `795/1033 = 76.96%`。Broad plateau 得到 `801/1033 = 77.54%`，净增 `+6`，但有 `1` 个 loss / short loss；触发 `73` 行，trigger true-long precision `53.42%`。Precision top1/conf 得到 `800/1033 = 77.44%`，净增 `+5`，`0` losses；触发 `57` 行，trigger true-long precision `61.40%`。Precision policy 是更干净的候选，但 oracle `17-24` 仅 `+1`，`25+` 不变，不能宣称 true-long 已解决。核心诊断：`91` 个 baseline failed-long rows 中，Broad 触发 `39` 但只救回 `2`，Precision 触发 `35` 但只救回 `1`。
- Route 2 precision len32 GPU3-only follow-up：output `/home/shx/projects/dllm_infilling/outputs_clean/full_route2_trace_rescue_precision_top1_conf_len32_gpu3_20260614_010516`；`801/1033 = 77.54%`，净增 `+6`，pairwise `6/0/795/232`，trigger `57`，trigger true-long precision `61.40%`，avg sec including probe `5.4622`。Bucket net 为 `<=8 +2`、`9-12 +2`、`13-16 0`、`17-24 +2`、`25+ 0`；triggered `25+` 为 `0/11` pass。解释：低风险小幅正收益，但仍没有解决 `25+` true-long。
- V6 short override：`802/1033 = 77.64%`，是当前 LLaDA-Base follow-up 中最高 full-run pass count；相对 Route2 precision len32 为 `1` win / `0` losses / `801` tie-pass / `231` tie-fail。解释：这是小幅 selector polish，不是 long-length 根本解决。
- V7 proportional widening：output `/home/shx/projects/dllm_infilling/git_workspace/outputs_clean/full_v7_prop_widen_expgrid_gridfix_gpu2_20260701_001430`；`792/1033 = 76.67%`，相对 current `midcons` `795/1033 = 76.96%` 为 `-3` tasks，pairwise `1/4/791/237`。比例放宽 promotion `10` 行，true-long promotion `0`，short promotion `1`，long-bucket win `0`，short-bucket loss `2`；promoted rows 平均长度绝对误差从 `1.1` 恶化到 `6.9`。解释：当前比例放宽参数不成立，不能作为主线。
- V8 proportional CAL score：outputs `outputs_clean/full_v8a_propcal_beta002_gpu1_20260701_102654`、`outputs_clean/full_v8b_propcal_beta004_gpu1_20260701_120525`、`outputs_clean/full_v8c_propcal_beta004_cap32_gpu1_20260701_134849`；三条 full 结果分别为 `786/1033 = 76.09%`、`781/1033 = 75.61%`、`782/1033 = 75.70%`。Pairwise vs `midcons` 分别为 `3/12/783/235`、`7/21/774/231`、`6/19/776/232`；short losses 分别为 `7/13/11`，long wins 分别为 `2/3/2`。解释：公式内比例奖励确实会增加少量 long wins，但伤害 short/medium 更明显；V8 是全局比例放长路线的负结果。
- Phase 1 action-equivalence audit：output `analysis_outputs/action_ceiling_20260702_3case_pilot_gpu/action_equivalence.md`；`116/L0` 与 `85/L0` 的 B/C/D hash-equivalent，`113/L3` 的 A/B hash-equivalent、C/D hash-equivalent。解释：旧 D `steps96` 配置上不同但输出等价；必须区分 `candidate_level_canvas_effects` 与 `pass_level_canvas_effects`，不能把“无 pass improvement”写成“canvas 没改变生成”。
- Phase 1b distinct-candidate ceiling：output `analysis_outputs/distinct_candidate_ceiling_20260702_phase1b_distinct_pilot`；verdict `candidate_diversity_without_correctness`。Unique hashes：`116/L0 = 1`、`85/L0 = 1`、`113/L3 = 2`。C/E/F seeds `0,1,2` 只在 positive control pass；`85/L0` 保持 `SyntaxError`，`113/L3` 保持 `UnitTestFailure`。解释：当前 runner 有有限 trajectory exploration space，但 hard cases 无正确候选；不建议扩展当前 generation family。
- Route2 error analysis Discovery V3：output `analysis_outputs/route2_error_analysis_20260617_165806`；report `analysis_outputs/route2_error_analysis_20260617_165806/report.md`。它确认 Route2 的 `6` 个 wins 均来自 triggered rescue，但 `33` 个 triggered failed-long 中 `31` 个 rescue length 已经 >= oracle，同时还有 `56` 个 failed-long rows 未触发。结论：不要盲目加长 canvas；下一步应同时查 rescue generation/selection quality 和 probe-trace fusion gate recall。
- Discovery V4 design：spec `docs/superpowers/specs/2026-06-17-discovery-v4-signal-model-design.md`；plan `docs/superpowers/plans/2026-06-17-discovery-v4-signal-model-plan.md`。V4 不再把问题看成单 feature 枚举，而是 risk-controlled action selection：`MissedLongHead` 找 missed failed-long 的 probe-trace fusion signal，`RescueQualityHead` 解释长度足够仍失败的 triggered rows，最后由 Policy Distillation 生成可审稿的 training-free rule/action。
- Discovery V4 signal audit：output `analysis_outputs/discovery_v4_signal_audit_20260618_000000`；report `analysis_outputs/discovery_v4_signal_audit_20260618_000000/report.md`；decision `route2_polish_only`。Joined rows `1033`，true-long `113`，baseline failed-long `91`。Best non-leaking candidate `broad_len24_triggered >= 1` 触发 `73` 行、missed failed-long `4`、triggered rescue-failure `33`、short risk `10`、current-pass risk `1`、true-long precision `0.534`、stable folds `3/5`，因此 reject。结论：不要从 V4 audit 直接启动 GPU full run。

## 关键方案调整

- 将 LLaDA-Base `midcons` 视为真实的 short/medium checkpoint，而不是完整解决方案。
- 将 LLaDA-Instruct `midcons` 视为 negative transfer evidence。
- 在定义更强 signal 前，停止把 GPU 投入当前 official-CAL true-long trigger family。
- 优先从当前 outputs 做 probe-curve multivariate/learned scoring；trajectory diagnostics 需要 trace-enabled smoke run。
- 将第一个 simple strict-split linear probe score 视为 negative evidence，而不是 candidate GPU policy。
- 将 trajectory features、learned length classification、DreamOn-style dynamic canvas control 或 LR-DLLM-style length regularization 提升为下一阶段 paper-level 方向。
- 将未来 GPU 实验限制在卡 `2,3`，并采用等待而非中断已有任务的方式。
- 将 Route 2 precision policy 记录为“paper-cleaner incremental positive evidence”，而不是新的最终主方法；broad policy 只作为更激进但有 short-loss 风险的对照。Route2 error analysis V3 进一步确认：当前问题是 rescue generation/selection quality 与 gate recall 的混合瓶颈，而不是单纯 rescue length 不够。V4 将下一步从“找一个 feature”升级为“找稳定 slice/action signal 并蒸馏成 rule”。

## Workflow / Skill Status

| Workflow / Skill | Status | Evidence | Output files | Notes |
|---|---|---|---|---|
| gstack `/office-hours` | completed | `research_design.initial.*.md` 和 `research_design.current.*.md` 包含 research community/user、need、minimum publishable contribution；日志 `2026-05-31 12:39 CST` 记录初始化 paper-agent documents | `docs/paper_agent/research_design.initial.en.md`, `docs/paper_agent/research_design.initial.zh.md`, `docs/paper_agent/research_design.current.en.md`, `docs/paper_agent/research_design.current.zh.md` | 没有单独 CLI transcript；完成依据是产出的 research design docs |
| gstack `/plan-ceo-review` | completed | `research_design.current.en.md` 的 `CEO-Style Stress Review` 覆盖 novelty、importance、reviewer appeal、scope、central claim、weakest assumption 和 CCF-A realism | `docs/paper_agent/research_design.current.en.md`, `docs/paper_agent/research_design.current.zh.md` | 结论：当前还不是 CCF-A claim，但有可推进 foothold |
| gstack `/plan-eng-review` | completed | `experiment_plan.current.en.md` 的 `Engineering Review Summary`、datasets、baselines、metrics、ablations/kill criteria/compute budget/reproducibility sections | `docs/paper_agent/experiment_plan.current.en.md`, `docs/paper_agent/experiment_plan.current.zh.md`, `docs/paper_agent/experiment_plan.history.en.md`, `docs/paper_agent/experiment_plan.history.zh.md` | 当前版本为 `v3` |
| Superpowers `brainstorming` | not_started | no evidence found | none | 当前方向由 gstack-style research design 和 experiment plan 承接；下次若改变 spec，应先运行 |
| Superpowers `writing-plans` | completed | 当前上下文显示已读取该 skill；`experiment_plan.current.*.md` 和 history 给出可执行计划 | `docs/paper_agent/experiment_plan.current.en.md`, `docs/paper_agent/experiment_plan.current.zh.md`, `docs/paper_agent/experiment_plan.history.en.md`, `docs/paper_agent/experiment_plan.history.zh.md` | 没有另建 Superpowers plan 文件 |
| Superpowers `systematic-debugging` | completed | 2026-06-04 verification 中第一次 JSON assertion 使用了错误 schema path；检查 audit JSON 和脚本后确认真实 path 为 `cross_validation.aggregate_heldout` | `docs/paper_agent/current_action.md` | Root cause 是 assertion 命令写错，不是 audit metrics 改变 |
| Superpowers `verification-before-completion` | completed | 日志 `2026-05-31 21:47 CST` 和 `2026-05-31 22:11 CST` 记录早前 probe-curve audit verification；2026-06-04 fresh strict-split verification 记录 unit test、py_compile、audit regeneration、JSON assertions、`git diff --check` | `docs/paper_agent/current_action.md`, `docs/paper_agent/paper_agent_dashboard.zh.md`, `docs/paper_agent/probe_curve_split_score_audit.md` | 关键验证：probe-curve audit `Ran 8 tests` / `OK`；strict-split diagnostic `Ran 3 tests` / `OK` 且 `strict_heldout_pass=False` |
| Superpowers `requesting-code-review` | blocked | 日志 `2026-05-31 21:47 CST` 记录 no independent Task/subagent reviewer tool visible；使用 local diff review + fresh tests 作为 fallback | `docs/paper_agent/overnight_log.en.md`, `docs/paper_agent/overnight_log.zh.md` | 独立 reviewer 未完成；风险已记录 |

## 当前最大风险

当前提升幅度较小且 heuristic 色彩较强；除非下一阶段产生有原则的 long-length control 或强 cross-model/protocol-matched validation，否则不足以支撑 CCF-A 贡献。

## 下一步计划

1. 不扩展当前 Route2-based generation family 到 9 cases 或 full benchmark。
2. 对 `113/L3` 的 C/F hash 与 E hash 做 compact diff/error analysis，并定位 `85/L0` 固定 `SyntaxError`；负结果也要记录。
3. 若继续 true-long recovery，必须先设计更强但有限、预注册的 candidate generator；不能继续只加 steps、seeds 或局部 if-rule。
4. 启动 grouped split protocol，为后续 risk-controlled controller 留出 calibration/frozen validation/final held-out evaluation。
5. 任何 GPU 前必须写新 action brief、success/kill criteria，并确认不会干扰他人任务。

## 需要用户决策的问题

目前没有正在运行的 GPU 实验需要接管。Phase 1b 不支持继续当前 generation family 的 9-case expansion。下一步需要研究者决定：是先做 hard-case error analysis，还是批准一个新的、预注册的 candidate generator；同时建议尽快建立 grouped split protocol。


## 2026-10-13 三起点现有头零训练迁移（追加节点）

- 主控分支 `codex/dreamon-zero-training-transfer-20261013`，隔离工作树 `.worktrees/dreamon-zero-training-transfer-20261013`；从核查提交340170ce创建，原dirty产物未改。
- A/B/C按用户明确授权并行来源/CPU适配；所有GPU只由主控串行持锁，合计12GPU作业小时，新账本 `analysis_outputs/zero_training_transfer_20261013/controller/gpu_budget.json`。历史诊断约0.802h只保留历史成本，不充抵/扩大本轮12h。
- 已保全DreamOn十组10330行无损gzip，完整性passed，来源头CPU strict加载全参数/屏蔽列passed。普通token与三个Base兼容，Base没有expand/EOS删除语义。
- DreamCoder原始Base辅助正在运行；tmux `zero_transfer_dreamcoder_20261013`，Python PID832663，脚本 `scripts/run_zero_training_transfer_dreamcoder_20261013.sh`，输出 `analysis_outputs/zero_training_transfer_20261013/dreamcoder_base/`。先固定16行检查，通过且估时预算可容纳再全量8264行。共享GPU只计成本，不测正式加速比。
- Dream和DiffuCoder对应DreamOn权重尚未找到可验证公开地址；Base原/tmp缓存失效，精确revision已定位并在恢复权重，GPU检查仍pending，不能把CPU兼容当评测完成。
- 无训练、新封存测试、K4或新头；后续重建准备只写文档 `docs/paper_agent/transfer_20261013/future_training_preparation.md`。当前恢复入口和行动说明见同目录controller_action.md；旧结论与旧思维导图未覆盖。


### 2026-10-13 DreamCoder固定64技术检查通过并进入全量

固定16条×8配置=128检查完成；A/B无头与官方局部K/顺序补丁参考token IDs一致，无非法输出或剩余mask，C/D同类同秩λ1二次抽样路径。预计全量13889.316秒（3.858h），1.5余量20833.974秒（5.787h），在本轮12h累计预算内；质量正负均继续8264行，不按smoke正确率筛选。PID832663，manifest代码475ea4c，当前已进入running_full。另两Base仍下载恢复中；缺失DreamOn主表不以Base替代。


### 2026-10-13T11:06:06.692706+00:00 用户要求停止持续监督，保留已启动测试

当前是零训练迁移测试，不是训练；主模型/Markov头均冻结。DreamCoder固定64完整8264行矩阵在服务器tmux `zero_transfer_dreamcoder_20261013` 运行，Python PID 832663，当前 983/8264，本轮累计GPU成本 0.5419h。按16条技术检查全量估计 3.86h（不是承诺）；共享负载会变化。用户电脑将断网，明确无需继续监督；只停止本轮只读monitor，未停止GPU作业。不会新增GPU作业/训练/下载。

脚本自身仍有全局12h预算、技术错误退出、SQLite去重恢复、完成后本地配对分析与exit.json。当前脚本不会自动commit/push最终结果；用户回来后读取输出、做完整性审计、更新最终报告并focused commit/push。Dream和DiffuCoder下载阻塞、GPU未运行。恢复时先读 `analysis_outputs/zero_training_transfer_20261013/controller/user_disconnect_checkpoint.json`、目标run_manifest/progress/exit及全局gpu_budget；不要重跑既有DreamOn。


## 2026-10-14 最终交付追加：DreamCoder Base零训练迁移完成，其余两路阻塞

- DreamCoder原始Base固定64辅助矩阵8264/8264行，1033/164开发人口、seed42；2026-10-13 14:06 UTC退出0，技术检查/完整性通过，缺失/重复/技术失败/未恢复错误均0。全部SQLite payload与压缩逐行证据一致，输出均合法、64词元且无残mask。生成代码475ea4cea6e2a5caee0bc188df50d262083ac154；当前通用runner后续适配不影响这些已存行。
- global A/B/C/D=596/469/465/486；frontier=592/362/387/482（均/1033）。D−C净+21/+95，帮助/伤害57/36、169/74；行加权Δ=+2.03pp [0.31,3.69]、+9.20pp [6.54,11.86]，164题等权区间也均高于0。支持本辅助目标上的学习修正可迁移，不是三份DreamOn主线验证完成。
- C−B净−4/+25；D−B净+17/+120，global D−B区间含0，frontier总增益不能全部归因学习。D−A两顺序均−110（−10.65pp），头只部分恢复K2质量损失，未追平K1。长度可能影响结果，本轮未作长度归因。
- 本轮共享H200作业成本3.541866h/12h，无正式加速比；GPU评测进程已退出。旧DreamOn十组10330行完整保留复用，只算自身校准；Dream/DiffuCoder对应DreamOn本轮未找到可验证公开权重，原始Base下载阻塞且GPU未运行，质量未知。
- 完整证据：analysis_outputs/zero_training_transfer_20261013/dreamcoder_base/{per_case.jsonl.gz,summary.csv,paired_comparisons.csv,run_manifest.json,smoke_checks.json,integrity_audit.json,delivery_verification.json,exit.json}；SQLite/日志/背景负载原始数据本地保留。总报告docs/paper_agent/transfer_20261013/report.zh.md。
- 决策：本轮完成或明确阻塞后停止。不重试下载、不启动GPU、训练、调参/K4/隐藏状态头或新测试集。单生成种子、重复开发人口的区间不等于独立测试泛化。以后取得另两份DreamOn可靠权重，或根据证据决定重建/逐模型训练，均等待用户下一轮研究决定。


### 2026-10-14T02:14:14.839450+00:00 最终发布状态追加

最终结果与完整紧凑证据已提交 `8d06cb65583fa21549580713e01ffdd6d33eeb9f`。GitHub visibility: `local_only_not_pushed`；SSH22/443均连接超时，HTTPS非交互尝试无可用用户名/凭据，三次有界尝试均失败。最后确认已推送HEAD为585b6f3（历史确认，不代表当前远端状态）。当前本地报告/全部8264行证据和统计完整，评测不受影响。没有启动新GPU、训练、下载或持续监督；停止发布重试，待网络/凭据恢复后可将当前分支普通push，不force、不重做评测。

## 2026-10-14 K4/多行单会话有限队列

本轮已授权A DreamOn单行K4、B DreamCoder Base固定64单行K4、C DreamOn多行global K2，逻辑上限37722，seed42，冻结权重无训练。CPU修补错误审计和迁移可移植证据已保存；Base8264逐行复算global596/469/465/486、frontier592/362/387/482，完整1033人口，无K2重跑。完整5815多行与1033单行按官方normal loader取得，逐ID/字段等于loubnabnl test缓存，共享164题、旧test_lock不读不改。K4链路径与旧K1/K2回归CPU54项通过。历史A4候选2052行，14行因共享扩展边界修复重生成；frontierA/B逐轮等价后允许1033逻辑别名。证据/恢复入口analysis_outputs/k4_multiline_20261014_v1/recovery.zh.md。后台自动16行smoke→全量→官方评测→核验/分析→归档/提交推送；网络失败保留本地提交，不影响本地运行。最终状态以completion_matrix.json为准，不把启动写成全量完成。

2026-10-14T04:00:28Z 队列已实际启动：tmux dreamon_k4_multiline_20261014_v1，controller PID3561967，首个GPUworker PID3561970；固定16行技术smoke自动进入全量。完整状态/恢复命令见本轮launch.json与recovery.zh.md。实现提交3b08182；旧迁移bf62fdf，审计最新63a8f7d。网络推送尚未成功核验，不声称已上传。

2026-10-14 A固定16行128技术配置通过，frontier A/B逐轮等价16/16、历史复用核验通过，自动进入全量；首次新分支push成功（3b08182），其后提交与旧分支推送远端核验另存publication_initial_20261014.json。

## 2026-10-14 批次A自动队列记录

状态complete；评分8264；新生成5179，复用2052，别名1033。证据analysis_outputs/k4_multiline_20261014_v1/A/report.zh.md。未通过技术阶段的配置保留事务恢复点；普通评分失败不触发重生成。单worker继续下一独立阶段，无训练。

## 2026-10-14 批次B自动队列记录

状态complete；评分6198；新生成6198，复用0，别名0。证据analysis_outputs/k4_multiline_20261014_v1/B/report.zh.md。未通过技术阶段的配置保留事务恢复点；普通评分失败不触发重生成。单worker继续下一独立阶段，无训练。

## 2026-10-14 批次C自动队列记录

状态complete；评分23260；新生成23260，复用0，别名0。证据analysis_outputs/k4_multiline_20261014_v1/C/report.zh.md。未通过技术阶段的配置保留事务恢复点；普通评分失败不触发重生成。单worker继续下一独立阶段，无训练。

## 2026-10-15 并行扩删坐标修补 v2（追加）

基线dbdd0bd，独立分支codex/dreamon-structure-coordinate-fix-20261015-v1，旧v1输出不动。CPU完整重放37722行：37596逐轮画布等价，126首分歧（A/global原生37；C/global链无头B28、零头C28、训练头D33），未知0，多行配对并集38。冻结清单筛选不看passed；技术smoke在冻结后按预定规则覆盖旧通过/失败。CPU77项含最小反例、预算/截断、边界、旧K1/链K4/frontier/Base原生回归及分组bootstrap公式通过。下一步一次可恢复队列，GPU0等待32GiB空闲，smoke→126行补验→全人口表/修补与学习分开配对→归档推送退出。恢复analysis_outputs/structure_coordinate_fix_20261015_v2/recovery.zh.md。无思维导图修改、新采样适配器或候选四头实现/训练。

## 2026-10-15 并行扩删坐标补验 v2 自动完成记录

状态complete；新生成126，有证明复用37596；修补评分救回/改错5/2。证据analysis_outputs/structure_coordinate_fix_20261015_v2/report.zh.md。旧v1表不改，旧单行K2仅历史参照，修补贡献与学习贡献分开；无思维导图修改或后续四头训练。

## 2026-11-16 有限阈值轨迹诊断（已完成）

- 5168自然路径、2920逻辑分叉、64教师、54从头种子全部完成；114初步对照、106快照、11共同状态、5168原入口详细复核、同64状态数值复核、28CPU测试和交付审计全部通过。
- 139首个return评分.933616→.963579跨.95，候选不变，单次干预总前向63→3、扩展59→0，八延续稳定。64面板和16专项的候选因子均未激活，交互未识别。
- 126延后/否决首次删除救回但更贵且仍64扩展；80同类操作省计算却损害质量，反对统一结构控制。教师KL/TV更近fresh为48/47个状态，不等于代码正确或概率校准。
- 总主前向108241、物理头33570、记录6.335小时；共享H200 GPU0，无重试、无他人任务干预，不以日志时间宣称加速。执行未完成项无，六条顺序2×2及139 .90无扩展为N/A。
- 分支codex/dreamon-threshold-trace-fork-20261112-v1；回放418e73e、分叉4e48940、技术复核b743a41。仅完成用户有限清单，无训练/阈值搜索/扩大面板/主分支合并。
- [五问与完整报告](../../analysis_outputs/dreamon_threshold_trace_fork_20261112_v1/report.zh.md)、[恢复/证据入口](../../analysis_outputs/dreamon_threshold_trace_fork_20261112_v1/resume.md)；status=delivery_completed、delivery_verification=passed，模型与本任务tmux已退出。
