# Experiment Results

## 2026-12-18 UTC · 单行评分头多行评测完成

S_D 的 33,708 条训练状态全部为单行，旧 KL 头有 182,697/200,000 条训练转移来自跨行。未补训或调阈值。HumanEval 跨行 4,782 个填空中，新头通过 2,404 个，B_9 和 M128 各通过 2,451 个。按 127 题等权，新头低 1.53 个百分点，95% 区间 [−2.62, −0.58]。多通过 25 个、损失 72 个。相对 M128 前向减少 10.03%，共享 H200 上的 127 例平均每批省 26.29 秒。损失集中在 2–7 行，不能确认质量在 1 个百分点容差内，保留 M128。没有开启新训练。

[中文报告](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/report.zh.md) · [训练来源与跨行打分](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/opencoder.zh.md) · [汇总](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/summary.json) · [独立复核](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/verification.json) · [命令](../../analysis_outputs/dreamon_scalar_multiline_20261217_v1/protocol.zh.md)

## 2026-12-17 上海时间 · DreamOn 单分数头 v1 已完成

分支 `exp/dreamon-scalar-confidence-20261216-v1`，基点 `b59d0ca`。共享 H200 NVL 0，DreamOn-v0-7B，HumanEval 单行，固定候选 0.90。真实教师通过 954/1,033，Q 86.588%，R 5,327、J 6,131。按预设规则 TRAIN。只用 OpenCoder 训练和选型，13 条训练曲线，`b8f231b` 预先锁定 S_D、S_D1 和匹配阈值。

首种子 S_D 通过 947/1,033，Q 84.777%，R 5,542、J 0。相对 B_9 救回 2、改错 10，少 494 次 R。对 B_9 和 M128 的 ΔQ 均为 −1.427 [−3.066, −0.305] 个百分点，−1 容差未决。匹配 p、q 对照分别少用 115、140 次 R。每批 164 行相对 B_9 少用 4.517 秒，对 M128 和 K2_9 的整段优势未决。保留 M128，B_9 作质量参照。计时结论限于本次共享窗口。

教师、学生、监督均以 0 退出。16,528 行和 150 组区间独立复算通过。2026-12-17 UTC [服务器复核](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/server_readback.json)通过。78 份检查点复算的 13 个选轮结果全部一致，129,844 个预测无动作差异。10,330 条自主轨迹与原始数据库、4,100 次整段计时与原始日志一致。全套 50 项测试通过，未补训或追加计时。

[中文报告](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/report.zh.md) · [开训决定](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/decision.json) · [OpenCoder 选型](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/opencoder.zh.md) · [逐项明细](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/details.zh.md) · [协议和恢复命令](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/protocol.zh.md) · [复核](../../analysis_outputs/dreamon_scalar_confidence_20261216_v1/verification.json)

## 2026-12-15 DreamOn 第一阶段局部评分

HumanEval 单行，阈值 0.90，单卡 H200 NVL。M128 在 6769 次评分中与 B_9 分歧 31 次。独立生成 955/1033 通过，题等权 86.204%，救回和改错均为 0，前向 6050 次。评分加速 2.738 倍，164 题面板端到端相对 B_9 平均省 0.195 秒，配对 95% 区间为 [0.106, 0.289] 秒。无法确认优于 K2_9。详见[结果和分组](../../analysis_outputs/dreamon_local_score_20261215_v1/report.zh.md)与[协议及命令](../../analysis_outputs/dreamon_local_score_20261215_v1/protocol.zh.md)。

更新时间：2026-07-31 UTC

## DreamOn SingleLine order × parallelism × Markov premise diagnostic（2026-08-23）

- 用户授权的 released-loader `1033` 条 development/full-allowed population，164 task groups；不是 held-out/frozen-test/controller 结果。valid v2=`analysis_outputs/dreamon_singleline_order_parallelism_markov_diagnostic_20260823_v2/`，六臂完成`6198/6198`、0 duplicate/error。
- C1/C2/C4 Pass@1=`951/1033=92.06%`、`901/1033=87.22%`、`814/1033=78.80%`；L1/L2/L4=`942/1033=91.19%`、`877/1033=84.90%`、`713/1033=69.02%`。C1复现历史951参考。
- cluster inference：L1−C1=`-0.93pp`，CI=`[-2.86,+0.97]`；L2−C2=`-2.72pp`，CI=`[-5.98,+0.37]`；L4−C4=`-10.42pp`，CI=`[-13.53,-7.62]`。固定 left-to-right 没有相同 K 的质量优势，L4 显著更差。
- C1 global top-2/top-4 与左连续前缀相同的比例为`89.49%/76.40%`，表明 global selection 通常左侧局部成簇但并非等同左到右。K>1 的实际提交保持明显大于1，不支持“有效并行度必坍缩”的说法。
- Markov：L1 offset 1/2/3 TV mean=`0.103/0.261/0.365`，但本 run 无 reference-direction 与 fresh global promotion oracle 字段；只支持 stale-distribution update opportunity，禁止以此训练 Markov head。完整报告=`analysis_outputs/dreamon_singleline_order_parallelism_markov_diagnostic_20260823_v2/report.zh.md`。

## DreamCoder MultiLine matched controls / execution-only status

- `DreamCoder Fixed4/8/16/32/64 under DreamOn sampling/decoder, MultiLine` 的launcher/test/action/matrix已在`497737e`冻结并push；CPU preflight验证source/checkpoint/evaluator/tokenizer与`5079/148`、`12/12` manifest hashes。
- 五个smoke/resume及五个full均已建立predecessor+60GiB稳定显存门控tmux；尚未产生可解盲full outcome，不报告accuracy。
- 同长度DreamOn dynamic与Fixed control都完整且candidate keys一致后才计算paired delta；不称compute-matched。Frozen test=`sealed/0`。

## DreamOn min64 vs DreamCoder Fixed64 / SingleLine matched-control closure

- DreamOn min64/max64 row/macro=`91.6936/85.1299%`；DreamCoder Fixed64 row/macro=`59.1154/63.9190%`。
- DreamOn−Fixed64 row help/harm=`327/25`；cluster help/harm/tie=`90/7/51`；task-macro delta=`+21.211pp`，95% CI=`[+15.657,+26.692]pp`。
- Fixed4/8/16/32/64 five-control deltas依次=`+58.464/+33.243/+13.943/+19.060/+21.211pp`，CIs全部高于0。same population/source decoder/sampling/seed-key，但checkpoint/training class不同；均为full-system contrast。
- Fixed64 control failure journal=`0`；DreamOn min64 canonical audit通过，但保留1条已恢复的资源OOM journal，strict progress status因此为`audit_failed`。
- 报告：`docs/paper_agent/experiments/20260731_dreamon_dreamcoder_fixed64_paired_result.zh.md`。

## DreamOn MultiLine benchmark-only adapter technical status

- 准确标签：`DreamOn official-source MultiLine reproduction via benchmark-only adapter`；population=`5079/148`，adapter仅改变benchmark loader/manifest/evaluator-row namespace。
- 五个 released-source arms 的12-case smoke和resume no-op全部通过；canonical/outcome full 尚未完成，因此不报告任何MultiLine Pass@1。
- min4 full运行，min8/16/32/64资源队列；不读取partial accuracy。Frozen test=`sealed/0`。

## DreamOn min32 vs DreamCoder Fixed32

- DreamOn min32/max64 row/macro=`91.2621/83.0372%`；DreamCoder Fixed32 row/macro=`63.2147/63.9771%`。
- DreamOn−Fixed32 row help/harm=`286/26`；cluster help/harm/tie=`89/9/50`；task-macro delta=`+19.060pp`，95% CI=`[+13.661,+24.447]pp`。
- same population/source decoder/sampling/seed-key，但 checkpoint/training class不同；是 full-system paired contrast，不是纯动态长度或 compute-matched effect。
- 报告：`docs/paper_agent/experiments/20260731_dreamon_dreamcoder_fixed32_paired_result.zh.md`。

## DreamOn min4 vs DreamCoder Fixed4

- DreamOn min4/max64 row/macro=`88.4574/78.1111%`；DreamCoder Fixed4 row/macro=`25.1348/19.6466%`。
- DreamOn−Fixed4 row help/harm=`590/3`；cluster help/harm/tie=`124/0/24`；task-macro delta=`+58.464pp`，95% CI=`[+53.091,+63.720]pp`。
- same population/source decoder/sampling/seed-key，但 checkpoint/training class不同；是 full-system paired contrast，不是纯动态长度或 compute-matched effect。
- 报告：`docs/paper_agent/experiments/20260731_dreamon_dreamcoder_fixed4_paired_result.zh.md`。

## DreamOn min16 vs DreamCoder Fixed16

- DreamOn min16/max64 row/macro=`90.7228/83.1788%`；DreamCoder Fixed16 row/macro=`73.1392/69.2358%`。
- DreamOn−Fixed16 row help/harm=`194/31`；cluster help/harm/tie=`81/9/58`；task-macro delta=`+13.943pp`，95% CI=`[+9.618,+18.405]pp`。
- same population/source decoder/sampling/seed-key，但 checkpoint/training class不同；是 full-system paired contrast，不是纯动态长度或 compute-matched effect。
- 报告：`docs/paper_agent/experiments/20260731_dreamon_dreamcoder_fixed16_paired_result.zh.md`。

## DreamOn min8 vs DreamCoder Fixed8

- DreamOn min8/max64 row/macro=`90.3991/81.3313%`；DreamCoder Fixed8 row/macro=`60.7335/48.0879%`。
- DreamOn−Fixed8 row help/harm=`286/11`；cluster help/harm/tie=`111/1/36`；task-macro delta=`+33.243pp`，95% CI=`[+28.390,+38.417]pp`。
- 两臂 same population/source decoder/sampling/seed-key，但 checkpoint/training class不同；因此这是 full-system paired contrast，不是纯动态长度或 compute-matched effect。
- 报告：`docs/paper_agent/experiments/20260731_dreamon_dreamcoder_fixed8_paired_result.zh.md`。

## LR-DLLM DreamCoder RandomSpan paired result

- 唯一实现标签：`paper-guided, author-unverified reimplementation of LR-DLLM`。
- Primary row/macro=`18.3784%`，95% CI=`[16.0135,20.7432]%`；same-key Fixed64 row/macro=`33.5135%`，CI=`[30.5405,36.4865]%`。
- Primary−Fixed64 row help/harm=`104/328`；cluster help/harm/tie=`19/107/22`；task-macro delta=`-15.135pp`，95% CI=`[-17.905,-12.365]pp`。
- 该差异明确为负；RandomSpan、SingleLine、MultiLine分别报告，不生成合并Mean。报告：`docs/paper_agent/experiments/20260731_lrdllm_dreamcoder_randomspan_result.zh.md`。

## DreamOn official-source SingleLine completed

- 准确标签：`DreamOn official-source single-H200 reproduction`；source=`8a0a549`，checkpoint=`8ccc7475`，released-source max64/steps256/temp0.2/top-p0.9/entropy/expansion协议。
- min4/8/16/32/64 row Pass@1=`88.4574/90.3991/90.7228/91.2621/91.6936%`；equal-weight 148-cluster macro=`78.1111/81.3313/83.1788/83.0372/85.1299%`。
- 对应95% CI依次为`[72.4789,83.4275]%`、`[75.8913,86.3460]%`、`[78.0777,87.9909]%`、`[77.7295,87.8439]%`、`[80.2582,89.7411]%`。
- canonical rows均为`927/927`，missing/duplicate/error/accounting=`0`。当前无DreamCoder matched fixed controls，不报告paired delta/help-harm；paper Lmax128未执行。
- 报告：`docs/paper_agent/experiments/20260731_dreamon_singleline_result.zh.md`；Frozen test=`sealed/0`。

## Completed paired and cross-dataset baseline results

- CAL SingleLine primary−official_fixed32：row help/harm=`130/96`；cluster=`47/31/65`；task-macro delta=`+1.898pp`，95% CI=`[-2.233,+5.759]pp`。Fixed64 sensitivity完成，但不是equal-compute。
- DAEDAL SingleLine dynamic−Fixed8：row=`54/49`；cluster=`27/26/90`；macro=`+0.410pp`，CI=`[-2.062,+2.734]pp`。MultiLine：row=`97/56`；cluster=`35/15/93`；macro=`+0.455pp`，CI=`[-1.375,+1.791]pp`。
- LR-DLLM DreamCoder SingleLine−Fixed64：row=`246/114`；cluster=`67/38/43`；macro=`+0.796pp`，CI=`[-6.746,+8.178]pp`。RandomSpan primary−Fixed64 macro=`-15.135pp`，CI=`[-17.905,-12.365]pp`；MultiLine primary row=`31.9945%`、macro=`37.1082%`，Fixed64仍运行。
- DreamOn min4/8/16/32/64 smoke、resume与五个SingleLine 927 full全部完成；结果见上节。
- 所有上述paired CI均跨0。Frozen test=`sealed`，`test_evaluation_count=0`。

## External Baseline Concurrent Execution Update

- **official-source CAL, initial length 32, on the 838-row / 143-cluster project-non-frozen SingleLine CAL-Rest subset**：row Pass@1=`52.3866%`；equal-weight task-macro=`41.2711%`，95% CI=`[36.3798%,46.0499%]`；search/decode/total forwards=`13226/25504/38730`，token-forwards=`10548607`，wall=`3105.563s`，peak=`16560579584` bytes。official_fixed32未完成前不报告paired delta/help-harm。
- **paper-guided, author-unverified reimplementation of LR-DLLM on DreamCoder, SingleLine 927/148**：row Pass@1=`72.7077%`；equal-weight task-macro=`60.5238%`，95% CI=`[54.9216%,65.8574%]`；search/decode/total forwards=`35555/9397/44952`，token-forwards=`11288608`，wall=`2631.826s`，peak=`15784173568` bytes。Fixed64未完成前不报告paired delta/help-harm。
- CAL SingleLine primary/official_fixed32：两项smoke=`12/12`、resume no-op通过，两个838 full均运行中；不报告partial outcome。
- `paper-guided, author-unverified reimplementation of LR-DLLM`：12-case technical与64-case mechanism gates通过；DreamCoder SingleLine/RandomSpan/MultiLine primary及SingleLine Fixed64 full运行中；不报告partial outcome。
- **CAL authors’ DAEDAL FIM adaptation — same-decoder Fixed8 control on SingleLine CAL-Rest 838/143**：row Pass@1=`50.8353%`；equal-weight task-macro=`37.5859%`，10,000 cluster-bootstrap 95% CI=`[32.6317%,42.6749%]`；search/decode/total forwards=`0/3817/3817`，token-forwards=`928151`，wall=`1106.634s`，peak memory=`17733972992` bytes。Dynamic arm未完成前不报告paired delta/help-harm。
- DAEDAL SingleLine dynamic与MultiLine dynamic运行中；MultiLine Fixed8已经通过smoke/resume gate并等待显存槽启动。DreamOn checkpoint已缓存，但adapter/protocol freeze尚未完成，无GPU outcome。
- Frozen test=`sealed`，`test_evaluation_count=0`。

## External Baseline Closure Progress（no new GPU outcome）

- CAL MultiLine 4,990 正式绝对结果：row Pass@1=`1643/4990=32.9259%`；143-cluster macro=`27.8471%`，10,000 bootstrap 95% CI=`[24.3313%,31.2715%]`。没有 same-key Fixed32，不报告 paired delta。
- CAL SingleLine 838：adapter/manifest/preflight完成，GPU smoke/full=`0/12,0/838`，无结果。
- LR-DLLM：无作者代码；本地标签固定为 `paper-guided, author-unverified reimplementation of LR-DLLM`。DreamCoder 927/1480/5079 manifests与 adapter preflight完成，但 generation/evaluation=`0`，不报告 Pass@1。
- `CAL authors’ DAEDAL FIM adaptation`：SingleLine 838、MultiLine 4990 dynamic/Fixed8 adapter preflight完成，但 generation/evaluation=`0`，不报告 Pass@1。
- 当前无新 GPU outcome 的原因是外部 GPU PID 占用，不是科学 gate 失败。Frozen test=`sealed/0`。

## Official-source CAL MultiLine 4,990（2026-07-31）

准确标签：`official-source CAL, initial length 32, on the 4,990-row / 143-cluster project-non-frozen CAL-Rest common subset`。这不是完整 5,715-case reproduction，也不代表论文四个 initial lengths 的整表。

- row Pass@1：`1643/4990 = 32.9259%`
- equal-weight 143-cluster task-macro：`27.8471%`
- 10,000 cluster-bootstrap 95% CI：`[24.3313%,31.2715%]`
- integrity：missing/extra/duplicate/error/failure=`0/0/0/0/0`
- search/decode/total forwards：`76,807/156,841/233,648`
- token-forwards：`63,545,173`；mean wall=`3.8762s`；peak memory=`15.42 GiB`
- selected length mean/p50/p90/range=`31.43/32/40/2..77`
- no identical-key `official_fixed32`，因此 paired delta/CI/help-harm 均不报告。

报告：`docs/paper_agent/experiments/20260731_official_cal_multiline_4990_result.zh.md`；grouped artifacts：`analysis_outputs/official_cal_multiline_4990_grouped_20260731_v1/`。

## 跨实验有效性说明（所有后文章节均受此约束）

- 早期 SingleLine `1033` rows 被 V1--V8、Route2、threshold 和 selector 多轮观察，统一视为 development/mechanism-discovery population。`802/1033` 等数值不是 final held-out performance。
- Official second-regime full allowed 的 `6707` 是 span rows，来自 `148` 个 allowed HumanEval base-task groups。行级 pass totals 是描述统计；论文 CI、显著性和样本量必须按 base task 分组。
- HumanEval MultiLine/RandomSpan 仍是 HumanEval 变体，不关闭非 HumanEval 真实软件工程评价缺口。
- Local CAL/CAL-lite 不是 official CAL reproduction。Official CAL、rho-EOS、DreamOn 尚未形成 protocol-matched local baseline pack；LR-DLLM 仍为 code/adapter blocker。
- “oracle canvas 未恢复”只说明当前 action/seed/decoding/budget/evaluator 下未恢复，不证明唯一原因一定是 backbone 或 rescue ceiling。
- Canonical roadmap：`docs/paper_agent/ccfa_master_roadmap.zh.md`。

## Phase 5 H200 完成结果（2026-07-12）

唯一基线为 `45bead22e3d21daa707be724cf2bdcbbf776592a`。此前 `422` 发生在任何 GPU 进程启动前，因此当时状态是 `infrastructure_blocked / scientific_pending`，不是科学失败。用户授权 manual launch 后，H200 进程、显存/利用率、日志和 JSONL 写入均被实际验证。

Full bank 完成：`148` allowed cases，base `1332/1332`（deployable `1184` + diagnostic ceiling `148`），alpha auxiliary `728/728` over `91` verified tasks；zero missing/duplicate/extra/error/frozen。Deployable pass `330/1184`，diagnostic ceiling pass `73/148`。Frozen test 全程 `sealed`，`test_evaluation_count=0`。

F1：mean unique candidate hashes `4.0`，mean unique parsable AST hashes `3.3243`；`61` all-fail tasks 中 `6` 个有 complementary correct semantic units，仅为 diagnostic。F2：equivariance delta AUC `0.0143`，95% CI `[-0.0550,0.0829]`，verdict `f2_equivariance_not_independently_predictive`。

F3/F4 deterministic combined proxy 的 cross-canvas within-task pairwise accuracy 为 `0.6273`；vs fixed64 `23` wins / `8` losses / net `+15`，short net `+5`；vs confidence `27/13` / net `+14`，short net `+3`。但 preregistered gate 要求相对所有 deterministic baseline 的 grouped-bootstrap delta lower bound 均 `>0`，该条件失败：prefix `-0.0735`、token/canvas `-0.0038`、confidence `-0.0516`。

Conditional V0 正式 verdict：`killed_corrected_within_task_gate_failed`。没有 deployable reranker、supervised fallback、heuristic substitution、fusion 或额外 generation。Phase 5 单一 decision：`iterate`。

## Phase 5 启动前历史状态（2026-07-11，superseded）

Fetch 后 verified remote/local starting HEAD 为 `b8ae031cf3b430833613aaf29083535edc0738f6`。主 checkout 的 untracked Phase 4/raw paths 未被修改；Phase 5 使用 clean isolated worktree。

Stage A 已完成。2026-07-12 audit correction 发现原 F3/V0 将 pass-trained OOF logistic score 间接用于 selection，因此原 `outcomes_used_for_selection=false` 不准确。现已拆分：`supervised_probe_diagnostic` 可用 pass labels，但只作信息诊断；deployable `AST/def-use bridge proxy V0` 使用固定 deterministic formula、无 fitted weights、无 outcome/reference fit 或 selection。Authorization 改为 within-task/cross-canvas primary gate、deterministic baseline deltas、paired help/harm 与 short safety。Corrected focused verification 当前为 `18` tests pass，最终 commit 前还会 fresh rerun。

CPU read-only population audit：RandomSpanLight source `164` rows；排除 frozen groups 后 exactly `148` allowed unique groups，frozen intersection `[]`。Length buckets 为 short `22`、medium `40`、long `23`、extreme `63`；12-case smoke 为每 bucket `3`。Stage B rows：smoke `108`、full `1332`（`1184` deployable + `148` diagnostic ceiling）。Strict alpha transform structural pre-verifier eligible `121/148`，canonical verifier 仍需 approved host path 决定实际 F2 auxiliary population。

当时 GPU outcome=`blocked_not_started`。Exact H200 command 在 process launch 前被 approval service 拒绝：`422 Unprocessable Entity: model not found: codex-auto-review`。后续 manual launch 已完成；以顶部 2026-07-12 结果为准。

2026-07-12 corrected retry outcome：correction commit 已先 push；exact command authorized retry 一次，仍为相同 pre-launch `422`。Post-audit confirms candidate rows `0`、running process `0`。这是 `blocked_infrastructure`，不是 method failure。Manual tmux launch artifact：`docs/paper_agent/phase5_manual_h200_launch_20260712.md`。

当时 F1/F2/F3/F4/V0 均 blocked；这些状态已被顶部完成结果取代。Full Semantic Bridge Projection、Homotopy、Birth–Death、Particle Assembly、fusion 仍未实现。Frozen test remains `sealed`, `test_evaluation_count=0`。

上述旧 `blocked` 是 manual launch 前的历史状态，已由本节完成结果取代。

## Phase 4 Generalization And Paper Skeleton（2026-07-08）

本阶段没有继续开发 Controller V4，没有运行 frozen test，也没有在人类 validation split 上继续调 policy。目标是补 CCF-A 所需的泛化可行性证据和论文骨架。

Artifacts：

- Second-backbone feasibility：`analysis_outputs/second_backbone_feasibility_20260708_phase4_v4/`
- Second-backbone diagnostic extraction：`analysis_outputs/second_backbone_diagnostic_20260708_phase4_v4/`
- Second-backbone fresh oracle diagnostic：`analysis_outputs/second_backbone_oracle_diagnostic_20260708_phase4_fullaccess_v3/`
- Second-regime feasibility：`analysis_outputs/second_regime_feasibility_20260708_phase4_v4/`
- Second-regime synthetic diagnostic：`analysis_outputs/second_regime_diagnostic_20260708_phase4_fullaccess_v1/`
- LR-DLLM final attempt：`analysis_outputs/lrdllm_final_attempt_20260708_phase4_v4/`
- Paper skeleton：`paper/diagnostic_mixed_draft/`

| Track | Verdict | Diagnostic run |
|---|---|---|
| Second backbone | `second_backbone_fresh_oracle_completed` | Dream-Coder 15-case fresh oracle: primary `7/15`, simple `7/15`, oracle `14/15`; mixed qualitative agreement |
| Second regime | `second_regime_minimal_diagnostic_completed` | synthetic minimal 18-case fresh diagnostic: control/deployable/oracle all `18/18`; not official benchmark |
| LR-DLLM | `blocked_missing_algorithmic_detail` | no protocol-matched runnable adapter |

Second-backbone recommendation：`Dream-org/Dream-Coder-v0-Base-7B`。本机存在 Hugging Face cache、official-canvas runner 和历史 full SingleLine evidence；最小 subset 成本可控。Fresh oracle-sufficient diagnostic 已完成：primary/control `7/15`，best simple length policy `7/15`，oracle-sufficient canvas `14/15`，missed-long oracle recoveries `3`，triggered-long oracle recoveries `3`，short regressions `0`。Qualitative agreement mixed，因此不能把它写成 model-agnostic central claim 已确认。

Second-regime audit：`HumanEval-MultiLineInfilling`、`HumanEval-RandomSpanInfilling` 和 `HumanEval-RandomSpanInfillingLight` aliases 存在，但本机缺少 `data/` 下对应 JSONL 文件。当前已构造并运行明确标记的 `synthetic_second_regime_minimal`：18 cases，short/medium/long 各 `6`，control fixed、best deployable cal-lite 和 oracle-sufficient canvas 均为 `18/18`。这证明 runner/data unblock 成功，但 subset 太易，不能替代 official second-regime benchmark。

LR-DLLM final verdict：`blocked_missing_algorithmic_detail`。当前只能报告 protocol audit 和 blocker，不能声称 official reproduction 或 local Stage I result。

论文 framing：`diagnostic-driven mixed paper, not positive controller paper`。Central claim 是 canvas-limited 与 rescue-limited regimes 可分离，deployable risk-controlled controller 只有弱验证信号，揭示 oracle upper bound 与安全干预之间的 gap。

## H200 Tier 1 Reproduction（2026-07-07）

H200 core baselines 已完成全量重跑。Compact audit：

- `analysis_outputs/h200_repro_audit_20260707_tier1_v2/report.md`
- verdict：`h200_material_outcome_drift`

| Run | Old A6000 | H200 | Delta | Paired H200 Wins/Losses |
|---|---:|---:|---:|---:|
| Control | `787/1033` | `787/1033` | `0` | `4/4` |
| Midcons | `795/1033` | `794/1033` | `-1` | `4/5` |
| Route2 | `801/1033` | `795/1033` | `-6` | `3/9` |
| V6 | `802/1033` | `796/1033` | `-6` | `3/9` |
| Local same-protocol CAL | `774/1033` | `769/1033` | `-5` | `4/9` |

结论：H200 rerun 结果已作为新的 evidence base；server migration verdict 仍记录为 `h200_material_outcome_drift`。已继续用 H200 当前结果重建 train/calibration/validation action bank、replay Controller V1，并完成 Controller V2/V3 validation。Frozen test 仍为 `sealed`，`test_evaluation_count=0`。

## H200 Action Bank And Controller V1 Replay（2026-07-07）

Artifacts：

- H200 action bank：`analysis_outputs/controller_action_bank_h200_20260707_tier1_offline/report.md`
- H200 Controller V1 replay：`analysis_outputs/controller_validation_h200_20260707_v1_replay/report.md`
- H200 comparison audit：`analysis_outputs/h200_repro_audit_20260707_action_bank_v1/report.md`

Action bank：

| Quantity | Value |
|---|---:|
| task rows | `927` |
| action rows | `4635` |
| train / calibration / validation rows | `3225 / 775 / 635` |
| test rows | `0` |
| pass count | `2506/4635` |
| benefit labels non-KEEP | `193` |
| harm labels non-KEEP | `1237` |
| old-vs-H200 outcome agreement | `94.95%` |

Controller V1 replay：

| Method | Validation Pass@1 | Wins | Losses | Interventions | Notes |
|---|---:|---:|---:|---:|---|
| H200 validation-selected controller | `89/127 = 70.08%` | `0` | `0` | `0` | calibration risk gate forces zero intervention |
| H200 V6 baseline | `89/127 = 70.08%` | `0` | `0` | `0` | same validation pass rate |
| H200 oracle action-bank upper bound | `106/127 = 83.46%` | `17` | `0` | `17` | diagnostic upper bound, not deployable |
| H200 always expand 32 | `57/127 = 44.88%` | `9` | `41` | `127` | unsafe unconditional overwrite |

Controller V1 conclusion：H200 replay reproduces the qualitative negative result. The selected controller is still zero-intervention, gate failed, and test decision remains `sealed`. The later H200 evidence-base decision authorizes Controller V2 despite the recorded material drift.

## H200 Material Drift Triage（2026-07-07）

Artifact：

- `analysis_outputs/h200_material_drift_triage_20260707_material_drift_triage/report.md`

Triage status：pre-acceptance material drift audit, superseded as a stop condition by `docs/paper_agent/h200_evidence_base_decision.zh.md`。

Key facts：

| Quantity | Value |
|---|---:|
| server repro verdict | `h200_material_outcome_drift` |
| H200 evidence-base accepted | `true` |
| H200 material drift blocks Controller V2 | `false` |
| core public-split flip rows | `53` |
| action-bank flip/label-change rows | `267` |
| row-level test details | suppressed |
| frozen test status / count | `sealed / 0` |

Interpretation：H200 drift remains small in absolute pass-count terms but material for Route2/V6/CAL and for action labels. This triage remains auditable reproducibility evidence while preserving test secrecy; it no longer blocks Controller V2.

## H200 Evidence Base Decision（2026-07-07）

研究者已接受当前 H200 rerun 结果作为新的 evidence base。Decision doc：

- `docs/paper_agent/h200_evidence_base_decision.zh.md`

Consequences：

- `h200_material_outcome_drift` 继续保留在 reproducibility/audit 文档中，但不再作为 Controller V2 的停止条件。
- 旧 A6000 结果为 historical reference。
- 后续 controller、validation、action bank、baseline 和论文主表以 H200 rerun 结果为准。
- Frozen test 仍为 `sealed`，`test_evaluation_count=0`。

## H200 Controller V2（2026-07-07）

Artifacts：

- Feasibility audit：`analysis_outputs/controller_feasibility_h200_20260707_phase3_v2_feasibility/report.md`
- Controller V2 validation：`analysis_outputs/controller_v2_h200_20260707_phase3_v2_validation/report.md`

Feasibility audit verdict：`mixed_controller_failure`。

| Quantity | Value |
|---|---:|
| validation recoverable rows | `17/127` |
| validation harmable rows | `67/127` |
| validation action-row benefit/harm | `31/155` |
| best validation recoverability AUC | `0.7342` |
| zero-harm interventions needed for 5% conditional upper95 | `59` |

Controller V2 verdict：`risk_certification_limited_test_sealed`。

| Variant | Feature | Validation | Wins | Losses | Interventions | Gate |
|---|---|---:|---:|---:|---:|---|
| ordinal only | probe only | `89/127` | `0` | `0` | `0` | fail |
| ordinal only | probe trace fused | `90/127` | `5` | `4` | `41` | fail |
| pairwise only | probe only / fused / trace control | `89/127` | `0` | `0` | `0` | fail |
| ordinal + pairwise + harm | probe only / fused | `89/127` | `0` | `0` | `0` | fail |

The only nonzero V2 point gains one pass but has population harm upper95 `7.06%` and does not meet the preregistered primary gate. Frozen test remains `sealed` with `test_evaluation_count=0`。

## H200 Controller V3 Candidate Screen（2026-07-08）

Artifacts：

- Script：`experiments/action_ceiling/controller_v3_candidate_screen.py`
- Output dir：`analysis_outputs/controller_v3_h200_20260708_v3_candidate_screen_v3/`
- Report：`analysis_outputs/controller_v3_h200_20260708_v3_candidate_screen_v3/report.md`
- Top-k curves：`analysis_outputs/controller_v3_h200_20260708_v3_candidate_screen_v3/topk_policy_curves.csv`

All requested V3 families completed on the validation split:

| Family | Best feature/k | Validation | Wins | Losses | Net | Pop harm upper95 | Oracle-win hits | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Family A targeted missed-long | `probe_trace_fused`, `k=15` | `91/127` | `3` | `1` | `+2` | `3.68%` | `5` | fails exploratory due to one `<=8` bucket loss |
| Family B two-stage rejector | `probe_only`, `k=5` | `90/127` | `1` | `0` | `+1` | `2.33%` | `2` | passes exploratory, fails frozen-test gate |
| Family C oracle-win distillation | `probe_only`, `k=5` | `90/127` | `1` | `0` | `+1` | `2.33%` | `2` | diagnostic only |

Selected exploratory route：

- `targeted_missed_long`, `probe_only`, `k=5`
- interventions：`5`
- validation：`90/127`
- wins/losses：`1/0`
- population harm upper95：`2.33%`
- conditional harm：`0/5`，upper95 `45.07%`

Route decision：`weak_validation_signal_test_sealed`。The 7.5% exploratory gate passes for conservative top-k policies, but the stricter 5% frozen-test gate does not pass because no deployable policy gives net `>=2` without short-bucket regression. Frozen test remains `sealed` with `test_evaluation_count=0`。

## H200 Bootstrap Audit（2026-07-05）

本节不是实验结果，也不是 H200 reproduction。它记录新服务器迁移的环境阻塞状态。

Artifacts：

- bootstrap doc：`docs/paper_agent/new_server_h200_bootstrap.zh.md`
- bootstrap report：`analysis_outputs/h200_bootstrap_20260705_103617/report.md`
- environment manifest：`analysis_outputs/h200_bootstrap_20260705_103617/environment_manifest.json`
- copied artifact hashes：`analysis_outputs/h200_bootstrap_20260705_103617/copied_artifact_hashes.csv`
- GitHub verification：`analysis_outputs/h200_bootstrap_20260705_103617/GITHUB_REMOTE_VERIFICATION.md`

Bootstrap verdict：`host_h200_available_sandbox_gpu_hidden`。

原因：当前服务器可在 `/proc/driver/nvidia/gpus/0000:22:00.0/information` 看到 `NVIDIA H200 NVL`。默认 Codex 沙箱内 `nvidia-smi` 失败、`/dev/nvidia*` 缺失、`dllm_env` 中 `torch.cuda.is_available() = false`；但 approved host/unsandboxed check 中 `nvidia-smi` 正常，H200 空闲，`dllm_env` 中 `torch.cuda.is_available() = true`。GitHub SSH auth 和 branch freshness 已恢复。后续 GPU reruns 必须通过 approved unsandboxed/escalated commands。

Frozen test integrity 仍正常：`test_status=sealed`，`test_evaluation_count=0`。

## Codex Phase 2 frozen controller validation（2026-07-03）

本节记录 frozen controller 的 validation 结果，不是 1033-row full benchmark，也不是 held-out test result。Frozen test remains sealed。

Artifacts：

- attribution：`analysis_outputs/oracle_canvas_attribution_20260703_phase2_attr_v2/report.md`
- action bank：`analysis_outputs/controller_action_bank_20260703_phase2_bank_merged/report.md`
- controller validation：`analysis_outputs/controller_validation_20260703_phase2_controller_validation_v3/report.md`
- LR-DLLM sanity：`analysis_outputs/lrdllm_same_protocol_sanity_20260703_phase2_lrdllm_sanity/verdict.md`

Attribution：

| Quantity | Value |
|---|---:|
| hard cases | `89` |
| C oracle-sufficient hard recoveries | `29` |
| C missed failed-long recoveries | `29/56` |
| C triggered failed-long recoveries | `0/33` |
| E/F/G any hard recoveries | `31` |
| refinement incremental over C | `2` |

Action bank：

| Split scope | Tasks | Actions | Rows | Missing |
|---|---:|---:|---:|---:|
| train/calibration/validation | `927` | `5` | `4635` | `0` |

Controller validation：

| Method | Validation Pass@1 | Wins | Losses | Interventions | Notes |
|---|---:|---:|---:|---:|---|
| validation-selected controller | `90/127 = 70.87%` | `0` | `0` | `0` | calibration risk gate forces zero intervention |
| V6 baseline | `90/127 = 70.87%` | `0` | `0` | `0` | same validation pass rate |
| oracle action-bank upper bound | `104/127 = 81.89%` | `14` | `0` | `110` | diagnostic upper bound, not deployable |
| always expand 32 | `56/127 = 44.09%` | `6` | `40` | `127` | unsafe unconditional overwrite |

Verdict：`no_validation_signal_test_sealed`。当前 logistic, inference-visible controller 没有在 calibration split 上找到满足 5% harm upper-confidence budget 的非零干预 operating point；因此 frozen test 未运行，`test_evaluation_count=0`。

## Codex Phase 0 审计说明（2026-07-02）

本轮未新增 pass-rate 结果，也未启动 GPU。Codex 已审计当前结果链、关键 runner 的 gate/action/selector 和可复现性缺口；详见 `docs/paper_agent/codex_repository_audit.zh.md`。

审计后结果口径不变：V6 short override `802/1033 = 77.64%` 是当前 LLaDA-Base 最高 full result；Route2 precision len32 `801/1033 = 77.54%` 是更干净的低风险 rescue 证据；V7/V8 是比例放长负结果；这些仍然都来自同一 `HumanEval-SingleLineInfilling/test` 1033 rows 上的多轮探索，不能替代 held-out controller evaluation。

Phase 1 action-ceiling dry-run 已生成 compact artifacts：`analysis_outputs/action_ceiling_20260702_dryrun/`。这不是新 pass-rate 结果；它只预注册 `9` 个 small-pilot cases 和 A/B/C/D 四类 actions，用于后续区分 canvas ceiling、generation ceiling、selector gap 和 trigger gap。

## Codex Phase 1 3-case action-ceiling pilot（2026-07-02）

输出目录：`analysis_outputs/action_ceiling_20260702_3case_pilot_gpu/`。

运行口径：只运行用户指定的 3 个 task IDs；未扩展到 9 cases 或 full run。C/D 使用 oracle/reference length，只能作为 offline ceiling，不能视为 deployable controller。

复现命令：

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 \
/home/shx/miniconda3/envs/dllm_env/bin/python experiments/action_ceiling/action_ceiling_matrix.py \
  --timestamp 20260702_3case_pilot_gpu \
  --task-ids-csv SingleLineInfilling/HumanEval/116/L0,SingleLineInfilling/HumanEval/85/L0,SingleLineInfilling/HumanEval/113/L3 \
  --max-pilot-cases 3 \
  --execute-pilot
```

Sanity：

- one-case determinism check：`deterministic`，`116/L0` 的 A primary 两次 hash/pass 一致。
- historical replay mismatches：`[]`。
- row_count：`12`，每个 task 含 A/B/C/D。
- cost：sum `55.49s`，avg `4.624s`，P95 `6.724s`；run wall-clock `68.24s`。
- verdict：`positive_control_only`。

| Task | Pool | A primary | B Route2 | C oracle canvas | D oracle canvas steps96 |
|---|---|---|---|---|---|
| `SingleLineInfilling/HumanEval/116/L0` | `positive_control_rescued` | FAIL | PASS | PASS | PASS |
| `SingleLineInfilling/HumanEval/85/L0` | `triggered_failed_long` | FAIL | FAIL | FAIL | FAIL |
| `SingleLineInfilling/HumanEval/113/L3` | `missed_failed_long` | FAIL | FAIL | FAIL | FAIL |

Interpretation：pilot 只确认 positive control pipeline 有效；没有在 triggered failed-long 或 missed failed-long 代表例中发现新的 correct candidate。`85/L0` 的 Route2 len32 已等于 oracle 32，C 与 B 都失败，D steps96 也失败；`113/L3` 使用 oracle-sufficient canvas 44 后仍失败。因此这三例更支持 rescue generation/backbone limitation 的风险，而不是“单纯加足 canvas 就能救回”。这不是统计结论，但足以触发 stop rule：不要自动扩大到 9 cases，需研究者先决定是否换 action family 或接受 negative pilot。

## Codex Phase 1b distinct-candidate generation ceiling（2026-07-02）

输出目录：`analysis_outputs/distinct_candidate_ceiling_20260702_phase1b_distinct_pilot/`。

本轮研究决策：接受上一轮 `positive_control_only`；不扩展旧 A/B/C/D matrix 到 9 cases；停止把 `96/128` 等单纯增加 step budget 作为新 action；改为检查 oracle-sufficient canvas 下，真正不同的生成轨迹是否能产生新候选或正确候选。

预注册文档：`docs/paper_agent/20260702_distinct_candidate_ceiling_action.md`。本轮 F trace-remask 只作为 diagnostic baseline，不是原创性 claim。

复现命令：

```bash
CUDA_VISIBLE_DEVICES=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/home/shx/miniconda3/envs/dllm_env/bin/python experiments/action_ceiling/distinct_candidate_ceiling.py \
  --timestamp 20260702_phase1b_distinct_pilot
```

Action-distinctness gate：

- smoke case：`SingleLineInfilling/HumanEval/85/L0`
- gate：passed
- E early commit disabled：`true`
- E more actual forwards than C：`true`
- F remasked token count：`4`
- F refinement executed：`true`
- hash distinct from C：`false`
- interpretation：gate 通过是因为轨迹可审计地区分，而不是因为 `85/L0` 产生不同最终 hash。

正式 pilot 仍只覆盖三例：`116/L0` positive control、`85/L0` triggered failed-long syntax failure、`113/L3` missed failed-long semantic/unit-test failure。C/E/F 使用固定 seeds `0,1,2`。

| Task | Role | Unique hashes | C seeds 0/1/2 | E seeds 0/1/2 | F seeds 0/1/2 | Error |
|---|---|---:|---|---|---|---|
| `SingleLineInfilling/HumanEval/116/L0` | positive control | `1` | PASS/PASS/PASS | PASS/PASS/PASS | PASS/PASS/PASS | `None` |
| `SingleLineInfilling/HumanEval/85/L0` | triggered failed-long syntax failure | `1` | FAIL/FAIL/FAIL | FAIL/FAIL/FAIL | FAIL/FAIL/FAIL | `SyntaxError` |
| `SingleLineInfilling/HumanEval/113/L3` | missed failed-long semantic failure | `2` | FAIL/FAIL/FAIL | FAIL/FAIL/FAIL | FAIL/FAIL/FAIL | `UnitTestFailure` |

Action cost，avg seconds including probe：

| Action | Avg sec |
|---|---:|
| `C_oracle_sufficient` | `4.134` |
| `E_oracle_sufficient_no_early_commit` | `4.709` |
| `F_oracle_sufficient_trace_remask` | `5.230` |

Verdict：`candidate_diversity_without_correctness`。

Interpretation：`113/L3` 的 E action 证明当前 runner 不是完全 hash-locked，存在有限 candidate exploration；但 hard cases 没有正确候选，multi-seed 没有额外多样性，F trace-remask 真实执行但未改变最终 hash。因此当前证据不支持扩展到 9 HumanEval cases 或 full benchmark。下一步应先分析 `113/L3` 的不同错误候选和 `85/L0` 的固定 SyntaxError，或预注册更强 candidate generator；不要把这轮结果写成 backbone final ceiling。

## 三方对比总表：论文报告值 vs 我们之前的方法 vs 当前方法

重要口径修正：下表中的“我们之前的方法 / previous local method”不是对应论文方法的本地复现，而是本项目早前已经跑出的本地方法或本地控制版本。论文报告值只作为外部 reported numbers 放在同一张表里，便于判断相对位置；它们不等同于本地同协议 baseline。

| Backbone / checkpoint | 相关论文报告值 | 我们之前的方法或本地旧方法 | 当前方法 | 当前 vs 之前 | 当前相对论文报告值的位置 |
|---|---|---:|---:|---:|---|
| `GSAI-ML/LLaDA-8B-Base` | CAL: avg `65.5`, best shown `73.6`; LR-DLLM LLaDA-8B: `69.4` | A6000 control `787/1033 = 76.19%` | 主线 `midcons` `795/1033 = 76.96%`; Route2 precision len24 `800/1033 = 77.44%`; Route2 broad len24 `801/1033 = 77.54%`; Route2 precision len32 `801/1033 = 77.54%`; V5.1 anchor m002/m010 `801/1033 = 77.54%`; V6 short override `802/1033 = 77.64%`; V7 proportional widening `792/1033 = 76.67%`，negative；V8 proportional CAL score `786/781/782`，均 negative | `midcons +8` tasks / `+0.77pp`; Route2 precision len24 `+13` tasks / `+1.26pp`; Route2 broad len24、precision len32、V5.1 anchor 均为 `+14` tasks / `+1.36pp` vs A6000 control；V6 为 `+15` tasks / `+1.45pp` vs A6000 control，且 vs Route2 precision len32 为 `1/0/801/231`；V7 相对 `midcons` 为 `-3` tasks，pairwise `1/4/791/237`；V8a/b/c 相对 `midcons` 分别为 `-9/-14/-13` tasks | 高于 CAL best `73.6` 和 LR-DLLM `69.4`；Route2/V5/V6 是小幅 follow-up evidence，不是 external SOTA claim；V7/V8 是比例放长路线的负结果 |
| `GSAI-ML/LLaDA-8B-Instruct` | CAL: avg `69.9`, best shown `76.9` | historical LCAS-v3 `817/1033 = 79.09%` | `midcons` `815/1033 = 78.90%` | `-2` tasks / `-0.19pp` | 高于 CAL best `76.9`，但低于我们之前方法 |
| `Dream-org/Dream-Coder-v0-Base-7B` | CAL: avg `70.2`, best shown `76.2`; LR-DLLM DreamCoder: `81.6`; DreamOn DreamCoder: `92.1` | official-canvas `cal_lite` `825/1033 = 79.86%` | bounded repair `832/1033 = 80.54%` | `+7` tasks / `+0.68pp` | 高于 CAL best `76.2`，低于 LR-DLLM `81.6` 和 DreamOn `92.1` |
| `Dream-org/Dream-Coder-v0-Instruct-7B` | 无精确匹配的论文 reported row | official-canvas `cal_lite` `848/1033 = 82.09%` | bounded repair `834/1033 = 80.74%` | `-14` tasks / `-1.36pp` | 不能做直接论文数值比较；本地为 negative transfer |
| `Dream-org/Dream-v0-Base-7B` | LR-DLLM Dream-7B: `76.7`; DreamOn Dream-7B: `88.6` | `cal_lite` `802/1033 = 77.64%` | bounded repair `803/1033 = 77.73%` | `+1` task / `+0.10pp` | 略高于 LR-DLLM `76.7`，低于 DreamOn `88.6` |
| `apple/DiffuCoder-7B-Base` | CAL: avg `68.0`, best shown `74.8`; DreamOn DiffuCoder: `92.2` | `cal_lite` `838/1033 = 81.12%` | bounded repair `839/1033 = 81.22%` | `+1` task / `+0.10pp` | 高于 CAL best `74.8`，低于 DreamOn `92.2` |
| `GSAI-ML/LLaDA-1.5` | LR-DLLM LLaDA-1.5: `68.9` | `cal_lite` LCAS-v3b `817/1033 = 79.09%` | bounded repair `818/1033 = 79.19%` | `+1` task / `+0.10pp` | 高于 LR-DLLM `68.9` |
| `inclusionAI/LLaDA-MoE-7B-A1B-Base` | LR-DLLM LLaDA-MoE: `71.3` | `cal_lite` LCAS-v3b `777/1033 = 75.22%` | bounded repair `801/1033 = 77.54%` | `+24` tasks / `+2.32pp` | 高于 LR-DLLM `71.3`；当前最强本地提升 |

读表方式：如果写论文 claim，可以同时报告“高于论文 reported number”和“相对我们之前方法的本地提升”。但需要在文字里说明评测协议不完全同源，避免把论文 reported number 误写成本地控制组。

## LLaDA-Base Full Trace Long-Rescue Diagnostics

Previous local method 和 current `midcons` 的 full trace collection 均已完成。以下 diagnostics 使用 trace/decode dynamics 做 trigger，oracle/pass labels 只用于 offline Gate A/B accounting；这不是新的 SOTA claim。

| Run | Output | Rows | Trace rows | Pass rate |
| --- | --- | --- | --- | --- |
| previous local method trace | /home/shx/projects/dllm_infilling/outputs_clean/full_trace_llada_base_cal_lite_lcas_v3b_gpu2_20260612_170552 | 1033 | 35257 | 769/1033 = 74.44% |
| current midcons trace | /home/shx/projects/dllm_infilling/outputs_clean/full_trace_llada_base_midcons_gpu3_20260612_180846 | 1033 | 35768 | 795/1033 = 76.96% |

Offline route analysis：

| Trace source | Route | Triggers | Failed-long | Short | Current-pass risk | Gate A | Gate B | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| previous local method | Route 1 trace-only detector | 0 | 0 | 0 | 0 | no | no | stop |
| previous local method | Route 2 risk-controlled rescue | 0 | 0 | 0 | 0 | no | no | stop |
| previous local method | Route 3 multi-canvas trace rerank | 0 | 0 | 0 | 0 | no | no | stop_no_trace_signal |
| current midcons | Route 1 trace-only detector | 0 | 0 | 0 | 0 | no | no | stop |
| current midcons | Route 2 risk-controlled rescue | 0 | 0 | 0 | 0 | no | no | stop |
| current midcons | Route 3 multi-canvas trace rerank | 0 | 0 | 0 | 0 | no | no | stop_no_trace_signal |

Interpretation：没有任何 route 满足 offline continuation rule。这是 diagnostic negative evidence；不应基于这批 traces 启动 route-specific GPU policy full run。

## Trace Feature Audit V2

`trace_feature_audit_v2` 是 CPU-only offline diagnostic，不报告新的 pass rate；该 audit 本身没有启动 GPU 工作。它复用上面的两个 full trace outputs，尝试用更丰富的 trace-shape、stop-reason、motif 和 model-assisted discovery family 找到可读的 long-rescue gate。最终有效输出目录为 `analysis_outputs/trace_feature_audit_v2_20260613_204721`。

Decision：`diagnostic_only`。原因是 previous trace source 出现 policy-level 候选，但 current `midcons` trace source 只达到 diagnostic-only；跨源稳定性不足以直接启动 Route 2 GPU policy runner。

| Source | Rows | True-long | Failed-long | Short | Decision |
|---|---:|---:|---:|---:|---|
| previous | 1033 | 113 | 96 | 598 | policy_candidate |
| midcons | 1033 | 113 | 91 | 598 | diagnostic_only |

Top held-out train-selected candidates：

| Source | Candidate | Decision | Fold | Train rank | Triggers | Failed-long | Short risk | Current-pass risk | Precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| previous | `confidence_first_le_0p875_AND_gap_last_le_0p84375` | policy_candidate | 1 | 2 | 21 | 10 | 4 | 4 | 0.476 |
| previous | `confidence_first_le_0p882812_AND_gap_last_le_0p84375` | policy_candidate | 4 | 3 | 25 | 11 | 5 | 3 | 0.440 |
| previous | `top1_last_le_0p859375_AND_confidence_first_le_0p875` | policy_candidate | 1 | 3 | 20 | 10 | 3 | 4 | 0.500 |
| previous | `top1_last_le_0p605469_AND_confidence_min_le_0p730469` | policy_candidate | 3 | 4 | 15 | 10 | 3 | 0 | 0.667 |
| midcons | `top1_last_le_0p667969_AND_max_remaining_plateau_steps_ge_16` | diagnostic_only | 4 | 1 | 18 | 9 | 2 | 0 | 0.500 |
| midcons | `top1_last_le_0p625_AND_max_remaining_plateau_steps_ge_16` | diagnostic_only | 3 | 1 | 12 | 8 | 2 | 0 | 0.667 |

Interpretation：v2 说明 trace features 并非完全无信号，特别是 low `top1_last`、low confidence/gap、late plateau 这类候选能抓到 failed-long rows。但固定规则做跨源/全量 transfer 时 short-risk 仍偏高，因此该 audit 的原始结论是：证据应作为下一轮更严格 gate/smoke 设计依据，而不是自动启动 full GPU policy run。后续在用户明确要求继续推进后，额外完成了两条 Route 2 full follow-up runs，见下一节。

## LLaDA-Base Route2 Trace-Gated Long Rescue Full Runs

用户明确偏好 full run 后，已在 GPU `2/3` 上完成两条 Route2 trace-gated long-rescue full policy runs。之后用户要求 `len32` follow-up 必须只使用 GPU3，已完成一条干净的 GPU3-only full run。策略只用 inference-time trace/decode features 触发 fixed rescue；oracle/verifier labels 只用于离线统计，不参与选择 primary 或 rescue output。

输出目录：

- Broad：`/home/shx/projects/dllm_infilling/outputs_clean/full_route2_trace_rescue_broad_plateau_len24_gpu2_20260613_213958`
- Precision：`/home/shx/projects/dllm_infilling/outputs_clean/full_route2_trace_rescue_precision_top1_conf_len24_gpu3_20260613_213958`
- Precision len32：`/home/shx/projects/dllm_infilling/outputs_clean/full_route2_trace_rescue_precision_top1_conf_len32_gpu3_20260614_010516`
- 对照 baseline：current `midcons` trace run `/home/shx/projects/dllm_infilling/outputs_clean/full_trace_llada_base_midcons_gpu3_20260612_180846`

验证：三条日志均以 `COMMAND_EXIT_CODE=0` 结束；三条 `results.jsonl` 均有 `1033` 行；Broad 有 `39740` 条 step traces，Precision len24 有 `38872` 条 step traces，Precision len32 有非空 `step_traces.jsonl`；三个输出目录均有 `summary.json`。

| Run | Pass | Rate | Delta vs current `midcons` | Avg sec incl. probe |
|---|---:|---:|---:|---:|
| current `midcons` baseline | `795/1033` | `76.96%` | baseline | n/a |
| Route2 broad len24 | `801/1033` | `77.54%` | `+6` tasks / `+0.58pp` | `5.0852` |
| Route2 precision len24 | `800/1033` | `77.44%` | `+5` tasks / `+0.48pp` | `5.0945` |
| Route2 precision len32 | `801/1033` | `77.54%` | `+6` tasks / `+0.58pp` | `5.4622` |

Trigger / pairwise：

| Policy | Triggers | Trigger pass | True-long precision | Pairwise W/L/TP/TF vs `midcons` | Short triggers | Primary-pass risk |
|---|---:|---:|---:|---:|---:|---:|
| Route2 broad len24 | `73` (`7.07%`) | `9.59%` | `53.42%` | `7/1/794/231` | `10` | `1` |
| Route2 precision len24 | `57` (`5.52%`) | `8.77%` | `61.40%` | `5/0/795/233` | `6` | `0` |
| Route2 precision len32 | `57` (`5.52%`) | `10.53%` | `61.40%` | `6/0/795/232` | `6` | `0` |

Oracle bucket pass rates：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| current `midcons` baseline | `89.97%` | `78.45%` | `58.89%` | `20.73%` | `16.13%` |
| Route2 broad len24 | `89.97%` | `79.31%` | `61.11%` | `23.17%` | `16.13%` |
| Route2 precision len24 | `90.13%` | `78.88%` | `61.11%` | `21.95%` | `16.13%` |
| Route2 precision len32 | `90.30%` | `79.31%` | `58.89%` | `23.17%` | `16.13%` |

Bucket pairwise vs current `midcons`：

| Policy | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| Route2 broad len24 | `W1/L1/net+0` | `W2/L0/net+2` | `W2/L0/net+2` | `W2/L0/net+2` | `W0/L0/net+0` |
| Route2 precision len24 | `W1/L0/net+1` | `W1/L0/net+1` | `W2/L0/net+2` | `W1/L0/net+1` | `W0/L0/net+0` |
| Route2 precision len32 | `W2/L0/net+2` | `W2/L0/net+2` | `W0/L0/net+0` | `W2/L0/net+2` | `W0/L0/net+0` |

Long-failure coverage：

| Policy | Failed-long total | Failed-long triggered | Rescue wins in failed-long | Triggered but still fail | Failed-long not triggered |
|---|---:|---:|---:|---:|---:|
| Route2 broad len24 | `91` | `39` | `2` | `37` | `52` |
| Route2 precision len24 | `91` | `35` | `1` | `34` | `56` |
| Route2 precision len32 | `91` | `35` | `2` | `33` | `56` |

Interpretation：Route2 full run 是小幅正收益，而不是长长度瓶颈被解决。Broad len24 相比 current `midcons` 净增 `+6` tasks，但有 `1` 个 primary-pass loss 和更多 short triggers；Precision len24 净增 `+5` tasks 且没有 observed primary-pass loss；Precision len32 净增 `+6` tasks 且没有 observed primary-pass loss，是当前更干净的 Route2 follow-up。最关键诊断是：gate 能抓到一部分 failed-long rows，但 fixed rescue 大多救不回来。Precision len32 在 oracle `17-24` 净增 `+2`，但 oracle `25+` 仍为 `0` 增益；triggered oracle `25+` 行为 `0/11` pass。下一步应分析 triggered-but-still-failed 和 missed failed-long rows，再决定是否设计 training-free adaptive rescue length、better rescue decoding 或更强 trace/probe fusion gate。

## LLaDA-Base Route2 V5.1 Rescue-Quality Full Runs

V5.1 是 Route2 precision `len32` 之后的 rescue-quality follow-up。它不重新挖 trigger，而是在 Route2 已触发的 `57` 行上生成多个 deterministic candidates：`len24_s64`、`len32_s64`、`len32_s96`。策略边界是 training-free / inference-time / verifier-free；oracle/pass labels 只用于离线统计。V5.1 的 `anchor_len32_confidence` selector 默认保护 `len32_s64`，只允许 `len32_s96` 在 inference-visible score 超过 margin 时替换；`len24_s64` 保留为 diagnostic-only，避免重现 smoke 中较短候选误伤已知 Route2 win 的问题。

输出目录：

- margin `0.02`：`outputs_clean/full_route2_rescue_quality_v5_anchor_m002_gpu2_20260618_175641`
- margin `0.10`：`outputs_clean/full_route2_rescue_quality_v5_anchor_m010_gpu3_20260618_175642`

验证：两条 GPU jobs exit code 均为 `0`；两条 `results.jsonl` 均为 `1033` 行；两条均生成 `summary.json`、`step_traces.jsonl`、`candidate_upper_bound.csv`。

| Run | Pass | Rate | Avg sec incl. probe | Triggered | Selected candidates | Candidate upper-bound on triggered | Pairwise vs `midcons` | Pairwise vs Route2 precision `len32` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| V5.1 anchor margin `0.02` | `801/1033` | `77.54%` | `4.9208` | `57` | `primary=976`, `len32_s64=56`, `len32_s96=1` | `9/57 = 15.79%` | `6/0/795/232` | `0/0/801/232` |
| V5.1 anchor margin `0.10` | `801/1033` | `77.54%` | `4.9618` | `57` | `primary=976`, `len32_s64=57` | `9/57 = 15.79%` | `6/0/795/232` | `0/0/801/232` |

Oracle bucket pass rates：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| V5.1 anchor margin `0.02` | `540/598 = 90.30%` | `184/232 = 79.31%` | `53/90 = 58.89%` | `19/82 = 23.17%` | `5/31 = 16.13%` |
| V5.1 anchor margin `0.10` | `540/598 = 90.30%` | `184/232 = 79.31%` | `53/90 = 58.89%` | `19/82 = 23.17%` | `5/31 = 16.13%` |

Triggered-row diagnostic：

| Oracle bucket | Triggered | Selected pass | Oracle upper-bound pass |
|---|---:|---:|---:|
| `<=8` | `6` | `2` | `2` |
| `9-12` | `6` | `2` | `2` |
| `13-16` | `10` | `0` | `2` |
| `17-24` | `24` | `2` | `3` |
| `25+` | `11` | `0` | `0` |

Interpretation：V5.1 没有超过 Route2 precision `len32`，因此不是新的 pass-rate claim。它的价值是诊断性的：anchor selector 成功保护了已知 Route2 len32 行为，`0` losses vs Route2 precision `len32`；但 candidate upper-bound 只有 `9/57`，selected policy 只有 `6/57` triggered pass，说明主要瓶颈仍是 rescue candidate 生成质量。唯一一次 `len32_s96` 替换发生在 `SingleLineInfilling/HumanEval/122/L0`，但所有候选均失败。另有三行 upper-bound-only rows 需要 `len24_s64` 才能通过：`HumanEval/7/L0`、`HumanEval/11/L6`、`HumanEval/128/L2`。这提示短候选 override 有潜力，但必须先设计严格保护规则，不能直接全量放开 `len24_s64`。下一步不应盲目继续 GPU full run，而应 CPU-first 设计一个 reviewer-readable shorter-candidate override 或更强 rescue-generation candidate family。

## LLaDA-Base Route2 V6 Short-Override Full Run

V6 是 V5.1 之后的 conservative selector polish：默认保持 `len32_s64` anchor，只在 trace gap/top1 同时强烈支持 `len24_s64` 时允许短候选 override。它仍是 training-free / inference-time / verifier-free；oracle/pass labels 只用于离线统计。

输出目录：

- `outputs_clean/full_route2_v6_short_override_gpu2_20260620_124754`

验证：

- full run exit code 为 `0`。
- `results.jsonl` 为完整 `1033` 行。
- 生成 `summary.json`、`step_traces.jsonl`、`candidate_upper_bound.csv`。

| Run | Pass | Rate | Avg sec incl. probe | Triggered | Selected candidates | Pairwise vs `midcons` | Pairwise vs Route2 precision `len32` |
|---|---:|---:|---:|---:|---|---:|---:|
| V6 short override | `802/1033` | `77.64%` | `4.8768` | `57` | `primary=976`, `len32_s64=56`, `len24_s64=1` | `7/0/795/231` | `1/0/801/231` |

Oracle bucket pass rates：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| V6 short override | `540/598 = 90.30%` | `184/232 = 79.31%` | `53/90 = 58.89%` | `20/82 = 24.39%` | `5/31 = 16.13%` |

唯一的 `len24_s64` override：

| task_id | oracle length | selected length | pass | role |
|---|---:|---:|---|---|
| `SingleLineInfilling/HumanEval/11/L6` | `22` | `24` | true | V6 相对 Route2 precision `len32` 的唯一 win |

Interpretation：V6 满足 full-run success criteria：相对 Route2 precision `len32` 为 `+1` task、`0` losses，相对 `midcons` 为 `+7` tasks、`0` losses。这个结果可以作为 reviewer-readable 的小幅 selector polish evidence，但不是长长度问题的根本解决。最关键的诊断没有变：candidate upper-bound 仍只有 `9/57`，oracle `25+` bucket 仍为 `5/31 = 16.13%`，说明 selector-only 方向的剩余收益很小。下一步应该转向更强的 rescue candidate generation / rescue decoding，而不是继续做类似阈值选择器 sweep。

## LLaDA-Base V8 Proportional CAL Score Full Runs

V8 是对用户“按比例放长长度估计”想法的忠实公式级实验。不同于 V7 的 post-hoc near-best 长候选覆盖，V8 直接修改 CAL-like length score：

```text
score(L) = raw_score(L) * L^(alpha + beta * log(max(min(L, cap) / ref, 1)))
```

这意味着长度越长，额外指数奖励越大；`cap` 只限制额外奖励的计算，不是禁止候选长度超过该值。

输出目录：

- V8a：`outputs_clean/full_v8a_propcal_beta002_gpu1_20260701_102654`
- V8b：`outputs_clean/full_v8b_propcal_beta004_gpu1_20260701_120525`
- V8c：`outputs_clean/full_v8c_propcal_beta004_cap32_gpu1_20260701_134849`

所有 V8 full runs 均在 GPU `1` 串行完成，均写出完整 `1033` 行和 `summary.json`。

| Run | Setting | Pass | Rate | Pairwise vs `midcons` | Short losses | Long wins |
|---|---|---:|---:|---:|---:|---:|
| current `midcons` | baseline | `795/1033` | `76.96%` | baseline | n/a | n/a |
| Route2 precision `len32` | trace-gated rescue | `801/1033` | `77.54%` | `6/0/795/232` | `0` | `2` |
| V6 short override | selector polish | `802/1033` | `77.64%` | `7/0/795/231` | `0` | `2` |
| V7 proportional widening | post-hoc widening | `792/1033` | `76.67%` | `1/4/791/237` | `2` | `0` |
| V8a proportional score | beta `0.02`, no cap | `786/1033` | `76.09%` | `3/12/783/235` | `7` | `2` |
| V8b proportional score | beta `0.04`, no cap | `781/1033` | `75.61%` | `7/21/774/231` | `13` | `3` |
| V8c proportional score | beta `0.04`, reward cap `32` | `782/1033` | `75.70%` | `6/19/776/232` | `11` | `2` |

Oracle bucket pass rates：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| V8a | `88.80%` | `77.16%` | `57.78%` | `21.95%` | `19.35%` |
| V8b | `87.79%` | `76.72%` | `58.89%` | `21.95%` | `22.58%` |
| V8c | `88.13%` | `76.72%` | `58.89%` | `21.95%` | `19.35%` |

Interpretation：V8 说明“全局比例式放长”确实能带来少量 long wins，V8b 的 long wins 到 `3`；但 short/medium regressions 更大，导致三条 full runs 全部低于 `midcons`、Route2、V6 和 V7。V8c 的 reward cap 没有救回整体结果，而且由于 cap 不是 hard candidate cap，结果里仍会出现 `40/48` 候选。结论是：直接把比例奖励放进 CAL-like score 不是当前主线；如果继续比例思想，必须先有 under-selection detector 或风险 guard，而不是全局加长。

## Route2 Error Analysis Discovery V3

`route2_error_analysis` 是 CPU-only 诊断，用来解释 Route2 precision `len32` 为什么只有小幅增益，以及下一轮 Discovery layer 应该优化 gate recall、rescue generation/selection，还是 adaptive length。它不启动 GPU，也不报告新的 pass-rate claim。

输出目录：`analysis_outputs/route2_error_analysis_20260617_165806`；报告：`analysis_outputs/route2_error_analysis_20260617_165806/report.md`。

| Metric | Value |
|---|---:|
| Joined rows | `1033` |
| Pairwise W/L/TP/TF | `6/0/795/232` |
| Route2 triggers | `57` |
| Triggered failed-long rows | `33` |
| Missed failed-long rows | `56` |
| Triggered failed-long with rescue length >= oracle | `31/33` |
| Dominant bottleneck | `mixed_rescue_quality_and_gate_recall` |
| Recommended next path | `rescue_generation_quality+gate_recall` |

Interpretation：这支持继续找信号，而不是放弃 true-long rescue。Route2 的 `6` 个 wins 都来自 triggered rescue，说明 gate 有真实信号；但 `33` 个 triggered failed-long 中有 `31` 个 rescue length 已经不小于 oracle length，说明盲目继续加长 canvas 不是默认解。与此同时，还有 `56` 个 failed-long rows 完全没被 trigger，说明 gate recall 仍然不足。因此下一步应做两条 CPU-first 设计：一是分析 rescue generation/selection 为什么在长度足够时失败，二是用 probe-trace fusion 扩展 missed failed-long 的召回。

## LLaDA-MoE Local Same-Backbone Pair

完整 `inclusionAI/LLaDA-MoE-7B-A1B-Base` local baseline/candidate pair 已在 GPU `2` 和 `3` 上完成。

输出目录：

- Baseline：`/home/shx/projects/dllm_infilling/outputs_clean/full_lladamoe_cal_lite_lcas_v3b_gpu2_nofa_shared_20260611_112719`
- Candidate：`/home/shx/projects/dllm_infilling/outputs_clean/full_lladamoe_lcal_official_bounded_repair_gpu3_nofa_shared_20260611_112740`
- Pairwise analysis：`analysis_outputs/lladamoe_full_pair_20260611_1438`

验证：

- Baseline 日志以 `COMMAND_EXIT_CODE="0"` 结束。
- Candidate 日志以 `COMMAND_EXIT_CODE="0"` 结束。
- 两个 `results.jsonl` 都有 `1033` 个 valid rows，`0` 个 malformed rows。
- 两个输出目录都有 `summary.json`。

| Model | Run | Pass | Rate | Delta vs local baseline | Avg sec/sample incl. probe | Pairwise W/L/TP/TF |
|---|---|---:|---:|---:|---:|---:|
| `inclusionAI/LLaDA-MoE-7B-A1B-Base` | `cal_lite` LCAS-v3b local baseline | `777/1033` | `75.22%` | baseline | `8.7025` | n/a |
| `inclusionAI/LLaDA-MoE-7B-A1B-Base` | LCAL official bounded repair | `801/1033` | `77.54%` | `+24` tasks / `+2.32pp` | `10.6107` | `31/7/770/225` |

按 oracle length 分桶的 pairwise：

| Oracle bucket | Count | Wins | Losses | Net | Baseline pass | Candidate pass |
|---|---:|---:|---:|---:|---:|---:|
| `<=8` | `598` | `16` | `7` | `+9` | `88.46%` | `89.97%` |
| `9-12` | `232` | `5` | `0` | `+5` | `77.59%` | `79.74%` |
| `13-16` | `90` | `4` | `0` | `+4` | `57.78%` | `62.22%` |
| `17-24` | `82` | `6` | `0` | `+6` | `14.63%` | `21.95%` |
| `25+` | `31` | `0` | `0` | `0` | `12.90%` | `12.90%` |

Repair diagnostics：candidate 在 `104/1033 = 10.07%` 行触发 official repair，在 `15/1033 = 1.45%` 行触发 `official_long_suspicion`，在 `23/1033 = 2.23%` 行触发 `official_mid_rescue`。True-long trigger precision 仍偏弱：`official_repair_true_long_precision = 11.54%`，`official_long_suspicion_true_long_precision = 40.00%`，`official_mid_rescue_true_long_precision = 13.04%`。Candidate 在 true-long rows 上仍强烈 under-select：`under_select_rate_17plus = 91.15%`。

Interpretation：这是目前最清楚的 local transfer 正结果。不同于 Dream-7B、DiffuCoder-Base、LLaDA-1.5 的 near-tie，LLaDA-MoE 净增 `+24` tasks，只有 `7` 个 losses，并且所有 oracle buckets 都是正增益或持平。代价是更慢：`10.6107s` vs `8.7025s` per sample including probe。这个结果可以支持 LLaDA-MoE 上的 local protocol-matched improvement claim，但仍不能称为 external SOTA，因为 DreamOn 是 training-based 且在 Dream/DiffuCoder/DreamCoder 上显著更高，LR-DLLM/CAL 也不是本地 protocol-matched controls。

文献位置：candidate `77.54%` 高于 LR-DLLM LLaDA-MoE single-line anchor `71.3` 和其 reported baseline anchor `48.8`，但这仍只是 suggestive anchor，不是 protocol-matched comparison。

详细记录：`docs/paper_agent/experiments/20260611_1126_lladamoe_full_pair.md`。

## LLaDA-1.5 Local Same-Backbone Pair

完整 `GSAI-ML/LLaDA-1.5` local baseline/candidate pair 已在共享 GPU `2` 和 `3` 上完成。

输出目录：

- Baseline：`/home/shx/projects/dllm_infilling/outputs_clean/full_llada15_cal_lite_lcas_v3b_gpu2_shared_20260610_172705`
- Candidate：`/home/shx/projects/dllm_infilling/outputs_clean/full_llada15_lcal_official_bounded_repair_gpu3_shared_20260610_172720`

| Model | Run | Pass | Rate | Delta vs local baseline | Avg sec/sample incl. probe | Pairwise W/L/TP/TF |
|---|---|---:|---:|---:|---:|---:|
| `GSAI-ML/LLaDA-1.5` | `cal_lite` LCAS-v3b local baseline | `817/1033` | `79.09%` | baseline | `5.4224` | n/a |
| `GSAI-ML/LLaDA-1.5` | LCAL official bounded repair | `818/1033` | `79.19%` | `+1` task / `+0.10pp` | `6.6453` | `18/17/800/198` |

Bucket summary：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| LLaDA-1.5 candidate | `90.47%` | `83.19%` | `67.78%` | `21.95%` | `16.13%` |
| LLaDA-1.5 baseline | `91.47%` | `83.19%` | `64.44%` | `18.29%` | `12.90%` |

Bucket pairwise：candidate 在 oracle `<=8` 净损失 `6` 个任务，在 `9-12` 持平，并在 `13-16`、`17-24`、`25+` 分别净增 `+3`、`+3`、`+1`。

Repair diagnostics：candidate 在 `110/1033 = 10.65%` 行触发 official repair。Triggered-row true-long precision 只有 `12/110 = 10.91%`；`110` 个 triggers 中 `82` 个是 oracle `<=8`。其中 `official_long_suspicion` 尤其嘈杂：`33` 个 triggers 中 `29` 个是 oracle `<=8`。

Interpretation：这是 near-tie / slight local positive result，不是强 claim upgrade。Candidate 挽回了少量 medium/long 任务，但代价是 short-bucket regression 和更高耗时：`6.6453s` vs `5.4224s` per sample including probe。该结果支持当前主要诊断：true-long recovery 仍弱，当前 official-CAL trigger family 不是精确的 true-long detector。

文献位置：本地 LLaDA-1.5 两条结果高于 LR-DLLM 的 LLaDA-1.5 single-line anchor `68.9` 和其 reported LLaDA-1.5 baseline anchor `48.8`，但这些是 literature anchors，不是 protocol-matched local comparisons。

详细记录：`docs/paper_agent/experiments/20260610_1735_full_llada15_parallel_baseline_candidate.md`。

## LLaDA-Instruct Cross-Model Result

用户确认的 `GSAI-ML/LLaDA-8B-Instruct + midcons` full run 已在 GPU `2,3` 上完成。

输出目录：

`/home/shx/projects/dllm_infilling/outputs_clean/full_lcal_official_bounded_repair_union_midcons_llada_instruct_off11_13_d3_7_r08_gpus23_20260604_202834`

| Model | Run | Pass | Rate | Avg sec/sample incl. probe | Comparison |
|---|---|---:|---:|---:|---|
| `GSAI-ML/LLaDA-8B-Instruct` | historical LCAS-v3 | `817/1033` | `79.09%` | `6.8661` | same-backbone baseline |
| `GSAI-ML/LLaDA-8B-Instruct` | current `midcons` bounded repair | `815/1033` | `78.90%` | `4.1766` | 相比 baseline `-2` tasks |

Pairwise comparison：`17` wins、`19` losses、`798` tie-pass、`199` tie-fail。损失主要集中在 short buckets：oracle `<=8` 有 `17` 个 losses，`9-12` 有 `2` 个 losses；candidate 在 oracle `>=17` 有 `4` 个 long-bucket wins。

Interpretation：这是 negative transfer evidence。`midcons` 仍是有价值的 LLaDA-Base checkpoint，但不能干净迁移到 LLaDA-Instruct，因此不能据此升级论文 claim。下一阶段必须让每个 literature backbone 都和自己的 baseline 对比。

计划文档：`docs/paper_agent/experiments/20260609_cross_model_literature_backbone_plan.md`。

## DreamCoder Official-Canvas Cross-Backbone Result

沙箱外 DreamCoder Base/Instruct full runs 已在 GPU `2` 和 GPU `3` 上完成。

输出目录：

- Base：`/home/shx/projects/dllm_infilling/outputs_clean/full_dreamcoder_base_lcal_official_bounded_repair_gpu2_unsandboxed_20260609_123327`
- Instruct：`/home/shx/projects/dllm_infilling/outputs_clean/full_dreamcoder_instruct_lcal_official_bounded_repair_gpu3_unsandboxed_20260609_123359`

| Model | Run | Pass | Rate | Delta vs local baseline | Avg sec/sample incl. probe | Pairwise W/L/TP/TF |
|---|---|---:|---:|---:|---:|---:|
| `Dream-org/Dream-Coder-v0-Base-7B` | official-canvas cal_lite baseline | `825/1033` | `79.86%` | baseline | `3.7847` | n/a |
| `Dream-org/Dream-Coder-v0-Base-7B` | LCAL official bounded repair | `832/1033` | `80.54%` | `+7` tasks / `+0.68pp` | `3.7763` | `27/20/805/181` |
| `Dream-org/Dream-Coder-v0-Instruct-7B` | official-canvas cal_lite baseline | `848/1033` | `82.09%` | baseline | `3.8657` | n/a |
| `Dream-org/Dream-Coder-v0-Instruct-7B` | LCAL official bounded repair | `834/1033` | `80.74%` | `-14` tasks / `-1.36pp` | `3.8472` | `21/35/813/164` |

Bucket summary：

| Model | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| DreamCoder-Base candidate | `91.22%` | `78.46%` | `53.75%` | `32.20%` | `14.81%` |
| DreamCoder-Base baseline | `90.18%` | `80.51%` | `48.75%` | `32.20%` | `14.81%` |
| DreamCoder-Instruct candidate | `88.24%` | `86.15%` | `60.00%` | `30.51%` | `25.93%` |
| DreamCoder-Instruct baseline | `89.58%` | `86.67%` | `66.25%` | `32.20%` | `18.52%` |

Repair diagnostics：Base 在 `115/1033 = 11.13%` 行触发 repair，trigger 中 true-long precision 只有 `7.83%`；Instruct 在 `126/1033 = 12.20%` 行触发，true-long precision 为 `7.94%`。这说明当前 trigger family 仍不是精确的 true-long detector。

Interpretation：DreamCoder-Base 是小幅 local same-backbone 正结果，但还不足以升级成强 claim，因为净提升只有 `+7` tasks，仍有 `20` 个 pairwise losses，且 long buckets 没有改善。DreamCoder-Instruct 是 negative transfer evidence，不能拿来宣称 cross-backbone robustness。

文献位置：Base 结果高于 CAL 的 DreamCoder-Base anchors（`70.2` average、`76.2` best shown），低于 LR-DLLM DreamCoder-7B `81.6`；DreamOn DreamCoder `92.1` 是 training-based 方法。这些只能作为 suggestive anchors，不是 protocol-matched evidence。当前 anchor table 中没有与本地 DreamCoder-Instruct checkpoint 精确匹配的文献行。

详细记录：`docs/paper_agent/experiments/20260609_1231_full_dreamcoder_parallel_lcal_official_bounded_repair.md`。

## Dream-7B Official-Canvas Local Pair

沙箱外 Dream-7B local same-backbone pair 已在 GPU `2` 和 GPU `3` 上完成。

输出目录：

- Baseline：`/home/shx/projects/dllm_infilling/outputs_clean/full_dream_base_cal_lite_alpha010_official_canvas_gpu2_unsandboxed_20260609_170219`
- Candidate：`/home/shx/projects/dllm_infilling/outputs_clean/full_dream_base_lcal_official_bounded_repair_gpu3_unsandboxed_20260609_170219`

| Model | Run | Pass | Rate | Delta vs local baseline | Avg sec/sample incl. probe | Pairwise W/L/TP/TF |
|---|---|---:|---:|---:|---:|---:|
| `Dream-org/Dream-v0-Base-7B` | official-canvas cal_lite baseline | `802/1033` | `77.64%` | baseline | `3.6494` | n/a |
| `Dream-org/Dream-v0-Base-7B` | LCAL official bounded repair | `803/1033` | `77.73%` | `+1` task / `+0.10pp` | `3.7337` | `28/27/775/203` |

Bucket summary：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| Dream-7B candidate | `88.39%` | `77.44%` | `47.50%` | `25.42%` | `18.52%` |
| Dream-7B baseline | `87.95%` | `79.49%` | `48.75%` | `23.73%` | `11.11%` |

Repair diagnostics：candidate 在 `101/1033 = 9.78%` 行触发 repair，triggered-row pass rate 为 `60/101 = 59.41%`，trigger 中 true-long precision 只有 `13/101 = 12.87%`。触发行大多是 short：`101` 个 triggers 中有 `75` 个位于 oracle `<=8`。

Interpretation：Dream-7B 是 near-tie / slight local positive result。candidate 只多 `+1` task，pairwise wins/losses 基本持平，且比本地 baseline 稍慢。oracle `>=17` 的 long buckets 总共多 `+3` tasks，但 `9-12` 和 `13-16` 合计少 `-5` tasks。这是有用的 protocol-matched 证据，但不是强 claim。

文献位置：candidate `77.73%` 高于 LR-DLLM Dream-7B single-line anchor `76.7`；DreamOn Dream-7B `88.6` 是 training-based 且明显更高。这些只是 literature anchors，不是 protocol-matched local comparisons。

详细记录：`docs/paper_agent/experiments/20260609_1700_full_dream_base_parallel_baseline_candidate.md`。

## DiffuCoder-Base Official-Canvas Local Pair

沙箱外 DiffuCoder-Base local same-backbone pair 已在 GPU `2` 和 GPU `3` 上完成。

输出目录：

- Baseline：`/home/shx/projects/dllm_infilling/outputs_clean/full_diffucoder_base_cal_lite_alpha010_official_canvas_gpu2_unsandboxed_20260609_192508`
- Candidate：`/home/shx/projects/dllm_infilling/outputs_clean/full_diffucoder_base_lcal_official_bounded_repair_gpu3_unsandboxed_20260609_192533`

| Model | Run | Pass | Rate | Delta vs local baseline | Avg sec/sample incl. probe | Pairwise W/L/TP/TF |
|---|---|---:|---:|---:|---:|---:|
| `apple/DiffuCoder-7B-Base` | official-canvas cal_lite baseline | `838/1033` | `81.12%` | baseline | `3.6562` | n/a |
| `apple/DiffuCoder-7B-Base` | LCAL official bounded repair | `839/1033` | `81.22%` | `+1` task / `+0.10pp` | `3.7538` | `25/24/814/170` |

Bucket summary：

| Run | `<=8` | `9-12` | `13-16` | `17-24` | `25+` |
|---|---:|---:|---:|---:|---:|
| DiffuCoder-Base candidate | `90.48%` | `83.08%` | `51.25%` | `37.29%` | `22.22%` |
| DiffuCoder-Base baseline | `89.73%` | `82.05%` | `56.25%` | `38.98%` | `25.93%` |

Repair diagnostics：candidate 在 `113/1033 = 10.94%` 行触发 repair，triggered-row pass rate 为 `86/113 = 76.11%`，但 triggered rows 中 true-long precision 只有 `9/113 = 7.96%`。触发行大多是 short：`113` 个 triggers 中有 `89` 个位于 oracle `<=8`。

Interpretation：DiffuCoder-Base 是很强的本地 backbone，但 bounded-repair candidate 相比自己的 baseline 只是 near-tie / slight local positive。收益来自 `<=8` 和 `9-12`；`13-16`、`17-24`、`25+` 均有回退。这是有用的 protocol-matched 证据，但不是强 improvement claim。

文献位置：本地两条 DiffuCoder 结果均高于 CAL 的 DiffuCoder-Base anchors（`68.0` average、`74.8` best shown）；DreamOn DiffuCoder-7B `92.2` 是 training-based 且明显更高。这些只是 literature anchors，不是 protocol-matched local comparisons。

详细记录：`docs/paper_agent/experiments/20260609_1925_full_diffucoder_base_parallel_baseline_candidate.md`。

## 当前 A6000 Checkpoint

Baseline：A6000 union control。

Environment：prior result reports 中记录的本地 A6000 environment。

GPU set：A6000 control 与 candidate runs 已报告为 A6000 runs；未来报告必须写明精确 `CUDA_VISIBLE_DEVICES`。除非用户更改 allocation，本 agent plan 的未来 GPU experiments 应使用 `CUDA_VISIBLE_DEVICES=2,3`。

Model：`GSAI-ML/LLaDA-8B-Base`。

Dataset：`HumanEval-SingleLineInfilling`，test split，`1033` tasks。

Command references：

- Full recovery launcher：`bash clean_scripts/resume_lcal_a6000_four_policies_offline.sh`。
- Pairwise analysis：`/home/shx/miniconda3/envs/dllm_env/bin/python analysis/analyze_lcal_pairwise.py ...`。
- Scoreboard generation：`/home/shx/miniconda3/envs/dllm_env/bin/python analysis/build_a6000_scoreboard_section.py`。
- Paper-agent evidence snapshot：`/home/shx/miniconda3/envs/dllm_env/bin/python analysis/build_paper_agent_evidence_snapshot.py`。

Output directories：

- Control：`outputs_clean/full_lcal_official_bounded_repair_union_s3_off6_9_delta1_8_susp16_a6000_control_20260528_163529`。
- `midcons`：`outputs_clean/full_lcal_official_bounded_repair_union_midcons_off11_13_d3_7_r08_a6000_20260528_221626`。
- `mid_precision`：`outputs_clean/full_lcal_official_bounded_repair_mid_precision_supp2_best13_16_veto13_a6000_20260528_221517`。
- `true_long`：`outputs_clean/full_lcal_official_bounded_repair_true_long_off17_d8_r085_supp2_a6000_20260528_221755`。
- `combined`：`outputs_clean/full_lcal_official_bounded_repair_mid_precision_plus_true_long_a6000_20260528_221756`。

## Main Table

| Run | Pass | Rate | Delta vs A6000 control | `<=8` | `9-12` | `13-16` | `17-24` | `25+` | Comparison |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A6000 control | `787/1033` | `76.19%` | baseline | `89.80%` | `77.16%` | `54.44%` | `20.73%` | `16.13%` | same-hardware |
| `midcons` | `795/1033` | `76.96%` | `+8` wins, `0` losses | `89.97%` | `78.45%` | `58.89%` | `20.73%` | `16.13%` | same-hardware |
| `mid_precision` | `787/1033` | `76.19%` | `0` wins, `0` losses | `89.80%` | `77.16%` | `54.44%` | `20.73%` | `16.13%` | same-hardware |
| `true_long` | `787/1033` | `76.19%` | `0` wins, `0` losses | `89.80%` | `77.16%` | `54.44%` | `20.73%` | `16.13%` | same-hardware |
| `combined` | `787/1033` | `76.19%` | `0` wins, `0` losses | `89.80%` | `77.16%` | `54.44%` | `20.73%` | `16.13%` | same-hardware |

## Interpretation

`midcons` 是当前 A6000 best checkpoint。它在 same-hardware comparison 下带来提升且没有 pairwise losses，收益集中于 short-to-medium 和 medium buckets。

True-long 结果是 negative evidence。现有 true-long gates 在 safety constraints 下没有触发有用变化，offline sweep 也没有从当前 scalar result fields 中找到安全 heuristic rule。

最新 paper-agent evidence snapshot 从本地 raw `results.jsonl` files 独立重新计算了核心 metrics，并写入：

- `docs/paper_agent/evidence_snapshot.json`
- `docs/paper_agent/evidence_snapshot.md`

它确认：

- `midcons` pairwise result：`8` wins、`0` losses、`+8` net。
- `midcons` long failures：`91` 个 failed `oracle >= 17` rows。
- Under-selected failed long rows：`90/91 = 98.90%`。
- 仍从 `base` 结束的 failed long rows：`71`。
- Long-underestimate sweep：评估 `16776` 条 rules，`0` 条 strict viable rules。

## Probe-Curve Signal Audit

Command：

```bash
/home/shx/miniconda3/envs/dllm_env/bin/python analysis/analyze_probe_curve_long_signals.py
```

Tracked outputs：

- `docs/paper_agent/probe_curve_signal_audit.json`
- `docs/paper_agent/probe_curve_signal_audit.md`
- `docs/paper_agent/probe_curve_signal_audit.zh.md`

Result：

- rows with probe-curve features：`1033/1033`。
- rows with stopping traces：`0/1033`。
- evaluated single-feature thresholds：`4106`。
- strict viable thresholds：`0`。
- best threshold：`long_score_max <= 0.229253`，对应 `63.04%` true-long precision、`31.87%` failed-long recall、`8.70%` short-risk 和 `2.17%` current-pass risk。

Interpretation：现有 probe-curve scalar features 有信息量，但作为直接 GPU policy 仍不够安全。下一步 CPU 工作应转向 multivariate 或 learned scoring；trajectory analysis 需要 trace-enabled smoke run。

## Probe-Curve Strict-Split Score Audit

Command：

```bash
/home/shx/miniconda3/envs/dllm_env/bin/python analysis/analyze_probe_curve_split_score.py
```

Tracked outputs：

- `docs/paper_agent/probe_curve_split_score_audit.json`
- `docs/paper_agent/probe_curve_split_score_audit.md`
- `docs/paper_agent/probe_curve_split_score_audit.zh.md`

Result：

- split discipline：`5` 个 deterministic SHA256 task-id folds，且 thresholds 只在 train folds 上选择。
- rows：`1033`。
- feature_count：`24`。
- aggregate held-out trigger_count：`63`。
- true_long_precision：`47.62%`。
- failed_long_recall：`32.97%`。
- short_risk_rate：`22.22%`。
- current_pass_risk_rate：`7.94%`。
- strict_heldout_pass：`False`。

Fresh verification（2026-06-04）：

- unit test：`/home/shx/miniconda3/envs/dllm_env/bin/python -m unittest tests/test_analyze_probe_curve_split_score.py` -> `Ran 3 tests` / `OK`。
- compile：`/home/shx/miniconda3/envs/dllm_env/bin/python -m py_compile analysis/analyze_probe_curve_split_score.py` -> exit `0`。
- audit regeneration：`/home/shx/miniconda3/envs/dllm_env/bin/python analysis/analyze_probe_curve_split_score.py` -> `strict_heldout_pass=False heldout_triggers=63 short_risk=22.22%`。
- JSON assertions：确认 `cross_validation.aggregate_heldout` 下的 `trigger_count=63`、`short_risk_rate=0.2222`、`current_pass_risk_rate=0.0794`、`true_long_precision=0.4762`、`failed_long_recall=0.3297`、`strict_heldout_pass=False`。
- diff hygiene：`git diff --check` 对 intended files 通过。

Interpretation：简单 dependency-free multivariate probe-curve score 未通过 offline GPU gate。它的 short-risk 明显高于要求的 `5%` gate，也高于 single-feature 最佳 threshold 的 `8.70%` short-risk。因此，这是一条反对仅凭当前 probe-curve fields 启动 GPU smoke run 的 negative evidence。

## Paper Relevance

这支持一个狭窄但诚实的 paper claim：medium-length under-selection 可以通过 confidence-curve agreement 安全修复。它还不支持 broad CCF-A claim 或 SOTA claim。

## Next Result Needed

下一项结果应是以下之一：

- diagnostic feature snapshot 证明存在更强 long-tail signal；
- 更安全的 diagnostic signal、trace-enabled evidence，或显示没有 short-bucket regression 的 smoke GPU run；
- full same-hardware run 改善 long buckets；
- 或严谨 negative result，支撑转向 dynamic canvas 或 length regularization。


## 2026-10-14 最终交付追加：DreamCoder Base零训练迁移完成，其余两路阻塞

- DreamCoder原始Base固定64辅助矩阵8264/8264行，1033/164开发人口、seed42；2026-10-13 14:06 UTC退出0，技术检查/完整性通过，缺失/重复/技术失败/未恢复错误均0。全部SQLite payload与压缩逐行证据一致，输出均合法、64词元且无残mask。生成代码475ea4cea6e2a5caee0bc188df50d262083ac154；当前通用runner后续适配不影响这些已存行。
- global A/B/C/D=596/469/465/486；frontier=592/362/387/482（均/1033）。D−C净+21/+95，帮助/伤害57/36、169/74；行加权Δ=+2.03pp [0.31,3.69]、+9.20pp [6.54,11.86]，164题等权区间也均高于0。支持本辅助目标上的学习修正可迁移，不是三份DreamOn主线验证完成。
- C−B净−4/+25；D−B净+17/+120，global D−B区间含0，frontier总增益不能全部归因学习。D−A两顺序均−110（−10.65pp），头只部分恢复K2质量损失，未追平K1。长度可能影响结果，本轮未作长度归因。
- 本轮共享H200作业成本3.541866h/12h，无正式加速比；GPU评测进程已退出。旧DreamOn十组10330行完整保留复用，只算自身校准；Dream/DiffuCoder对应DreamOn本轮未找到可验证公开权重，原始Base下载阻塞且GPU未运行，质量未知。
- 完整证据：analysis_outputs/zero_training_transfer_20261013/dreamcoder_base/{per_case.jsonl.gz,summary.csv,paired_comparisons.csv,run_manifest.json,smoke_checks.json,integrity_audit.json,delivery_verification.json,exit.json}；SQLite/日志/背景负载原始数据本地保留。总报告docs/paper_agent/transfer_20261013/report.zh.md。
- 决策：本轮完成或明确阻塞后停止。不重试下载、不启动GPU、训练、调参/K4/隐藏状态头或新测试集。单生成种子、重复开发人口的区间不等于独立测试泛化。以后取得另两份DreamOn可靠权重，或根据证据决定重建/逐模型训练，均等待用户下一轮研究决定。
