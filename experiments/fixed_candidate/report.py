"""Render the Chinese decision report from recomputable compact evidence."""
import json
from experiments.fixed_candidate.run import OUT, PYTHON
from experiments.fixed_candidate.analyze import analyze


def get(name):
    return json.loads((OUT/name).read_text())


def ci(v,d=3):
    return '['+', '.join(f'{x:.{d}f}' for x in v)+']'


def main():
    analyze()
    q=get('quality_summary.json');p=get('paired_quality.json');t=get('timing_summary.json');tp=get('paired_timing.json')
    frozen=get('frozen_workpoints.json');sel=frozen['selected'];match=get('acceptance_match.json')
    iq=get('independent_summary.json');ip=get('independent_pairs.json');pop=get('independent_population.json')
    ver=get('verification.json');env=get('environment.develop.json');protocol=get('protocol.json')
    exclusive_time=ver.get('timing_source')=='exclusive'
    chosen=[sel[s] for s in ['A','B','C']]
    matched=frozen['matched_config']['id']
    alltimed=all(t.get(c,{}).get('n')==492 for c in q)
    same90=p['A_9->B_9'];same95=p['A_95->B_95'];tuned=p[sel['A']+'->'+sel['B']]
    tuned_i=ip.get(sel['A']+'->'+sel['B'])
    lines=[]
    def add(s=''):
        lines.append(s)
    add('# DreamOn 单行：全程固定候选、只重评分实验')
    add()
    timed=bool(t)
    add('本轮已执行实现校验、完整开发阈值矩阵、同状态放行率匹配、冻结配置、独立 MBPP 生成与可执行测试，以及真实GPU上的计时/诊断入口一致性校验。'+('同卡交错重复计时已执行。' if timed else '独占条件检查未通过，重复计时按用户授权延期，完整顺序和可执行续跑入口已冻结。')+'没有训练新头。普通 Git 保存压缩逐例证据；原始日志、逐轮画布和 SQLite 留在 `local/`。')
    add()
    add(f'**主要结果：** .90 下 B 相对 A 救回 {same90["rescue"]} 行、改错 {same90["regression"]} 行，净省 {-same90["delta_forward_total"]} 次前向；.95 下救回 {same95["rescue"]} 行、改错 {same95["regression"]} 行，净省 {-same95["delta_forward_total"]} 次。C 相对 B 的增量见下表，不能把 B 的收益当成廉价头收益：B 仍执行原 rank256 头的全词表投影与归一化。')
    add()
    if exclusive_time:
        add('**已补入独占冻结面板计时。** 质量验证仍对应首次按前向次数冻结的工作点；实际耗时最优点见exclusive_selection.json，若入选点改变，需要单独的新冻结验证，不用独立质量重调阈值。')
    else:
        add('**真实速度结论待定。** H200 上存在他人模型服务及多个生成任务，未干预任何进程。'+('以下墙钟时间及区间仅描述共享环境，即使区间支持该环境下更快，也不构成独占速度结论。' if timed else '独占时间及区间全部待测；本轮没有用不同负载下的质量生成耗时冒充计时对照。')+'按用户许可，先用前向次数选出待独占计时点；未宣布各组已经选出实际最快点。所有网格点的重复计时机会相同，真实墙钟最优点的选择仍需独占测量。')
    add()
    add('## 直接回答四个问题')
    add()
    add(f'① 同阈值下，B 在 .90/.95 的题等权质量差为 {same90["delta_base_pass_pp"]:+.3f}/{same95["delta_base_pass_pp"]:+.3f}pp，95% 区间分别 {ci(same90["base_pass_pp_ci95"])} / {ci(same95["base_pass_pp_ci95"])}。前向变化见下表；'+('独占时间及区间见计时列。' if exclusive_time else '独占真实时间未取得。'))
    add()
    add(f'② 调阈值后，首次按前向次数冻结的点为 A={sel["A"]}、B={sel["B"]}、C={sel["C"]}，部署对照为无头 {sel["K2"]}。B 相对满足开发质量约束的 A，题等权质量差 {tuned["delta_base_pass_pp"]:+.3f}pp {ci(tuned["base_pass_pp_ci95"])}，前向变化 {tuned["delta_forward_total"]:+d}；放行率匹配的 A={matched}，阈值 {match["A_threshold"]:.9f}。完整解码结果单列；实际速度只能依据独占计时区间判断。')
    matched_effect=p[matched+'->'+sel['B']]
    k2_effect=p[sel['K2']+'->'+sel['B']]
    match_ok=q[matched]['base_pass_rate']>=frozen['quality_floor_base_pass_rate']
    add(f' 匹配A完整解码后{"达到" if match_ok else "未达到"}同一开发质量门槛；B−匹配A为 {matched_effect["delta_base_pass_pp"]:+.3f}pp {ci(matched_effect["base_pass_pp_ci95"])}、{matched_effect["delta_forward_total"]:+d} 次前向。B−无头K2为 {k2_effect["delta_base_pass_pp"]:+.3f}pp {ci(k2_effect["base_pass_pp_ci95"])}、{k2_effect["delta_forward_total"]:+d} 次前向；旧头实际成本仍须由待测墙钟结算。')
    add(' 开发点估计进入K1−1pp范围只取得选点资格；'+('B−A配对区间支持损失不超过1pp。' if tuned['acceptable_1pp_supported'] else 'B−A配对区间仍允许超过1pp的退化，开发证据未能判定损失可接受。'))
    add()
    if tuned_i:
        verdict='支持该固定点相对A损失不超过1pp' if tuned_i['acceptable_1pp_supported'] else '仍允许超过1pp的退化，未能判定损失可接受'
        add(f'③ 独立集 B−A 质量差 {tuned_i["delta_base_pass_pp"]:+.3f}pp，95% 区间 {ci(tuned_i["base_pass_pp_ci95"])}：{verdict}。开发集为反复使用及选点人口，其区间不是泛化确证。'+('独占时间已补入，须结合下面各对照的质量/时间区间判断。' if exclusive_time else '独占时间缺项，因此“可接受损失且实际更快”的联合结论未能判定。'))
        k1_i=ip['K1->'+sel['B']]
        k1_verdict='支持损失不超过1pp' if k1_i['acceptable_1pp_supported'] else '仍允许超过1pp损失，未能判定'
        add(f' 相对质量参照K1，独立集 B−K1 为 {k1_i["delta_base_pass_pp"]:+.3f}pp {ci(k1_i["base_pass_pp_ci95"])}：{k1_verdict}。')
        tt=tp.get(sel['A']+'->'+sel['B'])
        if tt:
            tv='区间支持当前计时环境下更快' if tt['supports_faster_in_measured_environment'] else '区间仍允许无加速或变慢，未能判定更快'
            add(f' {"独占" if exclusive_time else "共享"}计时中B/A加速比为 {tt["speedup_a_over_b"]:.4f} {ci(tt["speedup_ci95"],4)}，{tv}。')
    add()
    ik2=ip[sel['K2']+'->'+sel['B']]
    add(f' 独立集无头K2通过 {iq[sel["K2"]]["passed"]}/{iq[sel["K2"]]["n"]}、{iq[sel["K2"]]["forwards"]} 次前向；B为 {iq[sel["B"]]["passed"]}/{iq[sel["B"]]["n"]}、{iq[sel["B"]]["forwards"]} 次。B相对K2质量差 {ik2["delta_base_pass_pp"]:+.3f}pp {ci(ik2["base_pass_pp_ci95"])}，并多 {ik2["delta_forward_total"]} 次主模型前向。没有证据表明B优于这个无头部署对照。')
    add('④ 暂不建议直接进入廉价小头训练阶段。固定候选评分相对无头K4有跨数据的正向信号，但独立集无头K2在通过数和主模型前向点估计上均更好；仅降低头成本不能消除复制B决策时的额外主模型前向。先完成冻结计时并补足相对K1/K2的1pp质量证据，再决定训练。全程B与C差异很小不等于旧头投影已便宜；只省前向不能写成已经实现加速。')
    add()
    add('## 同阈值与入选点')
    add()
    for suffix in ['9','95']:
        a,b,c=[q[s+'_'+suffix]['forwards'] for s in ['A','B','C']]
        cells=p[f'B_{suffix}->C_{suffix}']['token_forward_cells']
        same=sum(cells.get('same_'+k,0) for k in ['fewer','equal','more'])
        threshold=float('0.'+suffix)
        add(f'阈值 {threshold}：B保留C相对A前向节省的 {100*(a-b)/(a-c):.2f}%；B/C最终词元相同 {same}/1033 行。')
    add()
    add('质量分母每行配置 1033 个填空 / 164 个基础题；计划计时分母为固定 164 行（每基础题 1 行）×3 次。若有时间列则为每次完整面板总时间的均值，加载、评分、影子评分和日志均排除；待测不等于0秒。')
    add()
    add('|配置|阈值|通过/1033|题等权%|总前向|实际头调用|164题生成秒|')
    add('|---|---:|---:|---:|---:|---:|---:|')
    cfg={c['id']:c for c in frozen['timing_configs']}
    ids=list(dict.fromkeys(['K1','A_9','B_9','C_9','A_95','B_95','C_95',*chosen,sel['K2'],matched]))
    for c in ids:
        s=q[c];th=cfg[c]['threshold'];seconds=t.get(c,{}).get('mean_panel_total_sec')
        add(f'|{c}|{th if th is not None else "off"}|{s["passed"]}|{100*s["base_pass_rate"]:.3f}|{s["forwards"]}|{s["head_calls"]}|{seconds:.3f}|' if seconds is not None else f'|{c}|{th if th is not None else "off"}|{s["passed"]}|{100*s["base_pass_rate"]:.3f}|{s["forwards"]}|{s["head_calls"]}|待测|')
    add()
    add('|比较（后者−前者）|救回/改错行|题等权质量差pp [95%CI]|总前向差|Δ秒/题 [95%CI]|加速比（前/后）[95%CI]|')
    add('|---|---:|---|---:|---|---|')
    for key,v in p.items():
        tv=tp.get(key)
        timing=f'{tv["speedup_a_over_b"]:.4f} {ci(tv["speedup_ci95"],4)}' if tv else '待测'
        delta=f'{tv["delta_per_case_sec"]:+.5f} {ci(tv["delta_per_case_sec_ci95"],5)}' if tv else '待测'
        add(f'|{key}|{v["rescue"]}/{v["regression"]}|{v["delta_base_pass_pp"]:+.3f} {ci(v["base_pass_pp_ci95"])}|{v["delta_forward_total"]:+d}|{delta}|{timing}|')
    add()
    add('前向区间、行等权质量区间、逐题配对时间差及慢尾见 `paired_quality.json` / `paired_timing.json`。加速比用相同题集总耗时之比计算；先把3次时间在题内平均，再按基础题重采样，重复次数不增加独立样本数。')
    add()
    add('## 预定网格：全部质量—耗时')
    add()
    add(f'合格门槛：K1题等权 {100*q["K1"]["base_pass_rate"]:.3f}% −1pp = {100*frozen["quality_floor_base_pass_rate"]:.3f}%。每组同八点；精确配置复用历史质量一次，时间须在同一冻结计时实验中重测，当前状态见时间列。下列合格标记仅用点估计，不等价于非劣区间已通过。')
    add()
    add('|组/配置|通过|题等权%|总前向|164题生成秒|合格|')
    add('|---|---:|---:|---:|---:|---|')
    for c in frozen['timing_configs']:
        cid=c['id'];s=q[cid];ts=t.get(cid,{}).get('mean_panel_total_sec')
        times=f'{ts:.3f}' if ts is not None else '待测'
        add(f'|{cid}|{s["passed"]}|{100*s["base_pass_rate"]:.3f}|{s["forwards"]}|{times}|{"是" if s["base_pass_rate"]>=frozen["quality_floor_base_pass_rate"] else "否"}|')
    add()
    add('机器表为 `quality_time.tsv`。原 K2 四点均按同一质量规则比较，入选无头点纳入冻结计时清单及独立验证。待测或共享卡环境不能用这张时间表改写“已找到真正最快点”。')
    add()
    add('## 放行率匹配：同状态诊断与完整解码分开')
    add()
    add(f'状态先固定为164题面板 A/.95 的完整轨迹，收集全部 {match["states"]} 个合格普通词机会，未按分歧挑样本。在完全相同状态、相同 y_p 上，B/{match["B_threshold"]} 放行 {match["B_accept"]} 次（{100*match["B_rate"]:.3f}%），匹配 A/{match["A_threshold"]:.9f} 放行 {match["A_accept"]} 次（{100*match["A_rate"]:.3f}%），差 {100*match["rate_gap"]:+.4f}pp。A放/B拒={match["A_accept_B_reject"]}，A拒/B放={match["A_reject_B_accept"]}；双方放={match["both_accept"]}、双方拒={match["both_reject"]}。')
    add()
    add('匹配阈值确定后，A从第一轮完整重新解码；其质量、成本和与B配对见前表。如下自然轨迹事件分母不同，只报告各自比率，不直接配对。影子评分不进入计时。')
    add()
    add('|完整自然轨迹|普通额外机会|放行|放行率%|')
    add('|---|---:|---:|---:|')
    for c in [sel['A'],matched,sel['B'],sel['C']]:
        a=q[c]['ordinary_acceptance']
        add(f'|{c}|{a["attempts"]}|{a["accepts"]}|{100*a["rate"]:.3f}|')
    add()
    add('## 独立验证（选点前冻结，未再调阈值）')
    add()
    add(f'使用服务器已缓存 EvalPlus `MbppPlus-v0.1.0`，采用其中原 MBPP 可执行断言，**没有使用 EvalPlus 扩展 plus tests**。原始399基础题；每题在入口函数内枚举单物理行AST语句，以固定task-ID SHA选1行做填空，保留原前后文。排除 {len(pop["excluded"])} 题后为 {pop["retained_base_tasks"]} 题 / 同数填空；原因逐题保存在 `independent_population.json`（canonical测试不通过、无可选单行、与HumanEval函数体AST重叠）。')
    add('版本边界：本地vendor缓存标记v0.1.0，实际文件SHA见population清单，不声称与上游压缩资产逐字节相同。[上游发布记录](https://github.com/evalplus/mbppplus_release/releases)说明v0.1.0有399题，后续v0.2.0移除部分问题后剩378题。本轮按先前固定缓存执行，没有看到模型结果后换题；canonical通过只证明当前断言可运行，不能证明测试完备或oracle无误。')
    add()
    add('完整程序AST和去docstring函数体AST与开发题核对；保留集精确重叠0。检查不能排除语义重复，也不能证明预训练无污染。Git所有分支提交信息及现有项目协议/manifest未找到该缓存参与本项目选头/阈值的记录；缓存来自vendor Qwen评测目录，不把其vendor历史输出作为本项目选点证据。独立身份只相对本项目开发/选点过程。HumanEval多行和重新拆分164题未用作独立测试。')
    add()
    add('|冻结配置|通过/独立填空|题等权%|前向|头调用|3秒超时|')
    add('|---|---:|---:|---:|---:|---:|')
    for c,s in iq.items():
        add(f'|{c}|{s["passed"]}/{s["n"]}|{100*s["base_pass_rate"]:.3f}|{s["forwards"]}|{s["head_calls"]}|{s["timeouts"]}|')
    add()
    add('|独立比较|救回/改错|质量差pp [95%CI]|区间支持不低于−1pp|')
    add('|---|---:|---|---|')
    for key,v in ip.items():
        add(f'|{key}|{v["rescue"]}/{v["regression"]}|{v["delta_base_pass_pp"]:+.3f} {ci(v["base_pass_pp_ci95"])}|{"是" if v["acceptable_1pp_supported"] else "否，未能判定"}|')
    add()
    add('## 成本来源与长尾')
    add()
    add('R=O−S+Z逐例及总量都成立。O是普通提交，S是每轮首个普通词以外的额外提交，Z是零普通提交轮。以下Δ均为后者−前者，保留结构零普通轮，未把扩展/删除忽略。')
    add()
    add('|比较|ΔR|ΔO|ΔS|ΔZ|同词元前向少/同/多|异词元少/同/多|')
    add('|---|---:|---:|---:|---:|---|---|')
    for key,v in p.items():
        c=v['token_forward_cells']
        a='/'.join(str(c.get('same_'+x,0)) for x in ['fewer','equal','more'])
        b='/'.join(str(c.get('changed_'+x,0)) for x in ['fewer','equal','more'])
        add(f'|{key}|{v["delta_forward_total"]}|{v["delta_O"]}|{v["delta_S"]}|{v["delta_Z"]}|{a}|{b}|')
    add()
    add('按基础题汇总时，把该题全部填空词元向量作为输出；全部填空一致才记“同输出”，成本比较用该题前向总数。')
    add()
    add('|比较|基础题同输出且总前向少|基础题总前向更多|基础题有通过结果改变|')
    add('|---|---:|---:|---:|')
    for key,v in p.items():
        add(f'|{key}|{v["base_task_token_forward_cells"].get("same_fewer",0)}|{v["slower_base_tasks"]}|{v["changed_pass_base_tasks"]}|')
    add()
    add('|配置|扩展总数|前向 p50/p95/p99/max|扩展 p50/p95/p99/max|零普通轮|')
    add('|---|---:|---|---|---:|')
    for c in ids:
        s=q[c]
        ft='/'.join(f'{s["forward_tail"][k]:g}' for k in ['p50','p95','p99','max'])
        et='/'.join(f'{s["expand_tail"][k]:g}' for k in ['p50','p95','p99','max'])
        add(f'|{c}|{s["expands"]}|{ft}|{et}|{s["Z"]}|')
    add()
    for key in ['A_9->B_9','A_95->B_95',sel['A']+'->'+sel['B']]:
        v=p[key];focus=v['focus_139_L5'];f=focus[0]['delta_forward'] if focus else 0
        share=(100*(-f)/v['net_saved_forwards']) if v['net_saved_forwards'] else 0
        top1=100*(v['top1_share_gross'] or 0);top10=100*(v['top10_share_gross'] or 0)
        add(f'- {key}：139/L5贡献 {-f:+d} 次节省，占净节省 {share:.2f}%；最大单例/前10例占总正向节省 {top1:.2f}%/{top10:.2f}%。净节省={v["net_saved_forwards"]}，正向节省合计={v["gross_saved_forwards"]}。')
    add()
    add('完整逐题时间差和耗时慢尾写入 `paired_timing.json`，未取得计时时该文件为空，不伪造区间；同输出却前向更多与质量变化分开计数。139首轮状态是实现校验，不是总体收益解释的唯一依据。')
    add()
    add('## 实现、来源与统计边界')
    add()
    add(f'- 起点提交 `{protocol["reference_commit"]}`；旧生成 `{protocol["historical_generation_commit"]}`；旧矩阵报告 `{protocol["historical_report_commit"]}`。本轮首个实现执行提交 `{env["execution_commit"]}`；每条生成/计时记录有实际执行版本，冻结阶段版本在 `frozen_workpoints.json`。历史源码未修改。')
    add(f'- 模型 `{protocol["model"]["id"]}` revision `{protocol["model"]["revision"]}`，本地snapshot见protocol；bf16。原KL/full/best rank256冻结头FP32、lambda1，SHA256 `{protocol["head"]["sha256"]}`。不训练、不改权重。')
    add('- global K4、batch1、原seed42随机键、T=.2/top_p=.9；阈值用合法屏蔽后T=1全词表概率。slot0唯一豁免、选位、链、原生结构动作、64初始长度/64扩展预算/256轮及3秒评分不变。B拒绝遵循原同链传播，后续上下文自然分开；所有实际提交词来自该状态主模型。B既不抽q，也不存在假想q结构刷新。')
    add(f'- 开发数据revision `{protocol["data_revision"]}`，pinned evaluator `{protocol["evaluator_revision"]}`。同case/output评分缓存复用，普通失败/超时不重抽。环境为H200 NVL、torch {env["model_metadata"]["torch_version"]} / CUDA {env["model_metadata"]["cuda_version"]}；精确pip环境见environment.develop.json。')
    add('- 质量区间：5000次基础题整组bootstrap，seed20261201；题内全部填空一起抽取。时间先题内平均重复，再抽题，按题总时间比求加速；95%为逐项区间，未做多重比较校正。开发搜索和事后入选区间有选择偏差，独立验证才用于选点后质量判断。')
    add('- 可执行计时入口完整覆盖decode到退出、主模型、旧头、词表投影、采样、结构与同步；无详细轨迹、观察器、影子评分、测试运行和模型加载。每配置预热；每题/重复旋转方法顺序；执行时逐条检查输出/计数与质量行相等。当前无独占窗口时保存timing_deferred.json（实际PID检查）、timing_schedule.jsonl.gz及续跑命令，未进入正式计时。GPU实现面板已核对记录/非记录路径输出完全一致。')
    add('- 实现校验：A/C .90/.95固定4题8组，与未改历史入口逐轮、最终词元、前向和头计数核对；补充全部event/canvas字段核对。B→p恒等且候选抽样次数等于候选求值次数，无额外头候选抽样；B禁止调用头抽样函数、所有raw=final；139/L5首轮 return 为 .933615565→.963578820。全程B轮数未作为通过条件。CPU验证与local diff review，无独立reviewer（项目禁用）。')
    add()
    add('## 复算、续跑与实际未完成项')
    add()
    add('在仓库根目录执行（分析仅依赖numpy和压缩结果，不加载GPU）：')
    add('```bash')
    add(f'{PYTHON} -m experiments.fixed_candidate.report')
    add(f'{PYTHON} -m unittest tests.threshold_eval.test_fixed_candidate tests.threshold_eval.test_fixed_analysis tests.threshold_eval.test_fixed_contingency tests.threshold_eval.test_threshold -v')
    add('```')
    add()
    add('取得独占GPU后，按冻结名单直接续跑：')
    add('```bash')
    add(frozen['exclusive_resume_command'])
    add('```')
    add('该命令遇到他人GPU进程会退出，不终止任何进程；独占记录写独立ledger种类及 `timing_exclusive.jsonl.gz`，保留共享记录。独占扫描后应重新按同一质量约束选择墙钟最快点；若改变入选点，须作为后续单独冻结版本，不回写本轮独立验证结果或用独立质量调阈值。')
    add()
    add(f'本轮开发完整性：{ver["quality_rows"]} 唯一质量行、{ver["quality_configs"]} 配置；全部四锚点一致，R=O−S+Z全部通过。计时实际 {ver["timing_rows"]} 条，计划 {len(frozen["timing_configs"])}×164×3={len(frozen["timing_configs"])*492} 条，完整={alltimed}，状态={ver.get("timing_source","pending")}。独立验证 {ver["independent_rows"]} 条。')
    add()
    if exclusive_time:
        add('已补入独占计时；实际最快点若不同于首次冻结点，其独立验证属于后续新冻结版本。质量区间仍需满足1pp规则，不能仅凭计时加速宣布目标成立。本轮没有训练新头。')
    else:
        add('**实际未完成项：独占条件真实耗时及其差值/慢尾区间、按独占实测时间选出的最快工作点及其后续独立验证。** 本轮已完成共享卡上的全部开发矩阵、冻结点独立质量验证、计时实现和GPU模式校验；多个他人任务下没有强行运行耗时很长且不能回答真实速度问题的共享计时。不能宣布在1pp可接受损失内实现真实加速，也未训练廉价小头。')
    (OUT/'report.zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
