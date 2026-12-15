"""Render the verified portable measurements. Do not infer generation from score replay."""
import json

from .common import A, B, CONTROLS, K2, MS, OUT, REPLAY, read_jsonl


def speed_verdict(delta):
    if delta['hi'] < 0:
        return '本窗口更快'
    if delta['lo'] > 0:
        return '本窗口更慢'
    return '区间含零，不能确认稳定加速'


def margin_verdict(diff):
    if diff['lo'] >= -1:
        return '支持 1 个百分点容差'
    if diff['hi'] < -1:
        return '质量损失超过 1 个百分点'
    return '区间跨容差下限，证据不足'


def ci(x, digits=3):
    return '{0:.{3}f} [{1:.{3}f}, {2:.{3}f}]'.format(x['estimate'], x['lo'], x['hi'], digits)


def load(stem):
    return json.loads((OUT / (stem+'.json')).read_text())


def main():
    check, lock, stats = map(load, ('verification', 'selection', 'accuracy'))
    selected = lock['selected']
    assert selected == check['selected']
    restored = load('restoration')
    groups, times = stats['groups'], load('scoring_summary')
    quality, window, timings = map(load, ('quality_summary','timing_window','timing_summary'))
    env = load('environment')
    rows, elapsed = quality['methods'], timings['methods']
    lines = []
    add = lines.append
    add('# DreamOn 局部评分能省多少时间')
    add('')
    if selected:
        q = rows[selected]
        add(f"按评分耗时与动作分歧规则选中 **{selected}**。独立生成通过 **{q['passed']}/1033**，"
            f"基础题等权通过率 {q['base_rate']['estimate']:.3%}，共 {q['forward_count']} 次前向，"
            f"保留 B 相对 A 前向收益的 {q['retained']:.2%}。")
        main_pair = elapsed[selected]['vs'][B]
        add(f"相对 B 的端到端时间差为 {ci(main_pair['delta_sec'])} 秒，{speed_verdict(main_pair['delta_sec'])}。"
            f"相对 K2，{speed_verdict(elapsed[selected]['vs'][K2]['delta_sec'])}。")
        ratio = times['fused'][selected]['vs_B']['speedup']['estimate']
        fraction = -main_pair['delta_sec']['estimate'] / elapsed[B]['panel_seconds']['estimate']
        add(f"评分模块加速 {ratio:.3f} 倍，完整生成时间减少 {fraction:.3%}。"
            f"同一面板的主模型前向由 {elapsed[B]['forward_count']} 次变为 {elapsed[selected]['forward_count']} 次。"
            '应分别看待投影运算量、前向次数和实际墙钟。')
    else:
        add('四档均未缩短评分总时间。依协议只执行 B 与回放诊断，未开展局部方案完整生成。')
    add('')
    add(f"使用 {env['model']['id']}，revision `{env['model']['revision']}`，BF16 主模型、FP32 KL/full/best rank256 头。"
        f"计时执行版本 `{window['execution_commit']}`，{env['model_metadata']['device_name']} 逻辑 0，"
        f"Torch {env['model_metadata']['torch_version']}，CUDA {env['model_metadata']['cuda_version']}。"
        'HumanEval 单行，global entropy，K4，固定阈值 .90，seed 42。沿用原抽样、合法性、结构操作与 3 秒官方评测。'
        '详见[协议与命令](protocol.zh.md)、[运行环境](environment.json)和[复核记录](verification.json)。')
    add('')
    add('## 同一状态的决策与概率误差')
    add('')
    add(f"先跑指定六例，再跑完全部 1033 个自然 B_9 填空。历史词元和 {restored['calls']} 个真实调用的前词、原候选、轮次、槽位、目标、键及 p、q 全部吻合。"
        '955 个通过、6036 次前向、1027 个有评分的填空、3996 次放行、2773 次暂缓。只有 q 控制轨迹。')
    add('')
    add('| 方法 | MAE | P95 | P99 | 最大误差 | 动作一致 | 额外放行 | 额外暂缓 | 分歧填空 | 原概率质量覆盖 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    names = [f'M{m}' for m in MS]
    for name in ['p90','p_oof',*names]:
        v = groups[name]['all']
        err = v['abs_error']
        cover = format(v['mean_coverage'], '.3%') if name in names else '—'
        add(f"| {name} | {err['mean']:.6f} | {err['p95']:.6f} | {err['p99']:.6f} | {err['maximum']:.6f} | "
            f"{v['agreement']:.3%} | {v['extra_accept']} | {v['extra_defer']} | {v['cases_disagree']} | {cover} |")
    add('')
    above = [n for n in names if groups[n]['all']['agreement'] > .99]
    add(f"只修正候选有 {groups['M0']['all']['disagreements']} 次分歧。"
        f"观测一致率超过 99% 的档位为 {'、'.join(above) or '无'}，M128 有 {groups['M128']['all']['disagreements']} 次分歧。"
        '在已测档位中，M32 首次超过 99%，没有一档完全恢复动作。99% 只作描述。'
        '五折阈值只在其他四折拟合，用来比较原概率的动作预测。')
    add('')
    add('| 条件 | 调用 | M0 分歧 | M8 分歧 | M32 分歧 | M128 分歧 |')
    add('|---|---:|---:|---:|---:|---:|')
    parts = {'near':'q 距 .90 至多 .05', 'up':'旧头升分', 'down':'旧头降分'}
    for k in range(1, 4):
        parts[f'prior_count_{k}'] = f'{k} 个普通前词'
        parts[f'slot_{k}'] = f'槽位 {k}'
    for group, label in parts.items():
        add('| '+label+' | '+str(groups['M0'][group]['n'])+' | '+
            ' | '.join(str(groups[n][group]['disagreements']) for n in names)+' |')
    add('')
    v = groups['M128']['all']
    add(f"M128 的平均 R 为 {v['mean_R']:.6f}，平均 T 为 {v['mean_T']:.6f}。"
        f"离线换回 T 后，MAE 为 {v['oracle_abs_error']['mean']:.3g}，四种规模合计 {sum(groups[n]['all']['oracle_disagreements'] for n in names)} 次动作分歧。"
        f"M128 额外放行中 {v['extra_accept_T_gt_R']} 次 T 大于 R，额外暂缓中 {v['extra_defer_T_lt_R']} 次 T 小于 R。主要误差来自把尾部修正倍率近似为 1。"
        '见[完整分组](accuracy.json)、[逐事件记录](events.jsonl.gz)、[首分歧](first_disagreements.jsonl.gz)和[留出折](oof.jsonl.gz)。')
    add('')
    add('## 单次真实评分')
    add('')
    add('面板为旧 protocol.json 的 timing_cases。164 题各一个填空，B 有 1395 次前向和 1281 次真实评分。'
        '表内为每轮总秒数，普通版和融合版各有单独的 B 对照。每个方法每次均独立从原始输入计到标量回传和阈值判断。')
    add('')
    add('| 方法 | 普通版秒 | 融合版秒 | 融合版微秒/次 | 融合版减 B 秒 [95% 区间] | B / 方法 [95% 区间] |')
    add('|---|---:|---:|---:|---:|---:|')
    for n in [B, *names]:
        v = times['fused'][n]
        add(f"| {n} | {times['plain'][n]['panel_seconds']:.5f} | {v['panel_seconds']:.5f} | {v['per_call_us']:.1f} | "
            f"{ci(v['vs_B']['delta_sec'],5)} | {ci(v['vs_B']['speedup'])} |")
    add('')
    add(f"[选择记录](selection.json)于 {lock['locked_at']} 写入。复用截断前排序，在 GPU 上从合法掩码找最近前词、读候选和竞争词的行并融合点积。"
        '完整头还会重复验证掩码并回传布尔标量。计时差包含访存、接口和同步成本。'
        '[原版调用](scoring_plain.jsonl.gz) · [融合调用](scoring_fused.jsonl.gz) · [组件和区间](scoring_summary.json)。')
    if selected:
        dense = times['fused'][B]['instrumented_component_median_us']
        local = times['fused'][selected]['instrumented_component_median_us']
        add(f"单独插桩的前 64 次调用中，旧头接口中位数 {dense['old_interface']:.2f} 微秒，"
            f"其中输出投影 {dense['dense_output']:.2f} 微秒。{selected} 选词与投影中位数 "
            f"{local['select_and_project']:.2f} 微秒。线上仍计算完整原分布。"
            '先前的[重负载快照核算](archive/report.zh.md)独立保存，不参与正式选择和计时。')
    add('')
    add('## 从初始画布生成')
    add('')
    add('| 配置 | 通过 | 填空率 | 题等权 | 救回/改错对 B | 词元同 B | 前向 | 完整/局部调用 | O | S | Z | 扩展/删除 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name in [*CONTROLS] + ([selected] if selected else []):
        v = rows[name]
        add(f"| {name} | {v['passed']} | {v['infill_rate']:.3%} | {v['base_rate']['estimate']:.3%} | "
            f"{v['rescue']}/{v['harm']} | {v['same_tokens']} | {v['forward_count']} | {v['head_calls']}/{v['local_calls']} | "
            f"{v['O']} | {v['S']} | {v['Z']} | {v['expand_count']}/{v['delete_count']} |")
    add('')
    add('所有填空均满足前向 = O−S+Z。O 是普通提交总数，S 为每轮超出首个的普通提交之和，Z 为零普通提交轮数。五个对照沿用同配置完整历史质量。')
    if selected:
        add(f"入选方法自行生成，{rows[selected]['changed_scores']} 个变化字符串用原官方评测器重测。")
        for ref in (B,'K1',K2):
            delta = quality['selected_minus_reference'][ref]['quality_pp']
            add(f"相对 {ref} 的题等权通过率差为 {ci(delta)} 个百分点，{margin_verdict(delta)}。")
        if quality['selected_minus_reference'][K2]['quality_pp']['lo'] <= 0:
            add('相对 K2 的质量差区间包含零，无法确认质量更高。')
        add('')
        changes = sorted(read_jsonl(OUT / 'propagation.jsonl.gz'), key=lambda r: -r['forward_delta'])
        add(f"有 {len(changes)} 个填空发生首次动作分歧，其中 {sum(r['slow'] for r in changes)} 个多用至少 3 次前向。"
            f"入选方法的 P95、P99、最大前向依次为 {q['slow_tail']['p95']:.2f}、{q['slow_tail']['p99']:.2f}、{q['slow_tail']['maximum']}。")
        for x in changes:
            if x['slow'] or x['harm'] or x['rescue'] or x is changes[0] or x['b_output'] != x['local_output']:
                f = x['first']
                same = '救回' if x['rescue'] else ('改错' if x['harm'] else '判定不变')
                a, z = x['b_suffix'], x['local_suffix']
                add(f"\n- {x['task_id'].split('HumanEval/')[-1]} 首次分歧在第 {f['round']} 轮槽 {f['slot']}、目标 {f['target']}（从零计）。"
                    f"q={f['q']:.6f}，局部={f['score']:.6f}。本轮提交数从 {len(a[0]['submitted'])} 变为 {len(z[0]['submitted'])}，"
                    f"含本轮剩余轮数从 {len(a)} 变为 {len(z)}，{same}。")
        add('')
        add('[逐例传播与慢尾分析](trajectory_notes.zh.md) · [分歧后的两条轨迹](propagation.jsonl.gz) · [逐例质量](quality.jsonl.gz) · [慢尾和区间](quality_summary.json)。')
    add('')
    add('## 端到端墙钟')
    add('')
    load_info = timings['load']
    add(f"同一进程按题相邻串行，循环换序 {window['repetitions']} 轮，共 {window['rows']} 行。"
        f"采集 {load_info['samples']} 次 GPU 负载，{load_info['samples_with_other_gpu_processes']} 次有其他计算进程。"
        f"采样平均 GPU 利用率 {load_info['utilization']['mean']:.1f}%。"
        '表中为每轮面板总秒数。主模型 CUDA 时间与评分墙钟来自独立插桩运行，不能直接相加替代正式墙钟。')
    if len(env['final']['compute_processes']) > 1:
        add('正式墙钟窗口结束后，独立插桩结束时已观测到其他计算进程，模块时间可能受共享负载影响。')
    add('')
    add('| 方法 | 总秒数 [95% 区间] | 前向 | 完整/局部/回放 | 主模型秒 | 评分秒 |')
    add('|---|---:|---:|---:|---:|---:|')
    for cid in window['methods']:
        v = elapsed[cid]
        add(f"| {cid} | {ci(v['panel_seconds'])} | {v['forward_count']} | {v['head_calls']}/{v['local_calls']}/{v['replayed_scores']} | "
            f"{v['profile_model_cuda_sec']:.3f} | {v['profile_score_wall_sec']:.4f} |")
    add('')
    for cid in ([selected] if selected else []) + [REPLAY]:
        for ref, val in elapsed[cid]['vs'].items():
            add(f"- {cid} 相对 {ref}，时间差 {ci(val['delta_sec'])} 秒，倍率 {ci(val['speedup'])}，{speed_verdict(val['delta_sec'])}。")
    add('')
    add('回放经完整逐轮轨迹和终态验收，1281 次逻辑评分无真实旧头调用。它仅诊断移除评分计算的影响。'
        '区间采用 164 题整组配对百分位 bootstrap，10000 次，种子 20261215，保留同题所有填空和轮次。'
        '同一窗口的配对区间不能涵盖其他负载窗口或新数据的不确定性。单个生成种子，不能据此推广到其他任务。')
    if selected:
        possible = -elapsed[REPLAY]['vs'][B]['delta_sec']['estimate']
        observed = -elapsed[selected]['vs'][B]['delta_sec']['estimate']
        if possible > 0:
            add(f"保持 B 轨迹的近免费回放平均省 {possible:.3f} 秒，"
                f"约占 B 总时间的 {possible/elapsed[B]['panel_seconds']['estimate']:.2%}。"
                f"局部法实际省时占该观察差额的 {observed/possible:.1%}。回放有读取开销，差额仅作诊断。")
    add('')
    add('[正式计时](generation_timing.jsonl.gz) · [按题时间统计](timing_summary.json) · [负载](generation_gpu.jsonl.gz) · [回放验收](replay_validation.jsonl.gz) · [模块计时](profile.jsonl.gz)。')
    add('')
    add('本阶段未改动任何权重或正式阈值。若目标是缩小剩余分歧，优先验证尾部归一化改进。现有结果未直接检验重新训练的增益，不据此启动第二阶段。')
    (OUT / 'report.zh.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
