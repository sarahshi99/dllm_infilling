"""Render the Chinese appendix from the portable results, without a model."""
from collections import defaultdict
import numpy as np

from .stats import paired, wall_difference
from .verify import OUT, HISTORY, files, rows, weights, bounds, check


def interval(v,c,precision=3):
    fmt = f'+.{precision}f'
    return f'{v:{fmt}} [{c[0]:{fmt}}, {c[1]:{fmt}}]'


def controls():
    grouped = defaultdict(dict)
    for r in rows('quality',HISTORY):
        grouped[r['config']][r['task_id']] = r
    return {name:paired(g,grouped['B_9']) for name,g in grouped.items()}


def compare_modules(source):
    # One row per (case, repetition) for generation, many scoring states for a case.
    times = {name:np.zeros((164,5)) for name in ('B_9','M128')}
    for r in rows(source):
        i = int(r['task_id'].split('/')[-2])
        for name,x in times.items():
            x[i,r['rep']] += (r['ns'][name]/1e9 if source=='scoring'
                               else r['measurements'][name]['generation_sec'])
    a,b = times['M128'],times['B_9']
    d = wall_difference(a,b)
    check(bounds((weights(164)@(a-b)).mean(1)),d['ci_s'])
    return interval(d['mean_batch_delta_s'],d['ci_s'])


def main():
    q,pairs,tails,timer = map(files,['quality_summary','paired','tails','timing_summary'])
    b = controls()
    primary = timer['primary']
    seeds = (20261216,20261217,20261218)
    students = [f'{model}_{seed}' for model in ('S_D','S_D1') for seed in seeds]
    references = ['B_9','M128','A_9','K1','K2_9','C_9']
    order = references + ['Teacher',*students,'S_C_20261216','P_match','Q_match']
    assert set(order)==q.keys()
    lines = []
    def table(header,data):
        lines.extend(['|'+header+'|','|---|'+'---:|'*header.count('|')])
        lines.extend('|'+'|'.join(map(str,r))+'|' for r in data)
        lines.append('')

    lines += ['# 自主生成与计时明细','',
              '[主报告](report.zh.md) · [OpenCoder 分层](opencoder.zh.md) · [协议及实际命令](protocol.zh.md)','',
              '## 每种策略的计数','',
              '每行含 1,033 个单行填空。Q 在 164 道基础题间等权。R 是常规前向，J 只计评分用的主模型重算。'
              '评分列为固定候选调用数，C_9 的 6,769 次为旧头重选。旧头列指实际前向调用，M128 只用融合局部算子。'
              '无评分或重选时不定义固定候选放行率。保留率为 (6761−R)/725，超过 100% 只说明轮次更少。','']
    core,ops,quality = [],[],[]
    for n in order:
        v = q[n]
        accept = '—' if v['accepts'] is None else f"{v['accepts']} ({100*v['release']:.2f}%)"
        core.append([n,v['forward_count'],v['J'],v['total_nfe'],v['scores'],v['head_calls'],accept,
                     f"{100*v['fraction_retained']:.2f}%"])
        ops.append([n,*[v[k] for k in ('O','S','Z','expand_count','delete_count','unfinished')],
                    f"{v['R_p95']:.0f} / {v['R_p99']:.2f} / {v['R_max']}",v['R_ge20'],v['R_ge20_total']])
        d = pairs[n]['B_9'] if n in pairs else b[n]
        quality.append([n,f"{v['passed']} ({100*v['passed']/1033:.2f}%)",
                        f"{v['Q_pct']:.3f} [{v['Q_ci'][0]:.3f}, {v['Q_ci'][1]:.3f}]",
                        f"{v['R_mean']:.3f} [{v['R_mean_ci'][0]:.3f}, {v['R_mean_ci'][1]:.3f}]",
                        f"{d['wins']} / {d['losses']}",d['same_tokens']])
    table('策略|通过数（填空率）|Q % [95% 区间]|每填空 R [95% 区间]|相对 B 救回 / 改错|与 B 同词元',quality)
    table('策略|R|J|R+J|评分或重选|旧头|放行（占评分）|保留率',core)
    lines += ['O 是普通提交总量，S 是每轮首个以外的普通提交总量，Z 是零普通提交轮数。逐例均满足 R = O − S + Z。'
              '扩展、删除均按位置计。右三列是 R 的分位数和长尾计数。','']
    table('策略|O|S|Z|扩展|删除|未完成|P95 / P99 / 最大|R≥20 行数|这些行的 R',ops)
    lines += ['## 配对比较','',
              '所有差均为左减右。95% 百分位区间按题整组重采样 10,000 次，种子 20261215。'
              '容差只针对 ΔQ 的 −1 pp 界限，区间上界小于 0 才支持减少 R。'
              '以下列出主结果、教师与各训练种子，见[完整 150 组比较](paired.json)。','']
    comparisons = [(primary,r) for r in references+['Teacher','P_match','Q_match','S_C_20261216']]
    comparisons += [('Teacher',r) for r in ['A_9','B_9','M128']]
    comparisons += [(n,'B_9') for n in [*students[1:],'S_C_20261216','P_match','Q_match']]
    comparisons += [(n,n.replace('S_D_','S_D1_')) for n in students[:3]]
    labels = {'supported':'支持','outside':'超出','unresolved':'未决'}
    results = []
    for n,r in comparisons:
        d = pairs[n][r]
        results.append([n+' − '+r,f"{d['wins']} / {d['losses']}",d['same_tokens'],
                        interval(d['Q_pp'],d['ci']['Q_pp']),labels[d['tolerance']],
                        interval(d['R_total'],d['ci']['R_total'],1),interval(d['R_mean'],d['ci']['R_mean'])])
    table('对比|救回 / 改错|同词元|ΔQ pp|容差|总 ΔR|每填空 ΔR',results)
    lines += ['## 单次干预与全程分歧','',
              '干预在同一状态内先平均 42–45 的延续，再按题等权。主面板 164 个状态，针对面板 64 个状态。'
              '多放和多拒按状态计。翻转、输出变化和慢尾按配对分支计。每个面板的慢尾指 ΔR≥3。','']
    actions = []
    for n,v in {**files('intervention'),**files('student_intervention')}.items():
        for panel,s in v.items():
            actions.append([n,panel,f"{s['extra_accept']} / {s['extra_defer']}",f"{s['wins']} / {s['losses']}",
                            f"{s['changed_outputs']} / {s['pairs']}",s['sum_R'],interval(s['mean_R'],s['ci_R']),
                            interval(s['mean_pass']*100,np.array(s['ci_pass'])*100),f"{s['tail_ge3']} / {s['tail_sum']}"])
    table('动作|面板|多放 / 多拒|救回 / 改错|输出变化 / 对数|总 ΔR|平均 ΔR|通过差 pp|慢尾数 / ΔR',actions)
    lines += ['全程从初始输入独立解码。下表的分歧是相对 B_9 首次改变了实际动作的填空数。'
              '结构变化按扩展或删除的总数是否不同统计。快、慢分别累加所有负、正 ΔR，最后一列剔除 ΔR≥3 的慢例，仅用于解释贡献。','']
    table('策略|分歧|多放 / 多拒|结构变化|快 / 慢 ΔR|慢例 / 结构变化|慢例 ΔR|去慢例净 ΔR',
          [[n,s['changed_paths'],f"{s['directions'].get('extra_accept',0)} / {s['directions'].get('extra_defer',0)}",
            s['structure_count_change'],f"{s['faster_R']} / +{s['slower_R']}",
            f"{s['tail_ge3']} / {s['tail_structural']}",s['tail_R'],s['net_without_ge3']]
           for n in order if n in tails for s in [tails[n]]])
    lines += ['### 主学生的全部翻转与慢例','',
              '轮、槽从 0 开始。p、q、s、f 均针对同一原候选。方向相对 B_9，错放或错拒相对 f。'
              '操作差为学生减 B_9。所有策略这类填空的候选 ID、位置、随机键及分歧后逐轮结构操作均在[重点记录](focus.jsonl.gz)。'
              '同一状态重复出现只重算一次，首次动作与结局之间可能还有后续分歧。','']
    cases = []
    for r in sorted(rows('focus'),key=lambda r:(-r['delta_pass'],-r['delta_R'],r['task_id'])):
        if r['config']!=primary:
            continue
        e = r['first']
        effect = {-1:'改错',1:'救回',0:'慢例'}[r['delta_pass']]
        action = '多放' if e['direction']=='extra_accept' else '多拒'
        error = {'agree':'一致','wrong_accept':'错放','wrong_defer':'错拒'}[r['error']]
        cases.append([r['task_id'].split('Eval/')[-1],effect,f"{e['round']} / {e['slot']}",len(e['chain_prefix']),
                      ' / '.join(f'{v:.4f}' for v in [e['p'],e['q'],e['score'],r['f']]),action+' · '+error,
                      f"{r['R_B']}→{r['R']} ({r['delta_R']:+})",
                      ' / '.join(f"{r['delta_'+k]:+}" for k in ('O','S','Z')),
                      f"{r['delta_expand_count']:+} / {r['delta_delete_count']:+}"])
    table('题 / 行|结局|轮 / 槽|前词数|p / q / s / f|行动 · 教师比对|R|ΔO / ΔS / ΔZ|Δ扩展 / Δ删除',cases)
    lines += ['## 单窗口实际耗时','',
              '每个数均为秒。评分每轮固定 1,281 次，整段每轮 164 个独立填空。每题保留五轮，再对 164 题配对重采样。'
              '右列为五轮累计时间差的区间。原始记录见[评分](scoring.jsonl.gz)、[整段](timing.jsonl.gz)和[负载](load.jsonl.gz)。','']
    for category in ['scores','generation']:
        times = []
        for n,v in timer[category].items():
            d = v.get('primary_minus_method')
            times.append([n,*[f'{s:.4f}' for s in v['rounds_s']],f"{v['five_batches_s']:.4f}",
                f"{v['batch_s']:.4f} [{v['batch_ci'][0]:.4f}, {v['batch_ci'][1]:.4f}]",
                '—' if not d else interval(d['five_batch_delta_s'],d['ci_five_s'])])
        label = '固定输入评分' if category=='scores' else '独立整段'
        table(label+'|轮 1|轮 2|轮 3|轮 4|轮 5|累计|单批均值 [95% 区间]|S_D 减该方法累计差',times)
    lines += [f"同一窗口 M128 减 B_9，固定输入每批 {compare_modules('scoring')} 秒，"
              f"整段每批 {compare_modules('timing')} 秒。"
              '负值表示 M128 更快。两个方法在本开发集逐例通过判定一致。','']
    assert b['M128']['wins']==b['M128']['losses']==0
    (OUT/'details.zh.md').write_text('\n'.join(lines))
    print(len(cases),'primary cases,',len(comparisons),'paired contrasts,',len(order),'policies')
    print(lines[-2])


if __name__=='__main__':
    main()
