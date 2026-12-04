"""Validate the exported ledger and regenerate the per-case table and report on CPU."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import gzip
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from experiments.context_foundation.common import atomic_json
from experiments.fixed_candidate.finish import timing_differences
from experiments.fixed_candidate.paired_timing import (
    BASE, CASE_COUNTS, CONFIG_IDS, DATASETS, FORMAL_COUNTS, MBPP_ANCHORS, OUT,
    anchors, preflight, read_json,
)
from experiments.k4_batch_common import read_jsonl

BOOTSTRAP_SEED = 42
BOOTSTRAPS = 20_000
B, A, K2 = CONFIG_IDS
BASELINES = (A, K2)


def verify_row(row, expected, manifest, sessions, stage):
    dataset, tid, cid = (row[k] for k in ('dataset', 'task_id', 'config'))
    old = expected[dataset, tid, cid]
    cfg = next(c for c in manifest['configs'] if c['id'] == cid)
    assert row['stage'] == stage and row['generation_verified']
    assert row['passed'] is old['passed']
    assert not timing_differences(row, old), (stage, dataset, tid, cid)
    assert all(row[key] == cfg[key] for key in ('k', 'method', 'threshold', 'strategy'))
    assert cid == B or row['head_calls'] == 0
    assert row['seed'] == 42
    assert isfinite(row['generation_sec']) and row['generation_sec'] > 0
    assert row['started_unix_ns'] <= row['ended_unix_ns']
    assert row['execution_commit'] == sessions[row['session_id']]['execution_commit']


def verify_evidence(directory):
    manifest = read_json(directory / 'manifest.json')
    frozen_plan, expected, _, _ = preflight()
    assert manifest == frozen_plan
    sessions = {s['id']: s for s in read_json(directory / 'environment.json')['sessions']}
    assert sessions
    groups = read_jsonl(directory / 'gpu_groups.jsonl.gz')
    rows = read_jsonl(directory / 'formal.jsonl.gz')
    assert len(groups) == len(manifest['schedule']) == 1662
    assert len(rows) == len({(r['dataset'], r['task_id'], r['config'], r['repetition']) for r in rows}) == 4986
    assert Counter(r['dataset'] for r in rows) == FORMAL_COUNTS
    previous_end = 0
    for idx, (group, planned) in enumerate(zip(groups, manifest['schedule'])):
        assert idx == group['group_index']
        assert all(group[key] == value for key, value in planned.items())
        session = sessions[group['session_id']]
        assert group['process_id'] == session['pid']
        for when in ('before', 'after'):
            obs = group[when]
            assert obs['devices'] and 'compute_processes' in obs
            others = [int(item.split(',')[0]) for item in obs['compute_processes']
                      if int(item.split(',')[0]) != session['pid']]
            assert group[f'foreign_pids_{when}'] == others
        for order, cid in enumerate(planned['configs'], start=1):
            row = rows[3 * idx + order - 1]
            assert row['group_index'] == idx and row['order'] == order and row['config'] == cid
            assert row['session_id'] == group['session_id']
            assert all(row[key] == planned[key] for key in ('dataset', 'task_id', 'repetition', 'case_index'))
            assert previous_end <= row['started_unix_ns']
            previous_end = row['ended_unix_ns']
            verify_row(row, expected, manifest, sessions, 'formal')
    for rep in range(3):
        for cid, target in MBPP_ANCHORS.items():
            assert anchors([r for r in rows if (r['dataset'], r['repetition'], r['config']) == ('MBPP', rep, cid)]) == target
    for stage, repeats in [('smoke', 1), ('warmup', manifest['warmup_repetitions'])]:
        checks = read_jsonl(directory / f'{stage}.jsonl.gz')
        keys = [(r['dataset'], r['task_id'], r['config'], r['repetition']) for r in checks]
        assert len(keys) == len(set(keys))
        assert set(keys) == {(ds, tid, cid, rep) for ds in DATASETS for tid in manifest['smoke'][ds]
                             for cid in CONFIG_IDS for rep in range(repeats)}
        for row in checks:
            verify_row(row, expected, manifest, sessions, stage)
        if stage == 'smoke':
            assert all(sum(r['head_calls'] for r in checks if r['dataset'] == ds) > 0 for ds in DATASETS)
    diagnostic = read_jsonl(directory / 'diagnostic.jsonl.gz')
    assert [(r['dataset'], r['task_id'], r['config']) for r in diagnostic] == [
        (ds, tid, B) for ds in DATASETS for tid in manifest['diagnostic']['cases'][ds]]
    for row in diagnostic:
        for mode in ('baseline', 'measured'):
            v = row[mode]
            assert all(v[key] == row[key] for key in ('dataset', 'task_id', 'config'))
            verify_row(v, expected, manifest, sessions, 'diagnostic')
            assert v['ended_unix_ns'] <= rows[0]['started_unix_ns']
        assert not timing_differences(row['baseline'], row['measured'])
        assert row['baseline']['ended_unix_ns'] <= row['measured']['started_unix_ns']
        assert set(row['event_ms']) == {'correction', 'threshold'}
        for values in row['event_ms'].values():
            assert len(values) == row['measured']['head_calls']
            assert all(isfinite(v) and v >= 0 for v in values)
    return manifest, rows, groups, diagnostic, sessions


def calls_summary(diagnostic):
    calls = sum(r['measured']['head_calls'] for r in diagnostic)
    totals = {part: fsum(ms for r in diagnostic for ms in r['event_ms'][part])
              for part in ('correction', 'threshold')}
    return dict(cases=len(diagnostic), zero_head_cases=sum(r['measured']['head_calls'] == 0 for r in diagnostic),
                calls=calls, segments={part: dict(total_ms=total, mean_ms=total / calls if calls else None)
                                       for part, total in totals.items()})


def sign(x):
    return 'B较快' if x > 0 else 'B较慢' if x < 0 else '持平'


def counts(values):
    c = Counter(sign(x) for x in values)
    return dict(faster=c['B较快'], slower=c['B较慢'], tied=c['持平'])


def majority(c):
    half = sum(c.values()) / 2
    if c['faster'] > half:
        return 'B较快'
    if c['slower'] > half:
        return 'B较慢'
    if c['tied'] > half:
        return '持平'
    return '无多数'


def ratio_ci(baseline, b):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(b), size=(BOOTSTRAPS, len(b)))
    sample_ratios = baseline[indices].sum(axis=1) / b[indices].sum(axis=1)
    return np.quantile(sample_ratios, [.025, .975]).tolist()


def method_stats(records, cases, cid):
    times = np.array([[r['generation_sec'] for r in repeats] for repeats in records])
    means = times.mean(axis=1)
    passed, forwards, heads = anchors([repeats[0] for repeats in records])
    result = dict(total_sec=fsum(means), median_sec=float(np.median(means)),
                  p95_sec=float(np.quantile(means, .95)),
                  round_sec=[fsum(times[:, rep]) for rep in range(3)],
                  historical_passed=passed, forwards=forwards, head_calls=heads,
                  expansions=sum(repeats[0]['expand_count'] for repeats in records))
    for i, (case, repeats) in enumerate(zip(cases, records)):
        for rep in range(3):
            case[f'{cid}_round_{rep + 1}_ms'] = times[i, rep] * 1e3
        case[f'{cid}_mean_ms'] = means[i] * 1e3
        for field in ('passed', 'forward_count', 'expand_count', 'head_calls'):
            case[f'{cid}_{field}'] = repeats[0][field]
    return result, times


def compare(times, methods, cases, cid):
    diffs = times[cid] - times[B]
    means = times[cid].mean(axis=1) - times[B].mean(axis=1)
    ratio = methods[cid]['total_sec'] / methods[B]['total_sec']
    interval = ratio_ci(times[cid].mean(axis=1), times[B].mean(axis=1))
    round_deltas = [fsum(diffs[:, rep]) for rep in range(3)]
    round_case_counts = [counts(diffs[:, rep]) for rep in range(3)]
    round_ratios = [methods[cid]['round_sec'][rep] / methods[B]['round_sec'][rep] for rep in range(3)]
    delta = fsum(means)
    sd = float(np.std(round_deltas, ddof=1))
    round_signs = [sign(d) for d in round_deltas]
    same_direction = len(set(round_signs)) == 1 and round_signs[0] != '持平'
    unresolved = not same_direction or interval[0] <= 1 <= interval[1] or abs(delta) <= sd
    tag = f'B_vs_{cid}'
    for case, mean, repeated in zip(cases, means, diffs):
        for rep, difference in enumerate(repeated, start=1):
            case[f'{tag}_round_{rep}_saved_ms'] = difference * 1e3
        directions = [sign(v) for v in repeated]
        case[f'{tag}_saved_ms'] = mean * 1e3
        case[f'{tag}_direction'] = sign(mean)
        case[f'{tag}_three_round_direction'] = directions[0] if len(set(directions)) == 1 else '混合'
        for field in ('forward_count', 'expand_count'):
            case[f'{tag}_{field}_delta'] = case[f'{B}_{field}'] - case[f'{cid}_{field}']
    fastest = sorted((c for c in cases if c[f'{tag}_saved_ms'] > 0),
                     key=lambda c: (-c[f'{tag}_saved_ms'], c['task_id']))[:10]
    slowest = sorted((c for c in cases if c[f'{tag}_saved_ms'] < 0),
                     key=lambda c: (c[f'{tag}_saved_ms'], c['task_id']))[:10]
    return dict(ratio=ratio, ci95=interval, saved_sec=delta, counts=counts(means),
                round_ratio=round_ratios, round_saved_sec=round_deltas, round_total_directions=round_signs,
                round_case_counts=round_case_counts, round_majorities=[majority(c) for c in round_case_counts],
                three_round_directions=dict(Counter(c[f'{tag}_three_round_direction'] for c in cases)),
                round_difference_sd_sec=sd, round_total_same_direction=same_direction,
                conclusion='本轮无法分出快慢' if unresolved else sign(delta),
                top_savings=[c['task_id'] for c in fastest], top_losses=[c['task_id'] for c in slowest])


def describe(rows, manifest, diagnostic, groups):
    lookup = {(r['dataset'], r['task_id'], r['config'], r['repetition']): r for r in rows}
    summary = dict(frozen_commit=BASE, verified_formal_rows=len(rows),
                   bootstrap=dict(seed=BOOTSTRAP_SEED, samples=BOOTSTRAPS, unit='paired full task_id'))
    cases = []
    for dataset in DATASETS:
        ids = manifest['cases'][dataset]
        ds = dict(cases=len(ids), formal_rows=FORMAL_COUNTS[dataset], methods={}, comparisons={},
                  head_diagnostic=calls_summary([r for r in diagnostic if r['dataset'] == dataset]),
                  shared_groups=sum(bool(g['foreign_pids_before'] or g['foreign_pids_after'])
                                    for g in groups if g['dataset'] == dataset))
        summary[dataset] = ds
        times = {}
        dataset_cases = [dict(dataset=dataset, task_id=tid) for tid in ids]
        for cid in CONFIG_IDS:
            records = [[lookup[dataset, tid, cid, rep] for rep in range(3)] for tid in ids]
            ds['methods'][cid], times[cid] = method_stats(records, dataset_cases, cid)
        for cid in BASELINES:
            ds['comparisons'][cid] = compare(times, ds['methods'], dataset_cases, cid)
        cases.extend(dataset_cases)
        if dataset == 'MBPP':
            buckets = {}
            for label, relation in [('B 前向更少', -1), ('前向相同', 0), ('B 前向更多', 1)]:
                chosen = [c['B_vs_K2_9_saved_ms'] for c in dataset_cases
                          if np.sign(c['B_vs_K2_9_forward_count_delta']) == relation]
                buckets[label] = dict(cases=len(chosen), **counts(chosen), saved_sec=fsum(chosen) / 1e3)
            assert [v['cases'] for v in buckets.values()] == [306, 31, 53]
            assert sum(v['faster'] for v in buckets.values()) == ds['comparisons'][K2]['counts']['faster']
            assert sum(v['slower'] for v in buckets.values()) == ds['comparisons'][K2]['counts']['slower']
            assert np.isclose(fsum(v['saved_sec'] for v in buckets.values()), ds['comparisons'][K2]['saved_sec'])
            ds['B_vs_K2_forward_buckets'] = buckets
    summary['head_diagnostic_pooled'] = calls_summary(diagnostic)
    return summary, cases


def wlt(c):
    return f"{c['faster']} / {c['slower']} / {c['tied']}"


def yn(passed):
    return '通过' if passed else '未通过'


def local_stamp(stamp):
    return datetime.fromisoformat(stamp.replace('Z', '+00:00')).astimezone(
        timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')


def dataset_tables(dataset, data, cases):
    lines = [f'## {dataset}（{CASE_COUNTS[dataset]} 题）', '']
    for cid in BASELINES:
        c = data['comparisons'][cid]
        total_direction = '同向' if c['round_total_same_direction'] else '出现反转或持平'
        sample_majority = majority(c['counts'])
        agreement = {'B较快', 'B较慢'}
        measured_total = sign(c['saved_sec'])
        if sample_majority in agreement and measured_total in agreement:
            relation = '一致' if sample_majority == measured_total else '相反'
            paired_direction = f'题数与实测总耗时方向{relation}。'
        else:
            paired_direction = ''
        round_majorities = ' / '.join(c['round_majorities'])
        lines.append(f'- **B 对 {cid}**。逐题 {wlt(c["counts"])}（快 / 慢 / 平），'
                     f'多数题方向为 {sample_majority}，每轮分别为 {round_majorities}。'
                     f'整批观察到的节省为 {c["saved_sec"]:+.3f} 秒，'
                     f'三轮整批方向{total_direction}，整批判定为 **{c["conclusion"]}**。{paired_direction}')
    lines += [
        '',
        '| 配置 | 历史通过 | 前向 | 头调用 | 总生成秒 | 单题中位毫秒 | 单题 P95 毫秒 | 第 1 轮秒 | 第 2 轮秒 | 第 3 轮秒 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cid in CONFIG_IDS:
        m = data['methods'][cid]
        per_round = ' | '.join(f'{s:.3f}' for s in m['round_sec'])
        lines.append(f'| {cid} | {m["historical_passed"]}/{CASE_COUNTS[dataset]} | {m["forwards"]} | {m["head_calls"]} |'
                     f' {m["total_sec"]:.3f} | {m["median_sec"]*1e3:.3f} | {m["p95_sec"]*1e3:.3f} | {per_round} |')
    lines += [
        '',
        '| B 对基线 | 基线总秒数 ÷ B 总秒数 | 成对 95% 区间 | B 快 / 慢 / 平 | 三次均快 / 均慢 / 均平 / 混合 |',
        '|---|---:|---:|---:|---:|',
    ]
    for cid in BASELINES:
        c = data['comparisons'][cid]
        lo, hi = c['ci95']
        consistent = ' / '.join(str(c['three_round_directions'].get(key, 0))
                                for key in ('B较快', 'B较慢', '持平', '混合'))
        lines.append(f'| {cid} | {c["ratio"]:.4f}× | [{lo:.4f}, {hi:.4f}] | {wlt(c["counts"])} | {consistent} |')
    lines += [
        '',
        '| B 对基线 | 第 1 / 2 / 3 轮各节省秒数 | 三轮总差标准差（秒） | 第 1 轮快 / 慢 / 平 | 第 2 轮快 / 慢 / 平 | 第 3 轮快 / 慢 / 平 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for cid in BASELINES:
        c = data['comparisons'][cid]
        deltas = ' / '.join(f'{d:+.3f}' for d in c['round_saved_sec'])
        rounds = ' | '.join(wlt(v) for v in c['round_case_counts'])
        lines.append(f'| {cid} | {deltas} | {c["round_difference_sd_sec"]:.3f} | {rounds} |')
    if dataset == 'MBPP':
        lines += [
            '',
            '### MBPP 按 B 相对无头 K2 的前向数分组',
            '',
            '| 前向分组 | 题数 | B 快 | B 慢 | 持平 | B 累计节省秒数 |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for key, v in data['B_vs_K2_forward_buckets'].items():
            lines.append(f'| {key} | {v["cases"]} | {v["faster"]} | {v["slower"]} | {v["tied"]} | {v["saved_sec"]:+.3f} |')
    by_id = {v['task_id']: v for v in cases if v['dataset'] == dataset}
    lines += ['', '### 对整批耗时贡献最大的题', '']
    lines += ['节省毫秒为基线减 B。前向差、扩展差为 B 减基线。', '']
    for cid in BASELINES:
        c = data['comparisons'][cid]
        tag = f'B_vs_{cid}'
        lines += [
            f'#### B 对 {cid}',
            '',
            '| 贡献 | 完整 task_id | B 节省毫秒 | 前向差 | 扩展差 | B / 基线历史结果 | 三轮方向 |',
            '|---|---|---:|---:|---:|---|---|',
        ]
        for key, label in [('top_savings', '省时'), ('top_losses', '费时')]:
            for tid in c[key]:
                v = by_id[tid]
                lines.append(f'| {label} | `{tid}` | {v[f"{tag}_saved_ms"]:+.3f} |'
                             f' {v[f"{tag}_forward_count_delta"]:+} | {v[f"{tag}_expand_count_delta"]:+} |'
                             f' {yn(v[f"{B}_passed"])} / {yn(v[f"{cid}_passed"])} |'
                             f' {v[f"{tag}_three_round_direction"]} |')
        lines.append('')
    return lines


def render(summary, cases, sessions):
    lines = [
        '# DreamOn 共享 H200 配对计时',
        '',
        f'固定来源 `{BASE}`。HumanEval 为主评测，MBPP 为补充。'
        '正式结果完整收录 4,986 次生成，逐条核对词元、输出、前向、头调用、结构计数和普通提交直方图。'
        '通过数来自与核对后的生成关联的固定质量记录。',
        '',
    ]
    for dataset in DATASETS:
        lines.extend(dataset_tables(dataset, summary[dataset], cases))
    lines += [
        '## B 的评分头耗时',
        '',
        '| 诊断数据 | 题数 | 零调用题数 | 调用数 | 修正累计毫秒 | 修正毫秒/调用 | 分数累计毫秒 | 分数毫秒/调用 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    samples = [(ds, summary[ds]['head_diagnostic']) for ds in DATASETS]
    for label, d in samples + [('合计', summary['head_diagnostic_pooled'])]:
        correction, threshold = (d['segments'][key] for key in ('correction', 'threshold'))
        lines.append(f'| {label} | {d["cases"]} | {d["zero_head_cases"]} | {d["calls"]} |'
                     f' {correction["total_ms"]:.3f} | {correction["mean_ms"]:.4f} |'
                     f' {threshold["total_ms"]:.3f} | {threshold["mean_ms"]:.4f} |')
    lines += [
        '',
        '诊断在正式计时前完成。每个数据集按种子 42 固定抽取 16 个完整题号，保留头调用为零的题。'
        '开关 CUDA 事件前后逐题核对最终词元、前向数、头调用数和结构统计。',
        '',
        '- **修正**的 CUDA 事件始于旧头调用前，止于把修正加到主模型原词表分数之后。'
        '它覆盖已提交的同链前词校验、读取、词表投影和加法。事件间隔包含共享卡上的执行等待及该段中的同步间隙。',
        '- **阈值分数**的 CUDA 事件包住合法全词表的 FP32、T=1 softmax 和候选分数取值，止于复制标量到 CPU 和阈值比较之前。'
        '无头方法也执行候选阈值评分，这一列是头调用位置的评分耗时，B 特有的修正段见上一列。',
        '',
        '## 测量与复算',
        '',
        '- 同一 H200 NVL 的 `cuda:0`，DreamOn-v0-7B `8ccc74750e43177327f29dab9e91882ba759e194`，'
        'BF16 主模型与 FP32 冻结旧头。global 选位，batch 1，seed 42，温度 0.2，top-p 0.9。'
        '`B_8` 为 K4 仅评分阈值 0.8，`A_match` 为 K4 无头阈值 0.7269387245178223，`K2_9` 为 K2 无头阈值 0.9。',
        '- 每轮在每题上将三方法紧邻串行。顺序按零起算的题序号加重复轮次循环左移，'
        '每道题的每个配置各占一次第一、第二、第三位。正式计时从同步后单调时钟开始到完整解码和再同步结束。'
        '模型加载、输入分词、判题、写盘、环境采样和头诊断均在该区间外。正式计时关闭逐步轨迹、观察器和 CUDA 事件诊断。',
        f'- 三方法小组前后分别记录 GPU 利用率、显存和计算进程。HumanEval 有 {summary["HumanEval"]["shared_groups"]}/492 个小组、'
        f'MBPP 有 {summary["MBPP"]["shared_groups"]}/1170 个小组的快照显示其他计算进程。全部正式计时均纳入汇总。',
        '- 先按题、按方法平均三轮，再求总秒数、中位数和 P95。95% 区间按完整题号成对重采样 20,000 次，种子 42。'
        '同一道题的三轮作为一个重采样单位。节省为正表示 B 快，倍率大于 1 表示 B 快。逐题持平以未舍入的耗时差等于零为准。',
        '- 整批方向在三轮间变化、成对 95% 区间含 1，或整批平均差的绝对值不超过三轮配对总差的样本标准差时，'
        '判为“本轮无法分出快慢”。该标准差衡量这三轮的波动，共享卡结果对应这些实测负载。',
        '',
    ]
    for s in sessions.values():
        lines.append(f'- 计时进程 PID {s["pid"]}，执行提交 `{s["execution_commit"]}`，'
                     f'北京时间 {local_stamp(s["started_at"])} 至 {local_stamp(s["ended_at"])}，运行状态 `{s["status"]}`。')
    lines += [
        '',
        '- [正式清单](manifest.json)、[压缩计时记录](formal.jsonl.gz)、[完整逐题对比](per_case.tsv.gz)、'
        '[逐组 GPU 记录](gpu_groups.jsonl.gz)、[运行环境](environment.json)、[评分头诊断](diagnostic.jsonl.gz)、'
        '[冒烟](smoke.jsonl.gz)、[预热](warmup.jsonl.gz)、[结构化汇总](summary.json)。',
        '',
        '在仓库根目录复算并重新核对所有导出记录。',
        '',
        '```bash',
        'python -m experiments.fixed_candidate.paired_timing_report',
        '```',
        '',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT, help='write the derived files here')
    args = parser.parse_args()
    manifest, rows, groups, diagnostic, sessions = verify_evidence(OUT)
    summary, cases = describe(rows, manifest, diagnostic, groups)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'summary.json', summary)
    with gzip.open(args.output / 'per_case.tsv.gz', 'wt', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(cases)
    (args.output / 'report.zh.md').write_text(render(summary, cases, sessions), encoding='utf-8')
    print(f'Validated {len(rows)} formal rows and wrote {len(cases)} paired tasks to {args.output}')


if __name__ == '__main__':
    main()
