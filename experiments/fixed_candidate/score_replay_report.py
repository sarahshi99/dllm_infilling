"""Audit one complete four-method window and render the Chinese report."""
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import gzip
from math import isfinite

import numpy as np

from experiments.context_foundation.common import atomic_json
from experiments.fixed_candidate.finish import timing_differences
from experiments.fixed_candidate.paired_timing import read_json
from experiments.fixed_candidate.score_replay import (
    A, B, BASE, CONFIG_IDS, DATASETS, K2, OUT, REPETITIONS, REPLAY, TOTAL, plan,
)
from experiments.k4_batch_common import read_jsonl

BASELINES = (B, A, K2)
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 42


def verify(directory):
    manifest, expected, _, _ = plan()
    assert manifest == read_json(directory / 'manifest.json')
    session = read_json(directory / 'environment.json')
    assert session['status'] == 'complete'
    pid = session['model_metadata']['pid']
    configs = {c['id']: c for c in manifest['configs']}
    case_keys = [(ds, tid) for ds in DATASETS for tid in manifest['cases'][ds]]

    def check_row(row, stage):
        ds, tid, cid = (row[k] for k in ('dataset', 'task_id', 'config'))
        old = expected[ds, tid, B if cid == REPLAY else cid]
        assert row['stage'] == stage and row['generation_verified']
        assert row['session_id'] == session['id'] and row['execution_commit'] == session['execution_commit']
        assert isfinite(row['generation_sec']) and row['generation_sec'] > 0
        assert row['started_unix_ns'] <= row['ended_unix_ns']
        assert not {'action_trace', 'sampling_key_sha256'} & row.keys()
        assert row['seed'] == 42 and row['passed'] is old['passed']
        assert all(row[field] == configs[cid][field] for field in ('method', 'strategy', 'k', 'threshold'))
        assert row['head_calls'] == (old['head_calls'] if cid == B else 0)
        assert row['logical_head_calls'] == old['head_calls']
        if cid == REPLAY:
            assert row['replayed_scores'] == row['logical_head_calls']
        else:
            assert 'replayed_scores' not in row
        assert not timing_differences(dict(row, head_calls=row['logical_head_calls']), old), (ds, tid, cid, stage)

    rows = read_jsonl(directory / 'formal.jsonl.gz')
    groups = read_jsonl(directory / 'gpu_groups.jsonl.gz')
    assert len(rows) == TOTAL and len(groups) == len(manifest['schedule'])
    assert Counter(r['dataset'] for r in rows) == {ds: manifest['formal_counts'][ds] for ds in DATASETS}
    previous_end = 0
    for index, (group, planned) in enumerate(zip(groups, manifest['schedule'])):
        assert group['group_index'] == index and all(group[k] == v for k, v in planned.items())
        assert group['session_id'] == session['id'] and group['process_id'] == pid
        for side in ('before', 'after'):
            obs = group[side]
            pids = [int(item.split(',')[0]) for item in obs['compute_processes']]
            assert obs['devices'] and pid in pids
            assert group[f'foreign_pids_{side}'] == [other for other in pids if other != pid]
        for order, cid in enumerate(planned['configs'], 1):
            row = rows[index * len(CONFIG_IDS) + order - 1]
            assert (row['group_index'], row['order'], row['config']) == (index, order, cid)
            assert all(row[k] == planned[k] for k in ('dataset', 'task_id', 'case_index', 'repetition'))
            assert previous_end <= row['started_unix_ns']
            previous_end = row['ended_unix_ns']
            check_row(row, 'formal')

    capture = read_jsonl(directory / 'scores_fp32.jsonl.gz')
    validation = read_jsonl(directory / 'validation.jsonl.gz')
    for phase in (capture, validation):
        assert [(r['dataset'], r['task_id']) for r in phase] == case_keys
    for key, scores, check in zip(case_keys, capture, validation):
        old = expected[(*key, B)]
        calls = scores['calls']
        assert len(calls) == old['head_calls'] == check['real_b_head_calls'] == check['logical_replays']
        assert check['replay_head_calls'] == 0 and check['forward_count'] == old['forward_count']
        assert check['case_passed'] is old['passed']
        assert all(check[k] is True for k in (
            'score_calls', 'sampling_keys', 'round_trace', 'generation', 'actual_old_head_zero', 'logical_count'))
        sites = [(s['round'], s['slot']) for s in calls]
        assert sites == sorted(set(sites))
        for s in calls:
            assert 0 <= s['round'] < old['outer_rounds'] and 0 < s['slot'] < 4
            assert 0 <= s['q'] <= 1 and float(np.float32(s['q'])) == s['q']
            assert len(s['visible_tokens']) == len(s['visible_positions']) > 0
            assert all(pos < s['position'] for pos in s['visible_positions'])
        check['accepted_scored_candidates'] = sum(s['q'] >= configs[B]['threshold'] for s in calls)
    warmups = read_jsonl(directory / 'warmup.jsonl.gz')
    assert [(r['dataset'], r['task_id'], r['config'], r['repetition']) for r in warmups] == [
        (ds, tid, cid, rep) for ds in DATASETS for rep in range(manifest['warmup_repetitions'])
        for tid in manifest['warmup_cases'][ds] for cid in CONFIG_IDS]
    for row in warmups:
        check_row(row, 'warmup')
        assert row['ended_unix_ns'] <= rows[0]['started_unix_ns']
    return manifest, session, rows, groups, validation, warmups


def counts(delta):
    return [int(np.sum(delta > 0)), int(np.sum(delta < 0)), int(np.sum(delta == 0))]


def bootstrap(baseline, replay, stratum_sizes):
    # Resample task IDs jointly across the methods, retaining all four observations.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_baseline = np.zeros(BOOTSTRAPS)
    sample_replay = np.zeros(BOOTSTRAPS)
    start = 0
    for size in stratum_sizes:
        indices = rng.integers(start, start + size, size=(BOOTSTRAPS, size))
        sample_baseline += baseline[indices].sum(axis=1)
        sample_replay += replay[indices].sum(axis=1)
        start += size
    differences = sample_baseline - sample_replay
    return (np.quantile(differences, [.025, .975]).tolist(),
            np.quantile(100 * differences / sample_baseline, [.025, .975]).tolist())


def describe(manifest, rows, validation, warmups, groups):
    indexed = {(r['dataset'], r['task_id'], r['config'], r['repetition']): r for r in rows}
    assert len(indexed) == TOTAL
    keys = {ds: [(ds, tid) for tid in manifest['cases'][ds]] for ds in DATASETS}
    keys['合计'] = [key for ds in DATASETS for key in keys[ds]]
    summary, per_case = {}, []
    for ds, selected in keys.items():
        records = {cid: [[indexed[(*key, cid, rep)] for rep in range(REPETITIONS)] for key in selected]
                   for cid in CONFIG_IDS}
        times = {cid: np.array([[r['generation_sec'] for r in row] for row in records[cid]])
                 for cid in CONFIG_IDS}
        methods = {}
        for cid, tm in times.items():
            first = [row[0] for row in records[cid]]
            methods[cid] = dict(batch_sec=float(tm.sum() / REPETITIONS), four_round_sec=float(tm.sum()),
                                round_sec=tm.sum(axis=0).tolist(), historical_passes=sum(r['passed'] for r in first),
                                batch_forwards=sum(r['forward_count'] for r in first),
                                batch_head_calls=sum(r['head_calls'] for r in first),
                                batch_logical_calls=sum(r['logical_head_calls'] for r in first))
        sizes = [len(keys[d]) for d in DATASETS] if ds == '合计' else [len(selected)]
        paired = {}
        for cid in BASELINES:
            base_mean, replay_mean = times[cid].mean(axis=1), times[REPLAY].mean(axis=1)
            delta = times[cid] - times[REPLAY]
            round_delta = delta.sum(axis=0)
            saved = float(delta.sum() / REPETITIONS)
            sec_ci, pct_ci = bootstrap(base_mean, replay_mean, sizes)
            paired[cid] = dict(batch_saved_sec=saved, sec_ci95=sec_ci, pct_ci95=pct_ci,
                               four_round_saved_sec=saved * REPETITIONS,
                               saved_pct=100 * saved / methods[cid]['batch_sec'],
                               round_saved_sec=round_delta.tolist(),
                               case_counts=counts(delta.mean(axis=1)),
                               round_case_counts=[counts(column) for column in delta.T])
        b_calls = np.array([rep[0]['head_calls'] for rep in records[B]])
        buckets = []
        for name, mask in [('零次', b_calls == 0), ('至少一次', b_calls > 0)]:
            delta = (times[B][mask] - times[REPLAY][mask]).mean(axis=1)
            buckets.append(dict(bucket=name, cases=len(delta), case_counts=counts(delta), batch_saved_sec=float(delta.sum())))
        qs = [row for row in validation if row['dataset'] == ds or ds == '合计']
        summary[ds] = dict(cases=len(selected), methods=methods, comparisons=paired, score_call_buckets=buckets,
                           recorded_calls=sum(r['real_b_head_calls'] for r in qs),
                           accepted_scored_candidates=sum(r['accepted_scored_candidates'] for r in qs),
                           recording_sec=sum(r['recording_sec'] for r in qs),
                           validation_sec=sum(r['validation_sec'] for r in qs),
                           warmup_rows=sum(r['dataset'] == ds or ds == '合计' for r in warmups),
                           warmup_sec=sum(r['generation_sec'] for r in warmups
                                          if r['dataset'] == ds or ds == '合计'),
                           formal_blocks=sum(g['dataset'] == ds or ds == '合计' for g in groups),
                           shared_blocks=sum(bool(g['foreign_pids_before'] or g['foreign_pids_after'])
                                             for g in groups if g['dataset'] == ds or ds == '合计'))
        if ds == '合计':
            continue
        for i, (_, tid) in enumerate(selected):
            case = dict(dataset=ds, task_id=tid)
            for cid, tm in times.items():
                for rep, elapsed in enumerate(tm[i], 1):
                    case[f'{cid}_r{rep}_ms'] = float(1000 * elapsed)
                case[f'{cid}_mean_ms'] = float(1000 * tm[i].mean())
                for field in ('forward_count', 'head_calls', 'logical_head_calls', 'passed'):
                    case[f'{cid}_{field}'] = records[cid][i][0][field]
            for cid in BASELINES:
                case[f'replay_vs_{cid}_saved_ms'] = case[f'{cid}_mean_ms'] - case[f'{REPLAY}_mean_ms']
            per_case.append(case)
    return summary, per_case


def faster(delta, cid):
    return REPLAY if delta > 0 else cid if delta < 0 else '持平'


def majority(counts_, cid):
    half = sum(counts_) / 2
    for name, count in zip((REPLAY, cid, '持平'), counts_):
        if count > half:
            return name
    return '无多数'


def slash(values):
    return ' / '.join(map(str, values))


def china_time(stamp):
    return datetime.fromisoformat(stamp.replace('Z', '+00:00')).astimezone(
        timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')


def render(summary, session, manifest):
    lines = ['# DreamOn B 的逐次评分回放计时', '',
             '**只用于诊断。** 回放衡量如果有一个近乎免费的评分器能复现旧头的提交决定，'
             '同一解码轨迹可能省下多少时间。表中耗时包含真实的 GPU 查表、标量传回 CPU 和阈值比较。'
             '已有本题的评分记录是回放的前提，结果仅代表该诊断条件下的省时。', '',
             '| 数据集 | B 换成回放后每批省时 | 省时比例 | 对 A_match 多数题 / 整批 | 对 K2_9 多数题 / 整批 |',
             '|---|---:|---:|---|---|']
    for ds, data in summary.items():
        cs = data['comparisons']
        b = cs[B]
        who = [f'{majority(cs[c]["case_counts"], c)} / {faster(cs[c]["batch_saved_sec"], c)}' for c in (A, K2)]
        lines.append(f'| {ds} | {b["batch_saved_sec"]:+.3f} 秒 | {b["saved_pct"]:+.2f}% | {who[0]} | {who[1]} |')
    lines += ['', '每批秒数是同一数据集四轮实测总秒数的均值。整批方向按观测到的均值判断。'
              '多数题按每题四次相邻配对的平均耗时判断。正差表示回放较快。'
              '区间为以题为单位做 20,000 次配对 bootstrap 得到的 95% 百分位区间，随机种子 42。'
              '每次保留同题四轮和所有方法，合计区间在两个数据集内分别重采样。'
              '区间含零时，整批差额的方向仍有不确定性。共享卡跨时段的负载波动可从逐轮结果查看。', '']
    for ds, data in summary.items():
        lines += [f'## {ds}（{data["cases"]} 题）', '',
                  '| 方法 | 每批秒 | 四轮合计秒 | 各轮秒 | 历史通过 | 每批主模型前向 | 每批实际旧头 / 逻辑调用 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for cid, m in data['methods'].items():
            rounds = slash(f'{v:.3f}' for v in m['round_sec'])
            lines.append(f'| {cid} | {m["batch_sec"]:.3f} | {m["four_round_sec"]:.3f} | {rounds} | '
                         f'{m["historical_passes"]}/{data["cases"]} | {m["batch_forwards"]} | '
                         f'{m["batch_head_calls"]} / {m["batch_logical_calls"]} |')
        lines += ['', '| 回放相对 | 每批省秒（95% 区间） | 省时比例（95% 区间） | 四轮总省秒 | 快 / 慢 / 平（题） |',
                  '|---|---:|---:|---:|---:|']
        for cid, c in data['comparisons'].items():
            lo, hi = c['sec_ci95']
            pl, ph = c['pct_ci95']
            lines.append(f'| {cid} | {c["batch_saved_sec"]:+.3f} [{lo:+.3f}, {hi:+.3f}] | '
                         f'{c["saved_pct"]:+.2f}% [{pl:+.2f}%, {ph:+.2f}%] | {c["four_round_saved_sec"]:+.3f} | '
                         f'{slash(c["case_counts"])} |')
        lines += ['', '| 回放相对 | 第 1–4 轮各省秒 | 第 1–4 轮整批较快方法 | 各轮回放快 / 慢 / 平（题） |',
                  '|---|---:|---|---|']
        for cid, c in data['comparisons'].items():
            deltas = c['round_saved_sec']
            lines.append(f'| {cid} | {slash(f"{d:+.3f}" for d in deltas)} | {slash(faster(d, cid) for d in deltas)}'
                         f' | {" · ".join(slash(x) for x in c["round_case_counts"])} |')
        lines += ['', '| B 的实际旧头调用分组 | 题数 | 回放快 / 慢 / 平（题） | 每批省秒 |',
                  '|---|---:|---:|---:|']
        for bucket in data['score_call_buckets']:
            lines.append(f'| {bucket["bucket"]} | {bucket["cases"]} | {slash(bucket["case_counts"])} | '
                         f'{bucket["batch_saved_sec"]:+.3f} |')
        lines.append('')

    model = manifest['protocol']['model']
    meta = session['model_metadata']
    decisions = []
    for ds in DATASETS:
        n = summary[ds]['recorded_calls']
        accepted = summary[ds]['accepted_scored_candidates']
        decisions.append(f'{ds} 提交 {accepted:,} 次、拒绝 {n - accepted:,} 次')
    lines += [
        '## 逐题核对和运行条件', '',
        f'- 计时父提交为 `{BASE}`，实测代码提交为 `{session["execution_commit"]}`。'
        '主评测沿用冻结的 HumanEval 164 个填空，MBPP 390 题作为补充。',
        f'- 采用 `{model["id"]}`（`{model["revision"]}`）、BF16 主模型和原 FP32 KL 头权重，'
        '旧头权重为冻结的 `kl/full/best.pt`，加载时按冻结配置核验 SHA-256。'
        '抽样使用 seed42、T=0.2、top-p=0.9。'
        'B 的 K=4、阈值为 0.8，A_match 的 K=4、阈值为 0.7269387245178223，K2_9 的 K=2、阈值为 0.9。',
        f'- 两组 B 在全部 {summary["合计"]["cases"]} 题通过逐轮核对。录下 '
        f'{summary["HumanEval"]["recorded_calls"]:,} / {summary["MBPP"]["recorded_calls"]:,}'
        f' 条真实旧头分数（HumanEval / MBPP）。{"，".join(decisions)}。'
        '回放的逻辑调用次数和逐次题号、轮次、位置、候选、'
        '可见前词、FP32 分数逐项一致，实际旧头调用为零。'
        '两个流程的选位、候选与实际提交或拒绝、扩展和删除位置、逐轮主模型前向输入画布及位置编号、'
        '前向次数、停止原因与最终词元一致。历史通过数来自逐题核对最终词元后的冻结质量记录。',
        '- 回放从初始遮罩画布开始，真实执行主模型前向、选位、抽词、提交和结构操作。'
        '在原本调用旧头的位置，回放跳过旧头修正与该候选阈值分数的 FP32 全词表 T=1 softmax，'
        '改为对预载的 GPU FP32 分数张量按逻辑调用序号索引。随后执行同一标量取值和阈值比较。'
        '其他候选的评分以及用于选位和抽词的原分布计算沿用原路径。',
        f'- 同一 {meta["device_name"]}（GPU `{meta["device_uuid"]}`），'
        f'PyTorch {meta["torch_version"]} / CUDA {meta["cuda_version"]}，'
        f'同一进程的正式窗口为 {china_time(session["formal_started_at"])} 至 '
        f'{china_time(session["formal_ended_at"])}（北京时间）。'
        f'{summary["合计"]["shared_blocks"]:,}/{summary["合计"]["formal_blocks"]:,}'
        ' 个四方法块的前后快照观察到其他 GPU 进程。',
        f'- 共 {TOTAL:,} 条正式记录，每题四方法相邻串行，顺序按题序与轮次循环左移。'
        '每种方法在同题四轮分别占第 1、2、3、4 位，各一次。使用固定入口的计时边界，'
        '先同步 CUDA 后开始计时，真实解码完成并再次同步后停止计时。'
        '录制、GPU 预载、逐轮校验和预热均在正式窗口之前，逐题历史结果核对和日志写入在计时边界之外。',
        f'- 另有 {summary["合计"]["cases"]} 次录制、{summary["合计"]["cases"]} 次校验及 '
        f'{summary["合计"]["warmup_rows"]} 次预热。'
        f'这三项分别累计生成 {summary["合计"]["recording_sec"]:.3f}、'
        f'{summary["合计"]["validation_sec"]:.3f}、{summary["合计"]["warmup_sec"]:.3f} 秒。'
        '正式样本、评分记录、校验摘要、预热和 GPU 快照分别放在本目录的独立文件中。',
        '', '## 复现', '',
        'GPU 命令从实测代码提交的干净工作树运行。CPU 命令在包含导出结果的分支运行。', '',
        '```bash',
        'CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONPATH=. \\',
        '  /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python \\',
        '  -u -m experiments.fixed_candidate.score_replay',
        'PYTHONPATH=. /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python \\',
        '  -m experiments.fixed_candidate.score_replay_report',
        '```', '',
        f'结果目录为 `analysis_outputs/{OUT.name}/`。逐次正式记录见 `formal.jsonl.gz`，'
        '按题合并的耗时见 `per_case.tsv.gz`，原始 FP32 候选分数见 `scores_fp32.jsonl.gz`。', '',
    ]
    return '\n'.join(lines)


def main():
    manifest, session, rows, groups, validation, warmups = verify(OUT)
    summary, per_case = describe(manifest, rows, validation, warmups, groups)
    with gzip.open(OUT / 'per_case.tsv.gz', 'wt', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(per_case[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(per_case)
    atomic_json(OUT / 'summary.json', summary)
    (OUT / 'report.zh.md').write_text(render(summary, session, manifest), encoding='utf-8')
    print(f'Audited {len(rows)} formal records and {len(per_case)} paired tasks in session {session["id"]}')


if __name__ == '__main__':
    main()
