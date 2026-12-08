import unittest
from unittest.mock import patch

import torch

from experiments.fixed_candidate.adapter import Engine
from tests.threshold_eval.test_threshold import engine


class CandidateTimingQualityTests(unittest.TestCase):
    def check_snapshot(self, head_score_has_commit):
        e = engine(Engine)
        snapshots = []

        def capture(event, snapshot=None):
            if snapshot is not None:
                snapshots.append(snapshot)
            return event['round'] == 0 and event['slot'] == 1

        def correction(state):
            e.head.calls += 1
            logits = torch.zeros_like(state['old_logits'][0, 0])
            if head_score_has_commit:
                logits[state['base_candidate']] = 10.
            return logits

        inputs = ([0], [1], 'case', 'fixed', 'global', 4, .9)
        with patch.object(e, 'correction', side_effect=correction):
            natural = e.decode(*inputs, decision_hook=capture)
            self.assertEqual(len(snapshots), 1)
            snapshot = snapshots[0]
            self.assertEqual(snapshot['b_accept'], head_score_has_commit)
            self.assertGreater(snapshot['later_same_chain'], 0)
            factual = e.decode(*inputs, resume=snapshot, forced_accept=head_score_has_commit)
            commit = e.decode(*inputs, resume=snapshot, forced_accept=True, continuation_seed=43)
            defer = e.decode(*inputs, resume=snapshot, forced_accept=False, continuation_seed=43)
        self.assertEqual(natural['completion_token_ids'], factual['completion_token_ids'])
        self.assertEqual(natural['action_trace'], factual['action_trace'])
        self.assertEqual(natural['forward_count']-1, factual['forward_count'])
        self.assertEqual(natural['head_calls']-1, factual['head_calls'])
        for result, accepted in [(commit, True), (defer, False)]:
            first, *later = result['action_trace']
            chosen = first['events'][1]
            self.assertEqual(chosen['committed'], accepted)
            self.assertEqual(chosen['key'], snapshot['key'])
            self.assertEqual(chosen['final'], snapshot['candidate'])
            self.assertEqual(chosen['candidate_probability'], snapshot['q'])
            keys = [event['key'] for event in first['events'][2:]]
            keys.extend(event['key'] for round_row in later for event in round_row['events'])
            self.assertTrue(keys)
            self.assertTrue(all(key[1] == 43 for key in keys))
        self.assertEqual(defer['action_trace'][0]['events'][-1]['slot'], 1)
        self.assertEqual(commit['action_trace'][0]['events'][2]['visible_slots'], [0, 1])

    def test_natural_accept_and_forced_defer(self):
        self.check_snapshot(True)

    def test_natural_defer_and_forced_accept(self):
        self.check_snapshot(False)
