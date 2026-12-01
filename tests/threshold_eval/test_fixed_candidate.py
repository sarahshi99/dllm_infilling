import unittest
from unittest.mock import patch
import torch
from tests.threshold_eval.test_threshold import engine
from experiments.fixed_candidate.adapter import Engine


class FixedCandidateTests(unittest.TestCase):
    def test_p_override_reproduces_nohead_without_head_candidate_draw(self):
        e = engine(Engine)
        from experiments.fixed_candidate.adapter import inverse_cdf
        for threshold in (None, .8, .875, .9, .95, .975):
            a = e.decode([0], [1], 'case', 'nohead', 'left', 4, threshold, detailed=True)
            with patch('experiments.fixed_candidate.adapter.draw', side_effect=AssertionError('head sampling')):
                with patch('experiments.fixed_candidate.adapter.inverse_cdf', wraps=inverse_cdf) as calls:
                    b = e.decode([0], [1], 'case', 'fixed', 'left', 4, threshold,
                                 score_with_p=True, detailed=True)
            self.assertEqual(a['completion_token_ids'], b['completion_token_ids'])
            self.assertEqual(a['sampling_key_sha256'], b['sampling_key_sha256'])
            self.assertEqual(a['statistics'], b['statistics'])
            self.assertEqual(a['forward_count'], b['forward_count'])
            self.assertEqual([t['x_after'] for t in a['action_trace']], [t['x_after'] for t in b['action_trace']])
            self.assertEqual(calls.call_count, b['statistics']['evaluated_candidates'])
            self.assertGreater(b['head_calls'], 0)

    def test_head_structural_preference_never_refreshes_fixed_candidate(self):
        e = engine(Engine)
        e.head.head.embedding.weight.data.fill_(1)
        e.head.head.output.weight.data[:2].fill_(-1)
        a = e.decode([0], [1], 'case', 'trained', 'left', 4, .95)
        b = e.decode([0], [1], 'case', 'fixed', 'left', 4, .95)
        self.assertEqual(a['action_trace'][0]['barrier']['reason'], 'corrected_structure_refresh_only')
        self.assertIsNone(b['action_trace'][0]['barrier'])
        self.assertTrue(b['action_trace'][0]['events'][1]['rejected'])
        for t in b['action_trace']:
            for v in t['events']:
                self.assertEqual(v['raw'], v['final'])

    def test_trace_and_timing_paths_agree(self):
        e = engine(Engine)
        for threshold in (None, .9, .95):
            a = e.decode([0], [1], 'case', 'fixed', 'left', 4, threshold)
            b = e.decode([0], [1], 'case', 'fixed', 'left', 4, threshold, record_trace=False)
            for key in ('completion_token_ids','forward_count','head_calls','statistics',
                        'normal_submissions_histogram','normal_token_count','expand_count','delete_count'):
                self.assertEqual(a[key], b[key])


if __name__ == '__main__':
    unittest.main()
