import copy
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.fixed_candidate.analyze import paired, summarize, timing_pair, timing_records


def row(task, passed, nfe=3):
    return dict(task_id=task,base_task_id=task.split('/')[0],passed=passed,config='x',
                normal_submissions_histogram={'1':nfe},normal_token_count=nfe,
                forward_count=nfe,expand_count=0,delete_count=0,head_calls=0,
                completion_token_ids=[1],stop_reason='complete',failure_reason='passed' if passed else 'failed',
                statistics={'extra_ordinary_attempted':0,'extra_ordinary_accepted':0})


class AnalysisTests(unittest.TestCase):
    def test_base_weighting_and_paired_sign(self):
        a=[row('0/0',True),row('1/0',False),row('1/1',False),row('1/2',False)]
        self.assertEqual(summarize(a)['base_pass_rate'],.5)
        b=copy.deepcopy(a);b[0]['passed']=False
        result=paired(a,b)
        self.assertEqual(result['delta_base_pass_pp'],-50)
        self.assertEqual(result['delta_row_pass_pp'],-25)
        self.assertEqual(result['regression'],1)
        self.assertFalse(result['acceptable_1pp_supported'])

    def test_repetitions_do_not_create_extra_tasks(self):
        values=[]
        for c,t in [('a',2),('b',1)]:
            for task in ['0','1']:
                for rep in range(3):
                    values.append(dict(config=c,task_id=task,generation_sec=t,repetition=rep))
        result=timing_pair(values,'a','b')
        self.assertEqual(result['n_cases'],2)
        self.assertEqual(result['speedup_a_over_b'],2)
        self.assertEqual(result['speedup_ci95'],[2,2])

    def test_exclusive_resume_requires_complete_panel_before_replacing_shared_view(self):
        frozen={'timing_configs':[{'id':'a'}]}
        exclusive=[dict(config='a',shared_environment=False) for _ in range(492)]
        def load(path):
            return exclusive if path.name=='timing_exclusive.jsonl.gz' else []
        with patch('experiments.fixed_candidate.analyze.read',side_effect=load):
            records,source,_,_=timing_records(Path('/unused'),frozen)
            self.assertEqual(source,'exclusive')
            self.assertEqual(len(records),492)
            exclusive.pop()
            records,source,_,_=timing_records(Path('/unused'),frozen)
            self.assertEqual(source,'pending exclusive')
            self.assertEqual(records,[])


if __name__=='__main__':
    unittest.main()
