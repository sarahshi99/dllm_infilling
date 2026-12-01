from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch
from experiments.fixed_candidate import finish


class SharedGPUContinuation(TestCase):
    def test_shared_gpu_defers_timing_but_continues_frozen_independent_validation(self):
        frozen=dict(matched_config={'id':'A_match'},timing_configs=[{},{}],exclusive_resume_command='resume')
        engine=SimpleNamespace(hook=MagicMock())
        with patch.object(finish,'Store'),patch.object(finish,'freeze',return_value=frozen),\
             patch.object(finish,'load',return_value=(engine,{})),patch.object(finish,'quality'),\
             patch.object(finish,'gpu_observation',return_value={'compute_processes':['999999999, GPU, 1']}),\
             patch.object(finish,'timing') as timer,patch.object(finish,'independent') as independent,\
             patch.object(finish,'atomic_json') as save,patch.object(finish,'analyze'),\
             patch.object(finish,'status'),patch('sys.argv',['finish','--phase','all']):
            finish.main()
        timer.assert_not_called()
        independent.assert_called_once()
        self.assertEqual(save.call_args.args[1]['planned_decodes'],984)
        self.assertEqual(save.call_args.args[1]['status'],'deferred: no exclusive GPU window')
