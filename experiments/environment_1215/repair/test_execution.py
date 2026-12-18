import unittest
from copy import deepcopy
from types import SimpleNamespace as NS

from branches import HISTORY, call, action
from corrected import ExecutionHarness, Executions
from switches import ALL, Audit
from src.server.tasks.alfworld.utils import process_action


class TestExecution(unittest.TestCase):
    def run_case(self, keys, raw, expected, force=None):
        h=ExecutionHarness(Audit(keys))
        h.h5(HISTORY)
        if force:
            h.runtime._request_force('L', force)
        chosen=action(h.h2(call(raw),HISTORY))
        if 'V' not in keys:
            chosen=process_action(chosen,h._admissible(HISTORY))
        self.assertEqual(expected,chosen)
        wrapper=Executions(NS(reset_env=None,step_env=lambda env,cmd: True),h)
        wrapper.step_env(None,chosen)
        history = HISTORY + [call(raw),dict(role='tool',tool_call_id='t1',content='OK. AVAILABLE ACTIONS: look')]
        before=deepcopy(history)
        h.h4(history,49)
        self.assertEqual(history,before)
        self.assertEqual(h.runtime.last_final_action,expected)
        self.assertEqual(h.runtime.last_outputs[-1],raw)
        self.assertIsNone(h._audit.pending)
        self.assertEqual(h._observe_new_tools(history),[])
        self.assertEqual(len(h.runtime.last_outputs),1)

    def test_canonical(self):
        self.run_case(ALL,'go to desk','go to desk 1')

    def test_legacy(self):
        self.run_case('E','go to desk 2','go to desk 1')

    def test_force(self):
        self.run_case(ALL,'look','go to desk 1','go to desk 1')

    def test_blocked(self):
        h=ExecutionHarness(Audit(ALL))
        h.h5(HISTORY)
        h.runtime.invalid_consecutive_count=1
        self.assertFalse(h.h2(call('take mug 9'),HISTORY).get('tool_calls'))
        h.h4(HISTORY,49)
        self.assertFalse(h._observed_this_turn)
        self.assertEqual(h.runtime.last_outputs,[])

    def test_unsynced(self):
        h=ExecutionHarness(Audit(ALL))
        h.h5(HISTORY)
        h.record('look')
        with self.assertRaises(RuntimeError):
            h.record('look')
        with self.assertRaises(RuntimeError):
            h.h4(HISTORY,49)


if __name__=='__main__':
    unittest.main(verbosity=2)
