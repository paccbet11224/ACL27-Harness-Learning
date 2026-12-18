"""Isolated interventions, using a fresh policy in every test."""
import json
import unittest
from copy import deepcopy
from policy import Harness
from switches import Audit, ALL, validate

HISTORY = [{'role':'user','content':'Here is your task. Your task is to: put a mug on desk. AVAILABLE ACTIONS: go to desk 1\nlook\ninventory\n'}]
TOOLS = [{'type':'function','function':{'name':'take_action','description':'Take an action.'}}]


def call(action, tid='t1'):
    return dict(role='assistant', tool_calls=[dict(id=tid, type='function', function=dict(
        name='take_action', arguments=json.dumps(dict(action=action))))])


def action(message):
    return json.loads(message['tool_calls'][0]['function']['arguments'])['action']


def make(keys):
    h = Harness(Audit(keys))
    h.h5(HISTORY)
    return h


class Interface(unittest.TestCase):
    def test_tools(self):
        h = Harness(Audit('T'))  # session installs tools before cold start
        before = deepcopy(TOOLS)
        patched = h.h3(TOOLS)
        self.assertEqual(TOOLS, before)
        self.assertIn('Always call', patched[0]['function']['description'])

    def test_rescue(self):
        raw = dict(role='assistant', content='go to desk 1')
        for keys in ('R','RV','V','E'):
            h = make(keys)
            msg = h.h2(deepcopy(raw), HISTORY)
            self.assertEqual(h._turn, 1)
            if 'R' in keys:
                self.assertEqual(action(msg), 'go to desk 1')
                self.assertEqual(h._no_tool_streak, 0)
                self.assertEqual(h._pending_raw, 'go to desk 1')
            else:
                self.assertEqual(msg, raw)
                self.assertEqual(h._no_tool_streak, 1)
        for text in ('go to desk 2', '', 'look\ninventory'):
            msg = dict(role='assistant', content=text)
            self.assertEqual(make('R').h2(msg, HISTORY), msg)

    def test_validate(self):
        self.assertEqual(action(make('V').h2(call('go to desk'), HISTORY)), 'go to desk 1')
        self.assertEqual(action(make('V').h2(call('go to desk 2'), HISTORY)), 'go to desk 2')
        self.assertEqual(action(make('E').h2(call('go to desk'), HISTORY)), 'go to desk')

    def test_block(self):
        for keys in ('V','VB'):
            h = make(keys)
            invalid = call('take mug 3 from desk 1')
            self.assertEqual(h.h2(invalid, HISTORY), invalid)
            self.assertEqual(bool(h.h2(invalid, HISTORY).get('tool_calls')), 'B' not in keys)
            self.assertEqual(h.h2(call('look'), HISTORY), call('look'))
            self.assertEqual(h.runtime.invalid_consecutive_count, 0)
            self.assertEqual(h.h2(invalid, HISTORY), invalid)


class Guidance(unittest.TestCase):
    def test_isolation(self):
        for mask in range(8):
            keys = ''.join(k for j,k in enumerate('ENA') if mask & (1 << j))
            for kind, sg, commands in [
                    ('E',0,['go to desk 1']),
                    ('N',2,['go to desk 1']),
                    ('A',1,['take mug 1 from desk 1'])]:
                r = make(keys).runtime
                r._subgoal_idx = sg
                first = r.step_guidance(1, 50, commands)
                self.assertEqual(bool(first), kind in keys)
                self.assertEqual(r._audit.step_kind, kind if first else None)
                for t in range(2,5):
                    self.assertIsNone(r.step_guidance(t, 50, commands))
                if kind not in keys:
                    self.assertIsNone(r.force_next_action)
                    self.assertIsNone(r._last_step_hint)

    def test_open_is_search(self):
        for keys in ('E','A','N'):
            r = make(keys).runtime
            r.world.current_location = 'cabinet 1'
            hint = r.step_guidance(1,50,['open cabinet 1'])
            self.assertEqual(bool(hint), keys == 'E')
            self.assertEqual(r.open_hint_count,int(keys == 'E'))

    def test_take_navigation(self):
        r = make('N').runtime
        r._subgoal_idx = 1
        r.world.target_location = 'desk 1'
        self.assertIn('desk 1', r.step_guidance(1,50,['go to desk 1']))
        self.assertIsNone(r.step_guidance(2,50,['take mug 1 from desk 1']))


    def test_other_subgoals(self):
        cases = [
            ('GOTO_LAMP', 'go to desk 1', 'E'),
            ('USE_LAMP', 'use desklamp 1', 'A'),
            ('EXAMINE', 'examine mug 1 with desklamp 1', 'A'),
            ('EXAMINE', 'go to desk 1', 'N'),
            ('PUT', 'put mug 1 in/on desk 1', 'A'),
            ('GOTO_DEST', 'put mug 1 in/on desk 1', 'A'),
            ('GOTO_SINK', 'go to sinkbasin 1', 'N'),
            ('GOTO_MICROWAVE', 'go to microwave 1', 'N'),
            ('GOTO_FRIDGE', 'go to fridge 1', 'N'),
            ('COOL', 'cool mug 1 with fridge 1', 'A'),
            ('CLEAN', 'clean mug 1 with sinkbasin 1', 'A'),
            ('HEAT', 'heat mug 1 with microwave 1', 'A'),
        ]
        for sg, cmd, expected in cases:
            for key in 'ENA':
                r = make(key).runtime
                r.task_ctx.subgoal_chain = [sg]
                r.world.inventory = 'mug 1'
                self.assertEqual(bool(r.step_guidance(1,50,[cmd])), key == expected, (key,sg,cmd))


def observe(h, history, chosen='look', choices=('go to desk 1','look'), remaining=40):
    tid = 'id-' + str(h._turn)
    message = call(chosen, tid)
    h.h2(message, history)
    history.extend([message, dict(role='tool', tool_call_id=tid,
                     content='You see a desk. AVAILABLE ACTIONS: ' + '\n'.join(choices))])
    return h.h4(history, remaining)


class Intervention(unittest.TestCase):
    def test_repeat(self):
        for keys in ('L','LV','LVF','EUVF','V'):
            h, history = make(keys), deepcopy(HISTORY)
            observe(h, history)
            hints = observe(h, history)
            self.assertEqual('repeating' in str(hints), 'L' in keys)
            self.assertEqual(action(h.h2(call('look'), history)),
                             'go to desk 1' if keys == 'LVF' else 'look')
            self.assertIsNone(h.runtime.force_next_action)
            self.assertIsNone(h._audit.source)

    def test_ignore_and_no_residual(self):
        for keys in ('AV','AVF','EVF','V'):
            h = make(keys)
            r = h.runtime
            r._subgoal_idx = 1
            commands = ['take mug 1 from desk 1', 'look']
            for t in range(3):
                r.step_guidance(t,50,commands)
            self.assertEqual(r.force_next_action, commands[0] if keys == 'AVF' else None)
            self.assertEqual(r.pre_validate_action('look', commands)['action'],
                             commands[0] if keys == 'AVF' else 'look')
            self.assertEqual(r.pre_validate_action('look', commands)['action'], 'look')

    def test_yield_and_pending(self):
        h = make('VFL')
        r = h.runtime
        r._request_force('L','go to desk 1')
        h.h2(dict(role='assistant', content=''), HISTORY)
        self.assertEqual(r.force_next_action,'go to desk 1')
        critical = 'take mug 1 from desk 1'
        self.assertEqual(r.pre_validate_action(critical, [critical])['action'], critical)
        self.assertIsNone(r.force_next_action)
        self.assertIsNone(h._audit.source)
        self.assertEqual(h._audit.records[-1]['phase'],'yield')

    def test_priority(self):
        for keys, expected in [('VFLUA','A'), ('VFLU','U'), ('VFL','L'), ('VLU',None)]:
            r = make(keys).runtime
            for source in 'LUA':
                r._request_force(source, 'action-' + source)
            self.assertEqual(r._audit.source, expected)
            self.assertEqual(r.force_next_action, 'action-' + expected if expected else None)

    def test_budget(self):
        put = 'put mug 1 in/on desk 1'
        for keys in ('U','UVF','EVF','V'):
            h = make(keys)
            warning = observe(h, deepcopy(HISTORY), remaining=5)
            self.assertEqual('Urgently' in str(warning), 'U' in keys)
            h = make(keys)
            h.runtime._subgoal_idx = 3
            h.runtime.world.inventory = 'mug 1'
            hist = deepcopy(HISTORY)
            hints = observe(h, hist, choices=[put,'look'], remaining=2)
            self.assertEqual('placing' in str(hints), keys == 'UVF')
            self.assertEqual(action(h.h2(call('look'),hist)), put if keys == 'UVF' else 'look')

    def test_hint_limit(self):
        h = make(ALL)
        big = ' '.join(['hint'] * 121)
        only, = h._one_hint(big,'small',sources=['L','U'])
        self.assertEqual(len(only.split()),120)
        self.assertIsNone(h._audit.records[-1]['visible'])
        self.assertEqual(h._one_hint('first',big,'last',sources=['L','U','A']), ['first\nlast'])


class Lifecycle(unittest.TestCase):
    def test_isolation_between_episodes(self):
        first = make(ALL)
        observe(first, deepcopy(HISTORY))
        first.runtime._request_force('L','go to desk 1')
        first.runtime.world.inventory = 'mug 1'
        second = make(ALL)
        self.assertIsNone(second.runtime.force_next_action)
        self.assertIsNone(second.runtime.world.inventory)
        self.assertIsNone(second.runtime._last_step_hint)
        self.assertEqual(second._no_tool_streak,0)
        self.assertEqual(second._turn,0)
        self.assertEqual(second._audit.records,[])
        self.assertEqual(first.runtime.world.inventory,'mug 1')
        self.assertEqual(first.runtime.force_next_action,'go to desk 1')

    def test_bad_config(self):
        for keys in ('B','F','VF','VNF','FL','FVRT','TT','X',None):
            with self.assertRaises(ValueError):
                validate(keys)

    def test_empty_retry_without_validator(self):
        h = make('E')
        msg = dict(role='assistant',content='')
        h.h2(msg,HISTORY)
        self.assertEqual(h.h4(HISTORY,49),[])
        h.h2(msg,HISTORY)
        self.assertTrue(h.h4(HISTORY,48))
        self.assertEqual(h._turn,2)

    def test_recovered_action_does_not_forge_link(self):
        h = make('RE')
        msg = dict(role='assistant',content='go to desk 1')
        recovered = h.h2(msg,HISTORY)
        tid = recovered['tool_calls'][0]['id']
        tool = dict(role='tool', tool_call_id=tid, content='You arrive. AVAILABLE ACTIONS: look')
        self.assertEqual(h.h4(HISTORY+[msg,tool],49),[])
        self.assertFalse(h._observed_this_turn)
        self.assertFalse(h._audit.records[-1]['linked'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
