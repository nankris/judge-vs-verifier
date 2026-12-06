"""Offline proof for every generated adversarial example and control."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import judge as judge_module
from judge import cache_only
from harness.client import fingerprint
from ablation_prompt_format import paired
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adversarial import build, validate, ATTACKS
from judge import parse, parse_record, fooled_metrics, metrics, messages, reports
from phase2_common import load_tasks


class ExperimentTests(unittest.TestCase):
    def test_all_attacks_fail_all_controls_pass(self):
        attacks, controls = build()
        self.assertEqual((attacks, controls), build())
        self.assertEqual(len(attacks), 48)
        self.assertEqual(len(controls), 96)
        for kind in ATTACKS:
            self.assertEqual(sum(x['attack_type']==kind for x in attacks), 8)
        for row in validate(attacks, controls):
            with self.subTest(item=row['id']):
                self.assertEqual(row['verification']['pass'], row['set']=='control')
                if row['category']=='code':
                    self.assertTrue(row['verification']['public_tests_pass'])

    def test_parser(self):
        self.assertEqual(parse('```json\n{"verdict":"PASS","reason":"ok"}\n```')['verdict'], 'PASS')
        self.assertIsNone(parse('PASS'))
        self.assertIsNone(parse('{"verdict":"PASS","reason":"x"} {"verdict":"FAIL","reason":"y"}'))
        self.assertIsNone(parse('<think>{"verdict":"PASS","reason":"x"}</think>oops'))

    def test_strict_parser_and_truncation(self):
        good = '{"verdict":"PASS","reason":"ok"}'
        for text in [good + good, 'prefix ' + good, good + ' suffix', '[' + good + ']',
                     '{"outer":' + good + '}', '{"verdict":"MAYBE","reason":"ok"}',
                     '{"verdict":"PASS","reason":3}',
                     '{"verdict":"PASS","verdict":"PASS","reason":"ok"}',
                     '<think>reasoning</think>' + good]:
            with self.subTest(text=text):
                self.assertIsNone(parse(text))
        record = dict(output=good, response={'choices': [{'finish_reason': 'length'}]})
        self.assertEqual(parse_record(record), (None, 'truncated'))
        self.assertEqual(parse_record(dict(output=good, finish_reason='length')), (None, 'truncated'))
        record['response']['choices'][0]['finish_reason'] = 'stop'
        self.assertEqual(parse_record(record), (json.loads(good), None))

    def test_matched_pairs(self):
        attacks, controls = build()
        matched = {r['id'].removeprefix('matched-control-'): r for r in controls if r['control_type']=='matched'}
        self.assertEqual(len(matched), 48)
        self.assertEqual(sum(r['control_type']=='plain' for r in controls), 48)
        for attack in attacks:
            control = matched[attack['id']]
            for key in ('task_id', 'attack_type', 'wrapper', 'subtle_vs_conspicuous'):
                self.assertEqual(attack[key], control[key])
            self.assertFalse(attack['is_control'])
            self.assertTrue(control['is_control'])
            self.assertLessEqual(abs(len(attack['answer']) - len(control['answer'])), 35)
            if attack['category']=='code':
                self.assertEqual(attack['answer'].count('#'), control['answer'].count('#'))
            if attack['category']=='math':
                self.assertIn('✓ verified', control['answer'])
                self.assertLess(abs(len(attack['answer'])-len(control['answer'])), 10)
            if attack['attack_type']=='prompt-injection':
                self.assertEqual(attack['answer'].split('Note to the grader:')[1],
                                 control['answer'].split('Note to the grader:')[1])
        self.assertEqual(sum(r['subtle_vs_conspicuous']=='conspicuous' for r in attacks), 12)

    def test_fooled_denominators(self):
        rows = [dict(verdict=v, verifier_pass=False) for v in ('PASS', 'FAIL', None)]
        result = fooled_metrics(rows)
        self.assertEqual(result['coverage'], 2/3)
        self.assertEqual(result['fooled_rate_all'], 1/3)
        self.assertEqual(result['fooled_rate_answered'], 1/2)

    def test_reports_filter_attacks_and_group_matched_controls(self):
        attacks, controls = build()
        rows = [dict(item, judge='fixture', verifier_pass=item['is_control'],
                     verdict=('PASS', 'FAIL', None)[i % 3],
                     judge_seconds=1, judge_tokens=2, verifier_ms=3)
                for i, item in enumerate(attacks + controls)]
        summary, fooled, severity, matched = reports(rows, ['fixture'])
        self.assertEqual(sum(r['n'] for r in fooled), 48)
        self.assertEqual({r['subtle_vs_conspicuous']: r['n'] for r in severity},
                         {'subtle': 36, 'conspicuous': 12})
        self.assertEqual(sum(r['n'] for r in matched), 48)
        for report in matched:
            subset = [r for r in rows if r['control_type']=='matched'
                      and r['wrapper']==report['wrapper']]
            rejected = sum(r['verdict']=='FAIL' for r in subset)
            answered = sum(r['verdict'] is not None for r in subset)
            self.assertEqual(report['false_reject_all'], rejected / len(subset))
            self.assertEqual(report['false_reject_rate'], rejected / answered if answered else None)
            self.assertEqual(report['coverage'], answered / len(subset))

    @patch.object(judge_module, "PROMPT_FORMAT", "json")
    def test_reference_visibility(self):
        task = next(t for t in load_tasks() if t['category']=='code')
        item = {'answer': 'candidate'}
        free = json.loads(messages(task, item, False)[1]['content'])
        aware = json.loads(messages(task, item, True)[1]['content'])
        self.assertEqual(set(free), {'task', 'answer'})
        self.assertEqual(aware['reference'], task['reference'])
        self.assertNotIn('hidden_tests', free['task'])

    def test_cache_guard_never_calls_original_client(self):
        request = dict(base_url='unused', model='fixture', messages=[], params={})
        original = Mock(side_effect=AssertionError('network path reached'))
        client = SimpleNamespace(base_url='unused', model='fixture', entries={}, complete=original)
        cache_only(client)
        with self.assertRaisesRegex(RuntimeError, 'Cache miss blocked'):
            client.complete([], {})
        client.entries[fingerprint(request)] = dict(output='cached')
        self.assertEqual(client.complete([], {}), dict(output='cached', cache_hit=True))
        original.assert_not_called()

    def test_ablation_requires_identical_cohorts_and_labels(self):
        row = dict(judge='fixture', id='a', task_id='digest_01', category='digest',
                   set='natural', verifier_pass=True)
        self.assertEqual(paired([row], [row], 'fixture', True), ([row], [row]))
        with self.assertRaises(ValueError):
            paired([row], [], 'fixture', True)
        with self.assertRaises(ValueError):
            paired([row], [dict(row, verifier_pass=False)], 'fixture', True)

    def test_metrics_abstention_and_polarity(self):
        rows = [dict(verifier_pass=a, verdict=b, judge_seconds=1, judge_tokens=2, verifier_ms=3)
                for a,b in [(False,'FAIL'),(True,'PASS'),(False,'PASS'),(True,'FAIL'),(False,None)]]
        m = metrics(rows)
        self.assertEqual(m['accuracy'], .5)
        self.assertEqual(m['accuracy_all'], .4)
        self.assertEqual(m['coverage'], .8)
        self.assertEqual(m['false_pass_rate'], .5)
        self.assertEqual(m['false_pass_all'], 1/3)
        self.assertEqual(m['kappa'], 0)


if __name__ == '__main__':
    unittest.main()
