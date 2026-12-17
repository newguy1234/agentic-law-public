"""Offline checks for checkpoint isolation and frozen-context replay."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import replay_overnight as worker


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / 'answers').mkdir()
        (self.base / 'contexts_r2').mkdir()
        self.prompt = '<|im_start|>system\noriginal<|im_end|>\n<|im_start|>user\nEVIDENCE AND QUESTION<|im_end|>\n<|im_start|>assistant\n'
        worker.save(self.base / 'answers/manifest.json', {'questions': ['q1']})
        worker.save(self.base / 'contexts_r2/q1.json', {
            'question': {'id': 'q1', 'domain': 'test', 'reference': 'SECRET_REFERENCE', 'paper': 'GOLD_ID'},
            'variants': {'v57': {'prompt': self.prompt, 'prompt_tokens': 30}}})
        (self.base / 'grounding_prompt_candidate.txt').write_text('new instruction', encoding='utf-8')
        self.calls = []

    def api(self, url, endpoint, body=None):
        self.calls.append((endpoint, body))
        if endpoint == '/api/tags':
            return {'models': [{'name': 'olmo-3.1:32b-instruct', 'digest': 'abc'}]}
        if endpoint == '/api/ps':
            return {'models': []}
        return {'done': True, 'response': 'answer', 'done_reason': 'stop'}

    def run_worker(self, *extra):
        argv = ['replay', '--out', str(self.base / 'out'), '--limit', '1', *extra]
        with patch.object(worker, 'BASE', self.base), patch('sys.argv', argv), \
             patch.object(worker, 'request', side_effect=self.api), contextlib.redirect_stdout(io.StringIO()):
            worker.main()

    def test_resume_preserves_answer_and_sends_only_frozen_prompt(self):
        self.run_worker()
        self.run_worker()
        generated = [body for endpoint, body in self.calls if endpoint == '/api/generate']
        self.assertEqual(len(generated), 1)
        self.assertEqual(generated[0]['prompt'], self.prompt)
        self.assertNotIn('SECRET_REFERENCE', json.dumps(generated))
        self.assertFalse((self.base / 'out/run.lock').exists())

    def test_changed_settings_reject_checkpoint(self):
        self.run_worker()
        with self.assertRaisesRegex(RuntimeError, 'configuration changed'):
            self.run_worker('--num-batch', '64')

    def test_grounding_changes_only_system_instruction(self):
        self.run_worker('--prompt', 'grounding')
        prompt = next(body['prompt'] for endpoint, body in self.calls if endpoint == '/api/generate')
        self.assertEqual(prompt, self.prompt.replace('original', 'new instruction'))
        self.assertNotIn('GOLD_ID', prompt)

    def test_existing_lock_prevents_second_worker(self):
        (self.base / 'out').mkdir()
        (self.base / 'out/run.lock').write_text('active')
        with self.assertRaises(FileExistsError):
            self.run_worker()
        self.assertFalse(any(endpoint == '/api/generate' for endpoint, _ in self.calls))


if __name__ == '__main__':
    unittest.main()
