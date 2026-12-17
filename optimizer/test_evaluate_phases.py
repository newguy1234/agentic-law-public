"""Verify batching preserves grading inputs and never interleaves runner sizes."""
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import unittest


class EvaluatePhases(unittest.TestCase):
    def test_all_answers_complete_before_grading(self):
        tree = ast.parse(Path(__file__).with_name('evolve_v60.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
        items = [dict(id=str(i), question=f'q{i}', reference=f'r{i}') for i in range(6)]
        completed, lock = set(), threading.Lock()

        def answer(item, system, variant):
            self.assertEqual((system, variant), ('prompt', 'v57'))
            with lock:
                completed.add(item['id'])
            return dict(answer='answer '+item['id'], tokens=10, truncated=False)

        def judge(question, reference, candidate):
            self.assertEqual(len(completed), len(items))
            self.assertEqual(reference, 'r'+question[1:])
            self.assertEqual(candidate, 'answer '+question[1:])
            return dict(score=0.5, missing='part', errors='none')

        scope = dict(ThreadPoolExecutor=ThreadPoolExecutor, PARALLEL=2, answer=answer, judge=judge)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'evaluate', 'exec'), scope)
        result = scope['evaluate'](dict(system='prompt', variant='v57'), iter(items))
        self.assertEqual(list(result), [i['id'] for i in items])
        self.assertTrue(all(r['score']==0.5 and r['tokens']==10 and not r['truncated'] for r in result.values()))


if __name__ == '__main__':
    unittest.main()
