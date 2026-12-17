"""Offline oracle-evidence diagnostic. Never used in submission retrieval.

Selection is manually specified after reading sources; reference answers are used
only by the unchanged judge. Outputs are diagnostic, not held-out performance.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optimizer'))
OUT = ROOT / 'results/v106_goal/evidence_diagnostic'


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((ROOT / 'results/v106_overnight_20261019/inventory.json').read_text(encoding='utf-8'))['rows']
    cases = []
    paper = ROOT / 'data/eval_corpus/scidqa/HFm7AxNa9Wo.md'
    paragraphs = paper.read_text(encoding='utf-8').split('\n\n')
    starts = ['Multi-scale architectures have shown effectiveness',
              'Here, we evaluate the model complexity of MSANet',
              'The ablation study is conducted to demonstrate']
    spans = []
    for start in starts:
        matches = [p for p in paragraphs if p.startswith(start)]
        assert len(matches) == 1, start
        spans.append(matches[0])
    for row in inventory:
        if row['id'] not in ('sample_06', 'sample_08', 'scidqa_464', 'scidqa_467'):
            continue
        source = ROOT / row['context_file']
        original = next(x['contexts']['candidate'] for x in json.loads(source.read_text(encoding='utf-8')) if x['id'] == row['id'])
        if row['id'].startswith('scidqa'):
            chosen = spans[:2] if row['id'] == 'scidqa_464' else spans
            minimal = '[D1] Multi-Scale Adaptive Network for Single Image Denoising\n' + '\n\n'.join(chosen)
            provenance = dict(file=str(paper.relative_to(ROOT)), sha256=hashlib.sha256(paper.read_bytes()).hexdigest(), paragraph_starts=starts[:len(chosen)], type='verbatim source paragraphs')
        else:
            blocks = original.split('\n\n')
            if row['id'] == 'sample_06':
                chosen = [b for b in blocks if '[Figure description: Table 2,' in b and '49.7' in b]
            else:
                chosen = [b for b in blocks if '[Figure description: Figure 18,' in b and '2.015' in b]
            assert len(chosen) == 1, (row['id'], len(chosen))
            minimal = '\n\n'.join(chosen)
            provenance = dict(file=str(source.relative_to(ROOT)), sha256=hashlib.sha256(source.read_bytes()).hexdigest(), type='previously verified figure/table note already present in baseline context; not a fresh PDF transcription')
        cases.append(dict(row, original=original, minimal=minimal, provenance=provenance,
                          all_selected_spans_present=all(s in original for s in chosen)))
    (OUT / 'manifest.json').write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding='utf-8')
    return cases


def run():
    import package_eval as pe
    import evolve_v60 as ev
    import binary_judge as bj
    lock = json.loads((ROOT / 'results/v106_goal/baseline_lock.json').read_text())
    assert hashlib.sha256((ROOT / lock['judge_file']).read_bytes()).hexdigest() == lock['judge_sha256'], 'Judge changed'
    cases = build()
    for name in ('answers', 'verdicts'):
        dest = OUT / f'{name}.jsonl'
        if not dest.exists():
            with dest.open('w', encoding='utf-8') as f:
                for suite in ('samples25', 'scidqa60'):
                    f.write((ROOT / 'results/package_eval' / suite / f'{name}.jsonl').read_text(encoding='utf-8') + '\n')
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    bj.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    pkg = ROOT / 'dist/submission_v106_derivegated_candidate'
    m = pe.load_package('v106_evidence', str(pkg))
    m.DEVICE = 'cpu'
    sys.path.insert(0, str(pkg))

    def generate(tokenizer, model, messages, max_new_tokens):
        system, prompt = messages[0]['content'], messages[1]['content']
        key = ev.digest('pkg', system, prompt, str(max_new_tokens))
        record = ev.ANSWERS.get(key)
        if record is None:
            start = time.monotonic()
            r = ev.generate(ev.chatml(system, prompt), dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=max_new_tokens))
            record = dict(key=key, answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0), elapsed=time.monotonic()-start)
            ev.ANSWERS.put(record)
        generate.last = record
        return record['answer']

    m._generate_plain = generate
    results = []
    for case in cases:
        for condition, context in [('baseline', case['original']), ('minimal', case['minimal']),
                                   ('minimal_first', case['minimal']+'\n\n'+case['original'])]:
            answer = m._lean_answer(case['question'], context, None, None)
            verdict = bj.grade_strict(case['question'], case['reference'], answer, case['domain'])
            results.append(dict(id=case['id'], condition=condition, correct=bool(verdict['correct']),
                                answer=answer, tokens=generate.last['tokens'], judge=verdict,
                                context_characters=len(context)))
            (OUT / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
            print(case['id'], condition, 'pass', verdict['correct'], 'tokens', generate.last['tokens'], flush=True)
    print('COMPLETE', len(results), flush=True)


if __name__ == '__main__':
    if '--build-only' in sys.argv:
        print([(r['id'], r['all_selected_spans_present']) for r in build()])
    else:
        run()
