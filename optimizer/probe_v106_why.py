"""Isolated package-faithful why-only guidance ablation on all 190 cases."""
import json
import argparse
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optimizer'))
import package_eval as pe
import evolve_v60 as ev
import binary_judge as bj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acronym', action='store_true', help='Evaluate only rebuilt acronym-guard contexts, without why guidance')
    args = ap.parse_args()
    out = ROOT / 'results/v106_overnight_20261019' / ('acronym_answers' if args.acronym else 'why_probe')
    out.mkdir(parents=True, exist_ok=True)
    # Copy cache records into experiment-owned stores. Shared historical caches remain read-only.
    for name in ('answers', 'verdicts'):
        target = out / f'{name}.jsonl'
        if not target.exists():
            with target.open('w', encoding='utf-8') as dest:
                for suite in ('samples25', 'dones', 'spiqaB60', 'scidqa60'):
                    source = ROOT / 'results/package_eval' / suite / f'{name}.jsonl'
                    dest.write(source.read_text(encoding='utf-8'))
                    dest.write('\n')
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    bj.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    pkg = ROOT / 'dist/submission_v106_derivegated_candidate'
    m = pe.load_package('v106_why', str(pkg))
    m.DEVICE = 'cpu'
    sys.path.insert(0, str(pkg))
    import answer_intent
    original = m._lean_user

    def user(question, context):
        text = original(question, context)
        if not args.acronym and context and answer_intent.intent(question) == 'why':
            text += '\n\n' + answer_intent.NOTES['why']
        return text

    m._lean_user = user

    def generate(tokenizer, model, messages, max_new_tokens):
        system, prompt = messages[0]['content'], messages[1]['content']
        key = ev.digest('pkg', system, prompt, str(max_new_tokens))
        record = ev.ANSWERS.get(key)
        if record is None:
            start = time.monotonic()
            r = ev.generate(ev.chatml(system, prompt), dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=int(max_new_tokens)))
            record = dict(key=key, answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0), elapsed=time.monotonic()-start)
            ev.ANSWERS.put(record)
        generate.last = record
        return record['answer']

    m._generate_plain = generate
    inventory = json.loads((out.parent / 'inventory.json').read_text(encoding='utf-8'))['rows']
    override = None
    if args.acronym:
        context_path = out.parent / 'acronym_contexts_scidqa.json'
        deadline = 1792396800  # 2026-10-19 08:00 UTC / 09:00 London
        while not context_path.exists():
            if time.time() >= deadline:
                raise TimeoutError('Morning deadline reached before contexts finished')
            time.sleep(15)
        override = {x['id']: x for x in json.loads(context_path.read_text(encoding='utf-8'))}
        inventory = [r for r in inventory if r['id'] in override]
    contexts = {}
    for row in inventory:
        f = row['context_file']
        if f not in contexts:
            contexts[f] = {x['id']: x for x in json.loads((ROOT / f).read_text(encoding='utf-8'))}
    results = []
    for row in inventory:
        context = contexts[row['context_file']][row['id']]['contexts']['candidate']
        if override is not None:
            if time.time() >= deadline:
                print('DEADLINE: no further generations started', flush=True)
                break
            context = override[row['id']]['contexts']['candidate']
        answer = m._lean_answer(row['question'], context, None, None)
        changed = answer != row['answer']
        verdict = bj.grade_strict(row['question'], row['reference'], answer, row['domain']) if changed else {'correct': row['ok']}
        result = dict(id=row['id'], suite=row['suite'], intent=row['intent'], baseline_ok=row['ok'], correct=bool(verdict['correct']), changed=changed, answer=answer, baseline_tokens=row['tokens'], tokens=generate.last['tokens'])
        results.append(result)
        (out / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        print(row['suite'], row['id'], 'changed', changed, 'pass', row['ok'], '->', result['correct'], flush=True)
    print('COMPLETE', len(results), 'gains', sum(not r['baseline_ok'] and r['correct'] for r in results), 'losses', sum(r['baseline_ok'] and not r['correct'] for r in results), flush=True)


if __name__ == '__main__':
    main()
