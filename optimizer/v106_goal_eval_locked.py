"""Isolated package-faithful development evaluation; never changes the judge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', required=True)
    ap.add_argument('--contexts', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    import package_eval as pe
    import evolve_v60 as ev
    lock = json.loads((ROOT/'results/v106_goal/baseline_lock.json').read_text())
    judge_path = ROOT/'results/v108_regression/locked_judge/binary_judge.py'
    assert hashlib.sha256(judge_path.read_bytes()).hexdigest() == lock['judge_sha256']
    import importlib.util
    spec = importlib.util.spec_from_file_location('qasa_locked_binary_judge', judge_path)
    bj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bj)
    out = ROOT/args.out
    out.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(out/'answers.jsonl')
    bj.VERDICTS = ev.Store(out/'verdicts.jsonl')
    package = ROOT/args.package
    mod = pe.load_package('goal', str(package))
    mod.DEVICE = 'cpu'
    sys.path.insert(0, str(package))
    rows = json.loads((ROOT/args.contexts).read_text(encoding='utf-8'))
    manifest = dict(package=args.package, contexts=args.contexts,
                    context_sha256=hashlib.sha256((ROOT/args.contexts).read_bytes()).hexdigest(),
                    judge_sha256=lock['judge_sha256'], judge_path=str(judge_path), model=ev.MODEL,
                    options=dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024),
                    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in package.iterdir() if p.suffix in ('.py','.txt')})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    def generate(tokenizer, model, messages, max_new_tokens):
        system, prompt = messages[0]['content'], messages[1]['content']
        key = ev.digest('goal_eval_v1', ev.MODEL, system, prompt, str(max_new_tokens))
        rec = ev.ANSWERS.get(key)
        if rec is None:
            start = time.monotonic()
            response = ev.generate(ev.chatml(system,prompt), dict(manifest['options'],num_predict=max_new_tokens))
            rec = dict(key=key, answer=response.get('response','').strip(),
                       tokens=response.get('eval_count',0), elapsed=time.monotonic()-start,
                       done_reason=response.get('done_reason'),
                       prompt_tokens=response.get('prompt_eval_count'),
                       eval_duration=response.get('eval_duration'), cap=max_new_tokens)
            ev.ANSWERS.put(rec)
        generate.last = rec
        return rec['answer']

    mod._generate_plain = generate
    results = []
    for row in rows:
        answer = mod._lean_answer(row['question'],row['contexts']['candidate'],None,None)
        verdict = bj.grade_strict(row['question'],row['reference'],answer,row.get('domain','AI'))
        results.append(dict(id=row['id'], domain=row.get('domain','AI'), answer=answer,
                            correct=bool(verdict['correct']), generation=generate.last, judge=verdict))
        (out/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
        print(len(results),len(rows),row['id'],verdict['correct'],generate.last['tokens'],flush=True)
    print('COMPLETE',sum(r['correct'] for r in results),'/',len(results),flush=True)


if __name__ == '__main__':
    main()
