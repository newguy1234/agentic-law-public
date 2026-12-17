"""Named-source change against V57 on all 25 public challenge questions.

Extends deadline_identity_contexts/answers beyond the six targeted examples so
that questions the matcher should leave alone are measured as well. Contexts
come from the packaged candidate folder itself, not a working copy.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/submission_identity_full_20261013'
TARGETED = ROOT / 'results/submission_identity_20261013'
PACKAGE = ROOT / 'dist/submission_v61_named_candidate'
PRIOR = None


def contexts():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'contexts.json'
    if path.exists():
        records = json.loads(path.read_text(encoding='utf-8'))
    elif PRIOR:
        # A stricter matcher can only drop names, so unnamed questions keep their contexts.
        records = [r for r in json.loads(PRIOR.read_text(encoding='utf-8')) if not r['named']]
    else:
        records = json.loads((TARGETED / 'contexts.json').read_text(encoding='utf-8'))
    done = {r['id'] for r in records}
    # CPU only: embedding on the GPU right after unloading the 32B model faulted
    # the display driver on 13 October. The retrieval models are small.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True  # leave the packaged folder byte-identical to its ZIP
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(PACKAGE))
    mod = importlib.import_module('main')
    corpus_dir = str(ROOT / 'data/sample_corpus/pdfs')
    rows = json.loads((ROOT / 'data/qa/challenge_samples.json').read_text(encoding='utf-8'))
    started = time.monotonic()
    for row in rows:
        qid = f"sample_{row['id']:02d}"
        if qid in done:
            continue
        built = {}
        for identity, variant in ((False, 'baseline'), (True, 'candidate')):
            mod.IDENTITY_MATCH = identity
            built[variant] = mod._build_context(row['question'], corpus_dir, tokenizer)
        corpus, knowledge = mod._retrievers(corpus_dir)
        named = sorted(mod._matched_sources(row['question'], corpus, knowledge))
        record = dict(id=qid, question=row['question'], reference=row['answer'], domain=row['domain'],
                      contexts=built, named=named, changed=built['baseline'] != built['candidate'])
        records.append(record)
        path.write_text(json.dumps(records, indent=1), encoding='utf-8')
        print(f"CONTEXT {qid}: named={len(named)}, changed={record['changed']}, "
              f"elapsed {time.monotonic()-started:.0f}s", flush=True)
    print(f'FINISHED contexts in {time.monotonic()-started:.1f}s', flush=True)


def answers():
    import evolve_v60 as ev
    items = json.loads((OUT / 'contexts.json').read_text(encoding='utf-8'))
    assert len(items) == 25
    for name in ('answers.jsonl', 'verdicts.jsonl'):  # content-keyed caches from the targeted run
        if not (OUT / name).exists():
            shutil.copy2(TARGETED / name, OUT / name)
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    ev.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    started = time.monotonic()
    baseline = ev.evaluate(dict(system=ev.V57_PROMPT, variant='baseline'), items)
    ev.save(OUT / 'val_baseline.json', baseline)
    changed = [item for item in items if item['changed']]
    print(f'START candidate answers: {len(changed)} changed contexts', flush=True)
    candidate = ev.evaluate(dict(system=ev.V57_PROMPT, variant='candidate'), changed)
    candidate.update({i['id']:baseline[i['id']] for i in items if not i['changed']})
    ev.save(OUT / 'val_candidate.json', candidate)
    scores = dict(baseline=baseline, candidate=candidate)
    report = dict(n=len(items), named=sum(bool(i['named']) for i in items), changed_contexts=len(changed),
                  wins=[i['id'] for i in items if candidate[i['id']]['score'] > baseline[i['id']]['score']],
                  losses=[i['id'] for i in items if candidate[i['id']]['score'] < baseline[i['id']]['score']],
                  means={name:sum(r['score'] for r in results.values())/len(results) for name,results in scores.items()},
                  mean_tokens={name:sum(r['tokens'] for r in results.values())/len(results) for name,results in scores.items()},
                  truncated={name:sum(r['truncated'] for r in results.values()) for name,results in scores.items()},
                  seconds=time.monotonic()-started,
                  limitation='All 25 public development examples; same-model local grading, not a competition score.')
    ev.save(OUT / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('contexts', 'answers'))
    ap.add_argument('--package', type=Path, default=PACKAGE)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--prior', type=Path, help='contexts.json of an earlier matcher; only its named questions are rebuilt')
    args = ap.parse_args()
    PACKAGE, OUT, PRIOR = args.package.resolve(), args.out.resolve(), args.prior
    dict(contexts=contexts, answers=answers)[args.phase]()
