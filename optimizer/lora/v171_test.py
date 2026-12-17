"""v171 (reference-list and acknowledgement probes, gated) dev test.

    python optimizer/lora/v171_test.py ctx      # CPU: dones + samples25 contexts with the v171 package -> ctx_v171
    python optimizer/lora/v171_test.py prompts  # requests of the changed questions -> results/lora/v171/gen.jsonl
    python optimizer/lora/v171_test.py judge    # needs the experiment server: 3-seed vote, v156 vs v171
"""
import importlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'dist/submission_v171_citations_candidate'
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/lora/v171'
SETS = ['dones', 'samples25']


def ctx():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(ROOT / 'optimizer'))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    mod = importlib.import_module('main')
    from search_sweep import CORPORA
    d = E / 'ctx_v171'
    d.mkdir(exist_ok=True)
    for s in SETS:
        corpus, qfile = CORPORA[s]
        rows = json.loads((E / qfile).read_text(encoding='utf-8'))
        cd = str((ROOT / corpus).resolve())
        mod._cache.clear()
        mod._CONTEXT_SELECTION_CACHE.clear()
        mod._retrievers(cd)
        res = [dict(r, contexts=dict(candidate=mod._build_context(r['question'], cd, tok))) for r in rows]
        (d / f'contexts_{s}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        base = {r['id']: r['contexts']['candidate'] for r in
                json.loads((E / 'ctx_olmorr_base' / f'contexts_{s}.json').read_text(encoding='utf-8'))}
        ch = [r['id'] for r in res if r['contexts']['candidate'] != base[r['id']]]
        print(s, 'changed', len(ch), ch, flush=True)


def prompts():
    sys.path.insert(0, str(ROOT / 'optimizer/lora'))
    import subprocess
    subprocess.run([sys.executable, str(ROOT / 'optimizer/lora/export_dev_prompts.py'), str(PKG), 'ctx_v171',
                    str(OUT / 'prompts_all.jsonl')], check=True)
    base = {json.loads(l)['id']: json.loads(l) for l in open(ROOT / 'results/lora/olmorr/prompts_base.jsonl', encoding='utf-8')}
    n = 0
    with open(OUT / 'gen.jsonl', 'w', encoding='utf-8') as f:
        for l in open(OUT / 'prompts_all.jsonl', encoding='utf-8'):
            r = json.loads(l)
            if r['messages'] != base[r['id']]['messages']:
                f.write(l)
                n += 1
                print('changed request', r['id'])
    print('PROMPTS', n)


def judge():
    sys.path.insert(0, str(ROOT / 'optimizer'))
    import binary_judge as bj
    bj.VERDICTS = bj.ev.Store(ROOT / 'results/lora/verdicts.jsonl')
    old = json.loads((ROOT / 'results/lora/olmorr/ab_base.routed.judged.json').read_text(encoding='utf-8'))
    new = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(OUT / 'dev_answers_base.jsonl', encoding='utf-8')}
    items = {}
    for s in SETS:
        for it in json.loads((E / 'ctx_v171' / f'contexts_{s}.json').read_text(encoding='utf-8')):
            items[it['id']] = it
    res = []
    for k, a in new.items():
        it = items[k]
        d = it.get('domain', 'DONES')
        va = bool(bj.grade_v2_vote(it['question'], it['reference'], old[k]['answer'], d)['correct'])
        vb = bool(bj.grade_v2_vote(it['question'], it['reference'], a, d)['correct'])
        res.append(dict(id=k, v156=va, v171=vb, answer=a))
        print(k, 'v156', va, 'v171', vb, '|', a[:300].replace('\n', ' '), flush=True)
    (OUT / 'judged.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V171_JUDGED v156', sum(r['v156'] for r in res), 'v171', sum(r['v171'] for r in res), 'of', len(res))


if __name__ == '__main__':
    {'ctx': ctx, 'prompts': prompts, 'judge': judge}[sys.argv[1]]()
