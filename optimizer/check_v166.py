"""Differential prompt check for v166: runs v166 and v156 _lean_answer with a fake generator on the 190 dev requests.
Facility prompts must equal v156; AI prompts must equal the searched prompt + v156 tail (derive sentence allowed).
    python optimizer/check_v166.py dist/submission_v166_ga_prompt_candidate dist/submission_v156_v153_tableskip_candidate results/lora/prompt_ga/result.json
"""
import json, sys, importlib.util
new, old, mock = sys.argv[1:4]
def load(pkg, name):
    sys.path.insert(0, pkg)
    spec = importlib.util.spec_from_file_location(name, pkg + '/main.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.remove(pkg); return m
mn, mo = load(new, 'm166'), load(old, 'm156')
A = 'Keep the answer under 150 words.'; STOP = 'Stop as soon as the question is answered'
res = json.load(open(mock, encoding='utf-8')); prompt = ' '.join(res['best']['s']) + ' ' + A
def sysof(m, q, ctx):
    got = {}
    m._generate_plain = lambda t, mo_, msgs, cap: got.setdefault('s', msgs[0]['content']) and 'x'
    m._lean_answer(q, ctx, None, None); return got['s']
rows = [json.loads(l) for l in open('results/lora/dev_prompts.jsonl', encoding='utf-8')]
c = dict(fac_same=0, fac_diff=0, ai_ok=0, ai_bad=0, devmatch156=0)
for r in rows:
    user = r['messages'][1]['content']
    if '\n\nQuestion: ' in user:
        ctx, q = user.split('\n\nQuestion: ', 1); ctx = ctx[len('Context:\n'):]
    else:
        ctx, q = '', user.split('Question: ', 1)[-1]
    so, sn = sysof(mo, q, ctx), sysof(mn, q, ctx)
    c['devmatch156'] += so == r['messages'][0]['content']
    if STOP in so:
        D = mo._DERIVE_SENTENCE; ok = sn == prompt + so.split(A, 1)[1] or (D in so and sn.replace(D, '') == prompt + so.split(A, 1)[1]); c['ai_ok' if ok else 'ai_bad'] += 1
        if not ok and c['ai_bad'] < 3: print('AI BAD', r['id'], repr(sn[-150:]), repr(so[-150:]))
    else:
        c['fac_same' if sn == so else 'fac_diff'] += 1
print(c)
