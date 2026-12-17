"""Check that the v170 package's built-in OLMo rerank reproduces the offline ctx_olmorr contexts (4-bit locally,
bf16 on the server) and time it per question.

    python optimizer/lora/olmorr_pkg_test.py [set] [n]
"""
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'dist/submission_v170_olmorr_candidate'
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/lora/olmorr/pkgtest'
MID = 'allenai/Olmo-3.1-32B-Instruct'


def split(c):
    return [p.strip() for p in re.split(r'\n\n(?=\[)', c) if p.strip()]


def main():
    s = sys.argv[1] if len(sys.argv) > 1 else 'samples25'
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(ROOT / 'optimizer'))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    mod = importlib.import_module('main')
    from search_sweep import CORPORA
    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(MID, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type='nf4')).eval()
    mod._cache[('tokenizer', MID)] = tok
    mod._cache[MID] = (tok, model)
    mod._MODEL_ID = MID
    mod._RUN_START = time.time()
    t_score = []
    orig = mod._olmo_scores

    def timed(q, texts):
        t = time.time()
        r = orig(q, texts)
        t_score.append(time.time() - t)
        return r
    mod._olmo_scores = timed
    corpus, qfile = CORPORA[s]
    rows = json.loads((E / qfile).read_text(encoding='utf-8'))[:n or None]
    cd = str((ROOT / corpus).resolve())
    mod._retrievers(cd)
    ref = {r['id']: r['contexts']['candidate'] for r in json.loads((E / 'ctx_olmorr' / f'contexts_{s}.json').read_text(encoding='utf-8'))}
    base = {r['id']: r['contexts']['candidate'] for r in json.loads((E / 'ctx_olmorr_base' / f'contexts_{s}.json').read_text(encoding='utf-8'))}
    res, same, closer = [], 0, 0
    for r in rows:
        c = mod._build_context(r['question'], cd, tok)
        a, b, o = set(split(c)), set(split(ref[r['id']])), set(split(base[r['id']]))
        j = len(a & b) / max(1, len(a | b))
        same += c == ref[r['id']]
        closer += j >= len(a & o) / max(1, len(a | o))
        res.append(dict(id=r['id'], identical=c == ref[r['id']], jaccard_offline=round(j, 3),
                        jaccard_v156=round(len(a & o) / max(1, len(a | o)), 3), contexts=dict(candidate=c)))
        print(r['id'], res[-1]['identical'], res[-1]['jaccard_offline'], res[-1]['jaccard_v156'],
              f'{t_score[-1]:.1f}s' if t_score else '', flush=True)
    (OUT / f'contexts_{s}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(f'PKGTEST_DONE {s}: identical {same}/{len(rows)}, closer to offline than to v156 {closer}/{len(rows)}, '
          f'scoring {sum(t_score) / max(1, len(t_score)):.1f}s/question (4-bit, batch {mod.OLMO_RERANK_BATCH})')


if __name__ == '__main__':
    main()
