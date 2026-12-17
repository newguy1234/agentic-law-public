"""Reader-as-reranker: let the frozen OLMo judge which retrieved passages help answer the question (DeepEra, Lit3R:
LLM evidence verification), fused with v156's MiniLM cross-encoder order.

    python optimizer/lora/olmo_rerank.py dump    # CPU: v156 context build, records each question's top-K reranked candidates
    python optimizer/lora/olmo_rerank.py score   # GPU (4-bit OLMo): yes/no log-odds per (question, passage)
    python optimizer/lora/olmo_rerank.py build   # CPU: v156 context build with the fused order -> ctx_olmorr
Dev sets: samples25 dones spiqaB60 scidqa60. Output: results/lora/olmorr/.
"""
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
OUT = ROOT / 'results/lora/olmorr'
E = ROOT / 'results/evaluator_v2_20261014'
SETS = ['samples25', 'dones', 'spiqaB60', 'scidqa60']
TOPK = 30  # candidates OLMo scores per question (cross-encoder top)
RRF_K = 10  # small k: rank differences near the top matter


def _module():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(ROOT / 'optimizer'))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    return importlib.import_module('main'), tok


def _key(q):
    return ' '.join(q.split())[:300]


def contexts(tag, patch):
    mod, tok = _module()
    from search_sweep import CORPORA
    orig = mod.rerank
    mod.rerank = lambda question, cands, **kw: patch(orig, question, cands, **kw)
    d = E / tag
    d.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        corpus, qfile = CORPORA[s]
        rows = json.loads((E / qfile).read_text(encoding='utf-8'))
        cd = str((ROOT / corpus).resolve())
        mod._cache.clear()
        mod._CONTEXT_SELECTION_CACHE.clear()
        t0 = time.time()
        mod._retrievers(cd)
        res = [dict(r, contexts=dict(candidate=mod._build_context(r['question'], cd, tok))) for r in rows]
        (d / f'contexts_{s}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        print(f'{s}: {time.time() - t0:.0f}s', flush=True)


def dump():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}

    def patch(orig, question, cands, **kw):
        out = orig(question, cands, **kw)
        rec.setdefault(_key(question), [h['text'] for h in out[:TOPK]])
        return out
    contexts('ctx_olmorr_base', patch)
    (OUT / 'candidates.json').write_text(json.dumps(rec, ensure_ascii=False), encoding='utf-8')
    print('DUMP_DONE', len(rec), 'questions')


def score():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    name = 'allenai/Olmo-3.1-32B-Instruct'
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type='nf4')).eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', ' Yes', 'yes')]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ('No', ' No', 'no')]
    cands = json.loads((OUT / 'candidates.json').read_text(encoding='utf-8'))
    path = OUT / 'scores.json'
    scores = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    t0 = time.time()
    for n, (q, texts) in enumerate(cands.items()):
        if q in scores:
            continue
        row = []
        for t in texts:
            msg = [{'role': 'user', 'content': f'Question: {q}\n\nPassage: {t[:2500]}\n\nDoes this passage contain '
                    'information that directly helps answer the question? Answer Yes or No.'}]
            ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].to(0)
            with torch.no_grad():
                lp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
            row.append(float(torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)))
        scores[q] = row
        if n % 10 == 0:
            path.write_text(json.dumps(scores), encoding='utf-8')
            print(f'{n}/{len(cands)} {(time.time() - t0) / (n + 1):.1f}s/question', flush=True)
    path.write_text(json.dumps(scores), encoding='utf-8')
    print('SCORE_DONE', len(scores))


def build():
    scores = json.loads((OUT / 'scores.json').read_text(encoding='utf-8'))
    cands = json.loads((OUT / 'candidates.json').read_text(encoding='utf-8'))

    def patch(orig, question, cands_in, **kw):
        out = orig(question, cands_in, **kw)
        s = scores.get(_key(question))
        if not s:
            return out
        top = out[:len(s)]
        olmo_rank = {i: r for r, i in enumerate(sorted(range(len(top)), key=lambda i: -s[i]), 1)}
        fused = sorted(range(len(top)), key=lambda i: -(1 / (RRF_K + i + 1) + 1 / (RRF_K + olmo_rank[i])))
        return [top[i] for i in fused] + out[len(s):]
    contexts('ctx_olmorr', patch)
    print('BUILD_DONE')


if __name__ == '__main__':
    {'dump': dump, 'score': score, 'build': build}[sys.argv[1]]()
