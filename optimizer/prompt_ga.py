"""Genetic algorithm over answer-prompt clauses with a length penalty (offline, local OLMo + binary judge).

Each individual is a system prompt assembled from clause genes (or a fixed seed text). Fitness on fixed v76 contexts
(25 public samples + 45 DONES dev questions, so only the prompt varies):
    fitness = domain-balanced binary accuracy - LENGTH_PENALTY * mean answer tokens
with LENGTH_PENALTY = 0.0002 (250 tokens cost 0.05). Answers and verdicts are cached by prompt, so survivors are free.
Results: results/prompt_ga/{ledger.jsonl, progress.log, REPORT.md}, best prompt in prompts/ga_best.txt.

    python optimizer/prompt_ga.py [--wait-log results/run_queue.log --wait-for "queue finished"] [--generations 3]
"""
import argparse
import ctypes
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')  # reranker for context pruning runs on CPU; Ollama owns the GPU
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/prompt_ga'
LENGTH_PENALTY = 0.0002
CONTEXT_PENALTY = 0.000005  # per context token (prefill is cheap; light tie-breaker)
CTX_GENES = {'ctx_dedup': [False, True], 'ctx_prune': [0.0, 0.15, 0.30]}
RERANK_DIR = ROOT / 'dist/submission_v76_v73_more_notes_candidate/rerank_model'

GENES = {
    'role': ['You are a scientific expert.', 'You are a precise scientific assistant.'],
    'opening': ['Start with the answer itself, in plain sentences: no heading, no restating the question, no opening such as "Based on the context".',
                'Answer in the first sentence, then support it.',
                'Answer the exact question directly and concisely.'],
    'specifics': ['Pack in every specific the question needs: the key values with units, the names, the conditions, and the reason or mechanism the source gives, in the source\'s own terms.',
                  'Cover every requested part and preserve the source\'s names, values, units, and conditions.'],
    'calc': ['For a calculation, give the equation, the substituted numbers and the result with units in one or two lines.',
             'For calculations, show the key equation and units.'],
    'premise': ['If the context contradicts an assumption in the question, say so in the first sentence.', ''],
    'exclude': ['Leave out everything else: no quoted passages, no evidence lists, no source or reference lists, no summary or concluding restatement, no general background, no hedging about what the context does not say unless the answer is genuinely absent.',
                'Do not quote passages or list sources.', ''],
    'grounding': ['Do not add specific claims that the context does not support.',
                  'Use only facts stated in the context; if the context lacks the answer, say so briefly.'],
    'mechanism': ['When the question asks why or how, give the cause or mechanism the source states.', ''],
    'length': ['Two to five sentences are usually enough.', 'Keep the answer under 100 words.',
               'Keep the answer under 150 words.', ''],
}
# DONES safeguards found by comparing lost DONES answers (first option = omitted, so earlier prompts are unchanged)
GENES['derive'] = ['', 'If the question asks for a quantity that must be computed from values in the context (a volume, ratio, rate or decay constant), compute it and state the result with units.']
GENES['absent'] = ['', 'If the context does not state what is asked, say so plainly instead of estimating or combining unrelated figures.']
GENES['named'] = ['', 'Name the specific codes, methods, models, documents or components the source uses.']
ORDER = ['role', 'opening', 'specifics', 'calc', 'premise', 'exclude', 'grounding', 'mechanism', 'derive', 'absent', 'named', 'length']
DENSE = dict(role=0, opening=0, specifics=0, calc=0, premise=0, exclude=0, grounding=0, mechanism=1, length=0,
             derive=0, absent=0, named=0)


def awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(OUT / 'progress.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def text_of(ind):
    if 'seed_text' in ind:
        return ind['seed_text']
    gs = ind['genes']
    return ' '.join(GENES[g][gs.get(g, 0)] for g in ORDER if GENES[g][gs.get(g, 0)])


def key_of(text):
    return hashlib.sha1(text.encode()).hexdigest()[:10]


_RERANKER = {}


def transform_context(question, context, dedup, prune):
    sys.path.insert(0, str(ROOT / 'optimizer'))
    from context_compact import compact_context, _blocks
    if prune:
        blocks = _blocks(context)
        if len(blocks) > 4:
            if 'm' not in _RERANKER:
                from sentence_transformers import CrossEncoder
                _RERANKER['m'] = CrossEncoder(str(RERANK_DIR), device='cpu')
            scores = _RERANKER['m'].predict([(question, (h + '. ' + b)[:1500]) for h, b in blocks], batch_size=32,
                                            show_progress_bar=False)
            n_drop = int(len(blocks) * prune)
            drop = set(sorted(range(len(blocks)), key=lambda i: scores[i])[:n_drop])
            blocks = [b for i, b in enumerate(blocks) if i not in drop]
            context = '\n\n'.join((h + '\n' if h else '') + b for h, b in blocks)
    if dedup:
        context = compact_context(context, keep_headers=True)
    return context


def contexts_for(ctx, base_items):
    """Context file for one (dedup, prune) setting, cached on disk."""
    path = E / f"prompt_ga_contexts_d{int(ctx['ctx_dedup'])}_p{int(ctx['ctx_prune'] * 100)}.json"
    if not path.exists():
        items = []
        for it in base_items:
            it = json.loads(json.dumps(it))
            it['contexts']['candidate'] = transform_context(it['question'], it['contexts']['candidate'],
                                                            ctx['ctx_dedup'], ctx['ctx_prune'])
            items.append(it)
        path.write_text(json.dumps(items), encoding='utf-8')
    items = json.loads(path.read_text(encoding='utf-8'))
    tokens = sum(len(i['contexts']['candidate']) for i in items) / len(items) / 4.2
    return path, tokens


def evaluate(ind, contexts, ledger):
    text = text_of(ind)
    ctx = ind.get('ctx') or dict(ctx_dedup=False, ctx_prune=0.0)
    contexts, ctx_tokens = contexts_for(ctx, contexts)
    k = key_of(text + json.dumps(ctx, sort_keys=True))
    if k in ledger:
        return ledger[k]
    pfile = OUT / 'prompts' / f'{k}.txt'
    pfile.parent.mkdir(parents=True, exist_ok=True)
    pfile.write_text(text, encoding='utf-8')
    out = OUT / 'runs' / k
    t0 = time.time()
    subprocess.run([sys.executable, 'optimizer/answer_variants.py', '--contexts', str(contexts), '--system', str(pfile),
                    '--no-checklist', '--out', str(out)], cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                   errors='replace')
    rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    rec = dict(key=k, prompt=text, genes=ind.get('genes'), ctx=ctx, seed=ind.get('seed'), accuracy=rep['balanced'],
               per_domain=rep['per_domain'], mean_tokens=rep['mean_tokens'], context_tokens=round(ctx_tokens),
               fitness=rep['balanced'] - LENGTH_PENALTY * rep['mean_tokens'] - CONTEXT_PENALTY * ctx_tokens,
               seconds=round(time.time() - t0))
    with open(OUT / 'ledger.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    ledger[k] = rec
    log(f"{k} fitness {rec['fitness']:.4f} acc {rec['accuracy']:.4f} {json.dumps(rec['per_domain'])} "
        f"tokens {rec['mean_tokens']:.0f} ctx {rec['context_tokens']} ({rec['seconds']}s) {ind.get('seed') or ind.get('genes')} {ctx}")
    awake()
    return rec


def mutate(genes, rng, rate=0.3):
    g = dict(genes)
    for name in ORDER:
        if rng.random() < rate:
            g[name] = rng.randrange(len(GENES[name]))
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wait-log', type=Path)
    ap.add_argument('--wait-for', default='queue finished')
    ap.add_argument('--generations', type=int, default=3)
    ap.add_argument('--seed', type=int, default=11)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    awake()
    if args.wait_log:
        log(f'waiting for "{args.wait_for}" in {args.wait_log}')
        while True:
            p = ROOT / args.wait_log
            if p.exists() and args.wait_for in p.read_text(encoding='utf-8'):
                break
            time.sleep(60)
            awake()
    contexts = E / 'prompt_ga_contexts.json'
    items = json.loads((E / 'v76/contexts_samples25.json').read_text(encoding='utf-8')) + \
        json.loads((E / 'v76/contexts_dones.json').read_text(encoding='utf-8'))
    for it in items:
        if it['id'].startswith('syn') or 'dones' in it['id']:
            it['domain'] = 'DONES'
    contexts.write_text(json.dumps(items), encoding='utf-8')
    contexts = items
    ledger = {}
    if (OUT / 'ledger.jsonl').exists():
        for line in (OUT / 'ledger.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                ledger[r['key']] = r
    rng = random.Random(args.seed)
    v76 = (ROOT / 'dist/submission_v76_v73_more_notes_candidate/system_prompt.txt').read_text(encoding='utf-8').strip()
    plain = dict(ctx_dedup=False, ctx_prune=0.0)

    def rand_ctx():
        return {g: rng.choice(v) for g, v in CTX_GENES.items()}
    pop = [dict(seed='v76', seed_text=v76, ctx=dict(plain)), dict(seed='dense', genes=dict(DENSE), ctx=dict(plain)),
           dict(seed='dense+ctx', genes=dict(DENSE), ctx=dict(ctx_dedup=True, ctx_prune=0.15))]
    while len(pop) < 6:
        pop.append(dict(genes=mutate(DENSE, rng, 0.6), ctx=rand_ctx()))
    prev = sorted((r for r in ledger.values() if r.get('genes')), key=lambda r: -r['fitness'])
    if prev:  # resume: continue from the saved best individuals instead of drawing new random ones
        pop = [dict(seed='v76', seed_text=v76, ctx=dict(plain))] + \
              [dict(genes=dict(r['genes']), ctx=dict(r['ctx'])) for r in prev[:3]]
        top = dict(prev[0]['genes'])
        top.update(derive=1, absent=1, named=1)
        pop.append(dict(seed='best+dones-safeguards', genes=top, ctx=dict(prev[0]['ctx'])))
    log(f'{len(items)} questions, population {len(pop)}, {args.generations} generations, length penalty {LENGTH_PENALTY}/token')
    for gen in range(1, args.generations + 1):
        scored = [(evaluate(ind, contexts, ledger), ind) for ind in pop]
        scored.sort(key=lambda x: -x[0]['fitness'])
        log(f"generation {gen}: best {scored[0][0]['key']} fitness {scored[0][0]['fitness']:.4f} "
            f"acc {scored[0][0]['accuracy']:.4f} tokens {scored[0][0]['mean_tokens']:.0f}")
        elites = [ind for _, ind in scored[:3]]
        gene_elites = [ind for ind in elites if 'genes' in ind] or [dict(genes=dict(DENSE), ctx=dict(plain))]
        children, tries = [], 0
        while len(children) < 3 and tries < 200:
            tries += 1
            pa, pb = rng.choice(gene_elites), rng.choice(gene_elites)
            child = mutate({g: (pa if rng.random() < 0.5 else pb)['genes'].get(g, 0) for g in ORDER}, rng, 0.25)
            cctx = {g: (pa if rng.random() < 0.5 else pb)['ctx'][g] for g in CTX_GENES}
            if rng.random() < 0.25:
                g = rng.choice(list(CTX_GENES))
                cctx[g] = rng.choice(CTX_GENES[g])
            ind = dict(genes=child, ctx=cctx)
            if key_of(text_of(ind) + json.dumps(cctx, sort_keys=True)) not in ledger:
                children.append(ind)
        pop = elites + children
    recs = sorted(ledger.values(), key=lambda r: -r['fitness'])
    best = recs[0]
    (ROOT / 'prompts/ga_best.txt').write_text(best['prompt'], encoding='utf-8')
    base = next((r for r in recs if r.get('seed') == 'v76'), None)
    lines = ['# Prompt GA report', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}. {len(recs)} prompts evaluated on 70 questions '
             f'(25 samples + 45 DONES, v76 contexts). Fitness = balanced binary accuracy - {LENGTH_PENALTY} x mean answer tokens.', '',
             '| key | fitness | accuracy | DONES | AI | answer tokens | context tokens | context genes | seed |', '|---|---|---|---|---|---|---|---|---|']
    for r in recs:
        lines.append(f"| {r['key']} | {r['fitness']:.4f} | {r['accuracy']:.4f} | {r['per_domain'].get('DONES', 0):.3f} | "
                     f"{r['per_domain'].get('AI', 0):.3f} | {r['mean_tokens']:.0f} | {r.get('context_tokens')} | {r.get('ctx')} | {r.get('seed') or ''} |")
    lines += ['', '## Best prompt', '', best['prompt'], '', f"Best context genes: {best.get('ctx')}", '']
    if base:
        lines += [f"v76 prompt: accuracy {base['accuracy']:.4f}, tokens {base['mean_tokens']:.0f}. Best: accuracy "
                  f"{best['accuracy']:.4f}, tokens {best['mean_tokens']:.0f}.",
                  'Local judge caveat: about 6 flips per 110 questions repeat-to-repeat; prefer the best prompt only if its '
                  'accuracy is within noise of v76 while answers are much shorter, and strict-grade the samples before upload.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    log('done')


if __name__ == '__main__':
    main()
