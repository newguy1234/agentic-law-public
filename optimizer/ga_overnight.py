"""Offline overnight search over the package's tools and retrieval settings (no internet needed).

Phase A  screens index-time tools (MATH_TEXT, FIGURE_PASSAGES, FIGURE_NOTES, EXTRACT_TABLES) with default retrieval.
Phase B  runs a genetic algorithm over retrieval/selection genes under the best index variant.
Phase C  answers the best configurations with local OLMo (Ollama) and grades them with the binary judge.

Fitness (A, B): required-fact coverage of the context (reference numbers and rarity-weighted key terms,
hh_policy.targets/coverage), domain-balanced over DONES and AI questions; the rarity weights are frozen from the first
evaluation so all configurations are scored on the same scale. Each question is also tagged with requirement classes
(exponent, figure, numeric, conceptual) and coverage is reported per class, showing which tool serves which
requirement. Everything is appended to results/ga_overnight/ledger.jsonl, so the run resumes after an interruption.
Contexts are built on CPU (CUDA hidden); Ollama owns the GPU.

    python optimizer/ga_overnight.py --hours 9
"""
import argparse
import ast
import gc
import hashlib
import importlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ga_overnight'
PACKAGE = ROOT / 'dist/submission_v77_math_text_candidate'
E = ROOT / 'results/evaluator_v2_20261014'
SETS = [  # (question file, corpus)
    (E / 'dev.json', ROOT / 'data/eval_corpus/public_complete'),          # 25 public samples + 40 QASA (AI)
    (E / 'dev_dones.json', ROOT / 'data/eval_corpus/dones_complete'),     # 45 DONES dev
    (E / 'dev_figure_questions.json', ROOT / 'data/eval_corpus/dones_pdfs'),  # 4 figure-only DONES
]
INDEX_GENES = ['MATH_TEXT', 'FIGURE_PASSAGES', 'FIGURE_NOTES', 'EXTRACT_TABLES']
SELECT_GENES = {
    'RETRIEVAL_CONTEXT_TOKENS': [7000, 8000, 9000, 10000],
    'RETRIEVAL_CANDIDATES': [40, 60, 80],
    'MAX_CONTEXT_PAPERS': [6, 12, 24],
    'NEIGHBOR_DEPTH': [0, 1, 2],
    'NEIGHBOR_ANCHORS': [2, 3, 5],
    'CONTEXT_ORDER': ['source', 'edges'],
    'TABLE_PROBE_K': [0, 4, 8],
    'ARXIV_K': [4, 8, 12],
    'MULTI_INTENT': [False, True],
    'RERANK_FUSION': [False, True],
}
DEFAULT_SELECT = dict(RETRIEVAL_CONTEXT_TOKENS=9000, RETRIEVAL_CANDIDATES=60, MAX_CONTEXT_PAPERS=24, NEIGHBOR_DEPTH=1,
                      NEIGHBOR_ANCHORS=3, CONTEXT_ORDER='source', TABLE_PROBE_K=0, ARXIV_K=8, MULTI_INTENT=False,
                      RERANK_FUSION=False)
INDEX_VARIANTS = [  # most informative first: v77 default, v76 (no math text), then single tools off
    dict(MATH_TEXT=True, FIGURE_PASSAGES=True, FIGURE_NOTES=True, EXTRACT_TABLES=True),
    dict(MATH_TEXT=False, FIGURE_PASSAGES=True, FIGURE_NOTES=True, EXTRACT_TABLES=True),
    dict(MATH_TEXT=True, FIGURE_PASSAGES=False, FIGURE_NOTES=True, EXTRACT_TABLES=True),
    dict(MATH_TEXT=True, FIGURE_PASSAGES=True, FIGURE_NOTES=False, EXTRACT_TABLES=True),
    dict(MATH_TEXT=True, FIGURE_PASSAGES=True, FIGURE_NOTES=True, EXTRACT_TABLES=False),
    dict(MATH_TEXT=False, FIGURE_PASSAGES=False, FIGURE_NOTES=False, EXTRACT_TABLES=True),
]

_EXP_REF = re.compile(r'(?:\d\s*[x×]\s*10|10\^|\$10\^|10\{|\de[-+]?\d|\\times\s*10)')
_FIG_REF = re.compile(r'\b(?:fig(?:ure)?\.?\s*\d|plot|curve|graph|map)\b', re.I)


def requirement_classes(row):
    ref, q = row['reference'], row['question']
    classes = []
    if _EXP_REF.search(ref) or re.search(r'\d+(?:\.\d+)?\s*[x×]\s*10', q):
        classes.append('exponent')
    if _FIG_REF.search(ref) or _FIG_REF.search(q):
        classes.append('figure')
    if re.search(r'\d', re.sub(r'\[\d+\]', '', ref)):
        classes.append('numeric')
    else:
        classes.append('conceptual')
    return classes


def key_of(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


class Evaluator:
    def __init__(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        sys.path.insert(0, str(PACKAGE))
        from transformers import AutoTokenizer
        import hh_policy
        self.hh = hh_policy
        self.tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
        self.mod = importlib.import_module('main')
        self.rows = []
        for qfile, corpus in SETS:
            for r in json.loads(qfile.read_text(encoding='utf-8')):
                r = {k: v for k, v in r.items() if k != 'contexts'}
                r['_corpus'] = str(corpus.resolve())
                r['_domain'] = 'DONES' if (r.get('domain') == 'DONES' or 'dones' in r['id'] or r['id'].startswith('fig_')) else 'AI'
                r['_classes'] = requirement_classes(r)
                self.rows.append(r)
        self.index_state = None
        self.df = None
        df_path = OUT / 'df.json'
        if df_path.exists():
            self.df = Counter(json.loads(df_path.read_text(encoding='utf-8')))

    def _set_index(self, variant):
        if self.index_state == variant:
            return
        for k, v in variant.items():
            setattr(self.mod, k, v)
        self.mod._cache.clear()
        self.mod._CONTEXT_SELECTION_CACHE.clear()
        gc.collect()
        self.index_state = dict(variant)

    def contexts(self, variant, select):
        self._set_index(variant)
        for k, v in select.items():
            setattr(self.mod, k, v)
        self.mod._CONTEXT_SELECTION_CACHE.clear()
        out = []
        for r in self.rows:
            c = self.mod._build_context(r['question'], r['_corpus'], self.tok)
            out.append((r, c))
        return out

    def score(self, pairs):
        if self.df is None:
            self.df = Counter()
            for _, c in pairs:
                self.df.update(set(re.findall(r'[a-z][a-z\-]{3,}', c.lower())))
            (OUT / 'df.json').write_text(json.dumps(self.df), encoding='utf-8')
        n_docs = len(pairs)
        per, by_dom, by_cls, tokens = {}, {}, {}, []
        for r, c in pairs:
            numbers, terms = self.hh.targets(r, self.df, n_docs)
            cov = self.hh.coverage([c], numbers, terms)
            per[r['id']] = round(cov, 4)
            by_dom.setdefault(r['_domain'], []).append(cov)
            for cl in r['_classes']:
                by_cls.setdefault(cl, []).append(cov)
            tokens.append(len(c) / 4.2)
        dom = {d: sum(v) / len(v) for d, v in by_dom.items()}
        return dict(fitness=sum(dom.values()) / len(dom), domains=dom,
                    classes={k: round(sum(v) / len(v), 4) for k, v in by_cls.items()},
                    class_counts={k: len(v) for k, v in by_cls.items()},
                    mean_context_tokens=round(sum(tokens) / len(tokens)), per_question=per)


def load_ledger():
    p = OUT / 'ledger.jsonl'
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec['key']] = rec
    return out


def append(rec):
    with open(OUT / 'ledger.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(OUT / 'progress.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def evaluate(ev, ledger, phase, variant, select, save_contexts=False):
    cfg = dict(index=variant, select=select)
    k = key_of(cfg)
    if k in ledger:
        return ledger[k]
    t0 = time.monotonic()
    pairs = ev.contexts(variant, select)
    s = ev.score(pairs)
    rec = dict(key=k, phase=phase, config=cfg, seconds=round(time.monotonic() - t0), **s)
    append(rec)
    ledger[k] = rec
    if save_contexts or phase == 'A':
        ctx = [dict({kk: vv for kk, vv in r.items() if not kk.startswith('_')}, contexts=dict(candidate=c)) for r, c in pairs]
        (OUT / 'contexts').mkdir(exist_ok=True)
        (OUT / 'contexts' / f'{k}.json').write_text(json.dumps(ctx), encoding='utf-8')
    log(f"{phase} {k} fitness {s['fitness']:.4f} dom {json.dumps({d: round(v, 4) for d, v in s['domains'].items()})} "
        f"cls {json.dumps(s['classes'])} tokens {s['mean_context_tokens']} ({rec['seconds']}s)")
    return rec


def mutate(sel, rate, rng):
    child = dict(sel)
    for g, vals in SELECT_GENES.items():
        if rng.random() < rate:
            child[g] = rng.choice([v for v in vals if v != child[g]] or vals)
    return child


def crossover(a, b, rng):
    return {g: (a if rng.random() < 0.5 else b)[g] for g in SELECT_GENES}


def answer_and_grade(cfg_key, label):
    """Phase C: local OLMo answers (premise note on, package system prompt) and binary judge."""
    ctx = OUT / 'contexts' / f'{cfg_key}.json'
    out = OUT / 'answers' / label
    cmd = [sys.executable, str(ROOT / 'optimizer/answer_variants.py'), '--contexts', str(ctx), '--system',
           str(PACKAGE / 'system_prompt.txt'), '--no-checklist', '--out', str(out)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    rep = out / 'report.json'
    return json.loads(rep.read_text(encoding='utf-8')) if rep.exists() else dict(error=r.stderr[-800:])


def write_report(ledger, answers):
    recs = sorted(ledger.values(), key=lambda r: -r['fitness'])
    lines = ['# Overnight search report', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}. {len(recs)} configurations evaluated.', '',
             '## Phase A: index-time tools (default retrieval)', '',
             '| MATH_TEXT | FIG_PASSAGES | FIG_NOTES | TABLES | fitness | DONES | AI | exponent | figure | numeric | conceptual | tokens |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in [r for r in recs if r['phase'] == 'A']:
        i, c, d = r['config']['index'], r['classes'], r['domains']
        lines.append(f"| {i['MATH_TEXT']} | {i['FIGURE_PASSAGES']} | {i['FIGURE_NOTES']} | {i['EXTRACT_TABLES']} | {r['fitness']:.4f} | "
                     f"{d.get('DONES', 0):.4f} | {d.get('AI', 0):.4f} | {c.get('exponent', 0):.3f} | {c.get('figure', 0):.3f} | "
                     f"{c.get('numeric', 0):.3f} | {c.get('conceptual', 0):.3f} | {r['mean_context_tokens']} |")
    lines += ['', '## Top 10 configurations (all phases)', '']
    for r in recs[:10]:
        lines.append(f"- {r['key']} ({r['phase']}) fitness {r['fitness']:.4f}, DONES {r['domains'].get('DONES', 0):.4f}, "
                     f"AI {r['domains'].get('AI', 0):.4f}, tokens {r['mean_context_tokens']}: index {r['config']['index']}, "
                     f"select {r['config']['select']}")
    if answers:
        lines += ['', '## Phase C: answered with local OLMo, binary judge', '']
        for label, rep in answers.items():
            lines.append(f"- {label}: {json.dumps(rep)}")
    lines += ['', 'Caveat: context coverage is a proxy; local answer grading uses Q4 OLMo and the local judge, which '
              'disagreed with the leaderboard before. Treat gains below ~0.02 coverage or ~3 answers as noise.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hours', type=float, default=9.0)
    ap.add_argument('--answer-reserve-hours', type=float, default=2.5)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.hours * 3600
    search_end = deadline - args.answer_reserve_hours * 3600
    rng = random.Random(args.seed)
    ledger = load_ledger()
    log(f'start, {len(ledger)} configs already in ledger; search until {time.ctime(search_end)}, stop by {time.ctime(deadline)}')
    ev = Evaluator()
    log(f'{len(ev.rows)} questions; requirement classes {Counter(c for r in ev.rows for c in r["_classes"])}')

    # Phase A: index variants with default retrieval
    for variant in INDEX_VARIANTS:
        if time.time() > search_end:
            break
        evaluate(ev, ledger, 'A', variant, DEFAULT_SELECT)
    write_report(ledger, {})
    a_recs = [r for r in ledger.values() if r['phase'] == 'A']
    best_variant = max(a_recs, key=lambda r: r['fitness'])['config']['index'] if a_recs else INDEX_VARIANTS[0]
    log(f'phase A best index variant {best_variant}')

    # Phase B: GA over selection genes under the best index variant
    pop = [dict(DEFAULT_SELECT)] + [mutate(DEFAULT_SELECT, 0.35, rng) for _ in range(7)]
    gen = 0
    while time.time() < search_end:
        gen += 1
        scored = []
        for sel in pop:
            if time.time() > search_end:
                break
            scored.append((evaluate(ev, ledger, f'B{gen}', best_variant, sel), sel))
        b_all = [(r, r['config']['select']) for r in ledger.values()
                 if r['config']['index'] == best_variant]
        b_all.sort(key=lambda x: -x[0]['fitness'])
        elites = [s for _, s in b_all[:4]]
        log(f'generation {gen} done; best so far {b_all[0][0]["key"]} fitness {b_all[0][0]["fitness"]:.4f}')
        write_report(ledger, {})
        pop = [dict(e) for e in elites[:2]]
        while len(pop) < 8 and elites:
            child = mutate(crossover(rng.choice(elites), rng.choice(elites), rng), 0.2, rng)
            if key_of(dict(index=best_variant, select=child)) not in ledger and child not in pop:
                pop.append(child)
            elif rng.random() < 0.3:
                pop.append(mutate(rng.choice(elites), 0.5, rng))

    # Phase C: answer and grade the best GA configuration and the v77 / v76 defaults
    b_best = max([r for r in ledger.values() if r['config']['index'] == best_variant], key=lambda r: r['fitness'])
    picks = {'ga_best': b_best}
    for label, variant in (('v77_default', INDEX_VARIANTS[0]), ('v76_default', INDEX_VARIANTS[1])):
        k = key_of(dict(index=variant, select=DEFAULT_SELECT))
        if k in ledger:
            picks[label] = ledger[k]
    if b_best['key'] not in [r['key'] for r in a_recs] and not (OUT / 'contexts' / f"{b_best['key']}.json").exists():
        evaluate(ev, {}, 'C', b_best['config']['index'], b_best['config']['select'], save_contexts=True)
    answers = {}
    for label, rec in picks.items():
        if time.time() > deadline:
            log('deadline reached before all answers')
            break
        log(f'phase C answering {label} ({rec["key"]})')
        answers[label] = answer_and_grade(rec['key'], label)
        log(f'phase C {label}: {json.dumps({k: v for k, v in answers[label].items() if k in ("balanced", "per_domain", "mean_tokens", "error")})}')
        write_report(ledger, answers)
    write_report(ledger, answers)
    log('FINISHED')


if __name__ == '__main__':
    main()
