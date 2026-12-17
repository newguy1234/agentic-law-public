"""SciDQA (Singh et al., EMNLP 2024: reviewer questions, author answers, OpenReview papers) as an AI-paper dev set.
The paper texts come from the authors' OSF pickles, loaded with a restricted unpickler that only allows built-in
containers (a pickle can otherwise run code). Each sampled paper's camera-ready Nougat text becomes a .md file in
data/eval_corpus/scidqa/ (the package reads .md as text), and questions are prefixed with the paper title.

    python optimizer/make_scidqa_dev.py --papers 30 --per-paper 2
"""
import argparse
import io
import json
import pickle
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/benchmarks/scidqa'
SAFE = {('builtins', n) for n in ('dict', 'list', 'str', 'int', 'float', 'tuple', 'set', 'frozenset', 'bool')}
SAFE |= {('collections', 'OrderedDict'), ('collections', 'defaultdict')}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refused {module}.{name}')


def load(path):
    return SafeUnpickler(io.BytesIO(path.read_bytes())).load()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', type=int, default=30)
    ap.add_argument('--per-paper', type=int, default=2)
    ap.add_argument('--distractors', type=int, default=70)
    args = ap.parse_args()
    tabs = load(SRC / 'osf/relevant_ptabs.pkl')
    full = load(SRC / 'osf/papers_fulltext_nougat.pkl')
    qa = [json.loads(l) for l in (SRC / 'test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    by = {}
    for q in qa:
        a = re.sub(r'^\s*A:\s*', '', q['ans']).strip()
        draft_only = re.search(r'\b(lines?|l\.)\s*\d|\btypos?\b|\bmisprint', q['que'], re.I)  # about the submitted draft
        if q['pid'] in tabs and full.get('final', {}).get(q['pid']) and len(a) > 40 and len(q['que']) > 25 and not draft_only:
            by.setdefault(q['pid'], []).append((q, a))
    rng = random.Random(20261016)
    pids = sorted(p for p, v in by.items() if len(v) >= args.per_paper)
    rng.shuffle(pids)
    corpus = ROOT / 'data/eval_corpus/scidqa'
    corpus.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in pids[:args.papers]:
        title = ' '.join(str(tabs[pid]['title']).split())
        (corpus / f'{pid}.md').write_text(f'# {title}\n\n{full["final"][pid]}', encoding='utf-8')
        for q, a in rng.sample(by[pid], args.per_paper):
            rows.append(dict(id=f'scidqa_{q["id"]}', family='scidqa', domain='AI',
                             question=f"In the paper '{title}', {q['que'][0].lower() + q['que'][1:]}", reference=a))
    for pid in pids[args.papers:args.papers + args.distractors]:  # papers without questions, so retrieval must choose
        title = ' '.join(str(tabs[pid]['title']).split())
        (corpus / f'{pid}.md').write_text(f'# {title}\n\n{full["final"][pid]}', encoding='utf-8')
    out = ROOT / f'results/evaluator_v2_20261014/dev_scidqa{len(rows)}.json'
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f'{len(by)} papers with text; wrote {len(rows)} questions to {out}, corpus {corpus} ({args.papers} papers)')


if __name__ == '__main__':
    main()
