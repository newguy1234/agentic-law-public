"""SPIQA test-B (Pramanick et al., NeurIPS 2024; human-written QASA questions whose evidence is in a figure or table)
as an AI-paper dev set in the dev_*.json format. Questions are prefixed with the paper title, as the organisers' AI
questions name their paper. All 65 papers are in data/benchmarks/qasa/pdfs (used as the corpus, 120 PDFs).

    python optimizer/make_spiqa_dev.py --n 60
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/evaluator_v2_20261014/dev_spiqaB60.json')
    args = ap.parse_args()
    d = json.loads((ROOT / 'data/benchmarks/spiqa/SPIQA_testB.json').read_text(encoding='utf-8'))
    fig, tab = [], []
    for arxiv, p in d.items():
        for i, q in enumerate(p['question']):
            ref = (p['composition'][i] or '').strip()
            if not ref or not q.strip():
                continue
            row = dict(id=f'spiqaB_{arxiv}_{p["question_id"][i]}', family='spiqa_b', domain='AI',
                       question=f"In the paper '{p['title']}', {q.strip()[0].lower() + q.strip()[1:]}",
                       reference=ref, evidence='table' if p['Is_table_in_evidence'][i] and not p['Is_figure_in_evidence'][i] else 'figure')
            (tab if row['evidence'] == 'table' else fig).append(row)
    rng = random.Random(20261016)
    rng.shuffle(fig)
    rng.shuffle(tab)
    out = fig[:args.n // 2] + tab[:args.n - args.n // 2]
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f'{len(fig)} figure + {len(tab)} table questions available; wrote {len(out)} to {args.out}')


if __name__ == '__main__':
    main()
