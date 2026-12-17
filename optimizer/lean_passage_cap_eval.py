"""Paired evidence-recall ablation of the per-paper passage cap (not answer accuracy)."""
import argparse
import json
import time
from pathlib import Path

from lean_retrieval_eval import QASA, ROOT, load_questions, shingles, submission


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--n', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--caps', type=int, nargs='+', default=[10, 16, 24])
    parser.add_argument('--out', type=Path, default=ROOT / 'results/lean_passage_cap_eval.json')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct', local_files_only=True)
    submission.ARXIV_K = 0
    submission.CONTEXT_ORDER = 'source'
    questions = load_questions(args.n, args.seed)
    report = {'metric': 'annotated evidence recall, not answer correctness',
              'seed': args.seed, 'n': len(questions), 'variants': {str(c): [] for c in args.caps}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for i, q in enumerate(questions, 1):
        gold = [shingles(e['context']) for e in q.get('evidential_info', [])
                if len(e.get('context', '').split()) >= 15]
        for cap in args.caps:
            submission.MAX_CONTEXT_PAPERS = cap
            context = submission._build_context(q['question'], str(QASA / 'pdfs'), tokenizer)
            retrieved = shingles(context)
            found = [bool(g) and len(g & retrieved) / len(g) >= .5 for g in gold]
            report['variants'][str(cap)].append({
                'id': f"{q['paper_id']}#{q['question_id']}", 'hit': any(found),
                'coverage': sum(found) / len(found) if found else 0,
                'tokens': len(tokenizer(context, add_special_tokens=False)['input_ids'])})
        report['completed'] = i
        report['elapsed_seconds'] = time.time() - started
        report['summary'] = {cap: {
            'hit': sum(r['hit'] for r in rows) / len(rows),
            'coverage': sum(r['coverage'] for r in rows) / len(rows),
            'mean_tokens': sum(r['tokens'] for r in rows) / len(rows)}
            for cap, rows in report['variants'].items()}
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
        if i % 10 == 0 or i == len(questions):
            print(f"{i}/{len(questions)} {report['summary']}", flush=True)


if __name__ == '__main__':
    main()
