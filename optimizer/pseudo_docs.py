"""Query2doc-style pseudo passages (Wang et al., EMNLP 2023): the answer model writes a short passage answering the
question WITHOUT any context; the passage's terms are then searched alongside the question (search_sweep S7).
Generated with the local Ollama OLMo (temperature 0, 128 tokens), cached in results/search_sweep/pseudo_docs.json.

    python optimizer/pseudo_docs.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/search_sweep/pseudo_docs.json'
SYSTEM = 'You are a scientific expert.'
PROMPT = 'Write a short technical passage (3-4 sentences) that answers the question, as it might appear in a research paper.\n\nQuestion: {q}'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    done = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
    qs = []
    for f in ('dev_samples25', 'dev_dones', 'dev_spiqaB60', 'dev_scidqa60'):
        qs += json.loads((E / f'{f}.json').read_text(encoding='utf-8'))
    for i, q in enumerate(qs, 1):
        if q['question'] in done:
            continue
        r = ev.generate(ev.chatml(SYSTEM, PROMPT.format(q=q['question'])),
                        dict(temperature=0, seed=1, num_ctx=2048, num_predict=128))
        done[q['question']] = r.get('response', '').strip()
        if i % 10 == 0:
            OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding='utf-8')
            print(i, '/', len(qs), flush=True)
    OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding='utf-8')
    print('done', len(done))


if __name__ == '__main__':
    main()
