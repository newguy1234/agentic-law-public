"""How much do v169's figure links add over v156's figure passages? Per corpus: figures with a passage, sentences
citing them, figures recovered without a located drawing, and "Shows:" labels.

    python optimizer/lora/cnn/figure_links_stats.py
"""
import importlib.util
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[3]


def load(pkg):
    spec = importlib.util.spec_from_file_location(f'fi_{pkg[-12:]}', ROOT / 'dist' / pkg / 'figure_index.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


OLD, NEW = load('submission_v156_v153_tableskip_candidate'), load('submission_v169_figlinks_candidate')
CORPORA = {'public (samples25)': 'data/eval_corpus/public_complete/clean', 'dones': 'data/eval_corpus/dones_complete/dones_sources',
           'spiqaB60': 'data/benchmarks/qasa/pdfs', 'scidqa60': 'data/eval_corpus/scidqa'}


def stats(passages):
    sent = sum(len(re.findall(r'(?<=[.!?])\s', p.split('Discussed in the text: ', 1)[1])) + 1
               for p in passages if 'Discussed in the text: ' in p)
    return dict(figures=len(passages), cited=sum('Discussed in the text' in p for p in passages), sentences=sent,
                shows=sum('\nShows: ' in p for p in passages), chars=sum(map(len, passages)))


def main():
    out = {}
    for name, d in CORPORA.items():
        tot = {'v156': {}, 'v169': {}}
        for pdf in sorted((ROOT / d).rglob('*.pdf')):
            try:
                with pymupdf.open(pdf) as doc:
                    for tag, mod in (('v156', OLD), ('v169', NEW)):
                        for k, v in stats(mod.document_figure_passages(doc)).items():
                            tot[tag][k] = tot[tag].get(k, 0) + v
            except Exception as e:
                print('skip', pdf.name, repr(e)[:80])
        out[name] = tot
        print(name, json.dumps(tot), flush=True)
    (ROOT / 'results/lora/figure/figure_links_stats.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
