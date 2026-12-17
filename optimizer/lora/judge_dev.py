"""Judge dev answers generated on the rented GPU (gen_dev.py) with the local routed judge, base against adapters.
Needs the experiment server (start_olmo32b_fast.ps1). Run the files one after another, never in parallel.

    python optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_reader_adapter_epoch2.jsonl [--strict]
Writes <file>.judged.json next to each input and prints per-set scores and the flips against the first file.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'results/evaluator_v2_20261014'
sys.path.insert(0, str(ROOT / 'optimizer'))
import binary_judge as bj  # noqa: E402


def main():
    files = [a for a in sys.argv[1:] if not a.startswith('--')]
    bj.VERDICTS = bj.ev.Store(ROOT / 'results/lora/verdicts.jsonl')  # shared verdict cache for the dev answers
    grade = bj.grade_strict if '--strict' in sys.argv else bj.grade_routed
    tag = 'strict' if '--strict' in sys.argv else 'routed'
    items = {}
    for s in ('samples25', 'dones', 'scidqa60', 'spiqaB60'):
        for it in json.loads((E / 'ctx_v145' / f'contexts_{s}.json').read_text(encoding='utf-8')):
            items[it['id']] = dict(it, set=s)
    results = []
    for f in files:
        out = Path(f).with_suffix(f'.{tag}.judged.json')
        judged = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            if r['id'] in judged:
                continue
            it = items[r['id']]
            v = grade(it['question'], it['reference'], r['answer'], it.get('domain', 'AI'))
            judged[r['id']] = dict(ok=bool(v.get('correct')), answer=r['answer'], set=it['set'])
            out.write_text(json.dumps(judged, ensure_ascii=False, indent=1), encoding='utf-8')
        results.append((Path(f).name, judged))
    base = results[0][1]
    for name, judged in results:
        per = {s: sum(v['ok'] for v in judged.values() if v['set'] == s) for s in ('samples25', 'dones', 'scidqa60', 'spiqaB60')}
        words = sum(len(v['answer'].split()) for v in judged.values()) / max(1, len(judged))
        gains = sorted(k for k in judged if k in base and judged[k]['ok'] and not base[k]['ok'])
        losses = sorted(k for k in judged if k in base and base[k]['ok'] and not judged[k]['ok'])
        print(f'{name}: total {sum(per.values())}/{len(judged)} {per} | mean words {words:.0f}')
        if judged is not base:
            print(f'   gains {len(gains)}: {gains}\n   losses {len(losses)}: {losses}')


if __name__ == '__main__':
    main()
