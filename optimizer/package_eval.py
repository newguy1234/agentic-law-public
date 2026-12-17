"""Package-faithful answer test: build each answer request with the package's OWN code (system prompt, per-question
length budget, premise note, guidance, arithmetic check -- whatever its main.py does), generate on the local Ollama
OLMo, grade with the routed judge. Only the generation backend differs from the server (Ollama q4 vs transformers bf16).

    python optimizer/package_eval.py --set samples25 --packages v88=dist/... v90=dist/... [--contexts v90]
Contexts: E/<contexts or name>/contexts_<set>.json (retrieval is identical across packages that share it).
"""
import argparse
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
NUM_CTX = 12288  # --num-ctx; 16384 for full-paper contexts


def load_package(name, pkg):
    """Import a package's main.py under a unique module name without loading any model."""
    pkg = ROOT / pkg
    sys.path.insert(0, str(pkg))
    for mod in ('answer_intent', 'arith_check', 'premise'):
        sys.modules.pop(mod, None)  # each package ships its own copy
    spec = importlib.util.spec_from_file_location(f'pkg_{name}', pkg / 'main.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.path.remove(str(pkg))
    return m


class Capture:
    """Stand-in for _generate_plain: records the messages and cap, generates with Ollama."""

    def __init__(self):
        self.calls = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--packages', nargs='+', required=True)
    ap.add_argument('--contexts', help='context folder name shared by all packages (default: each package name)')
    ap.add_argument('--strict', action='store_true', help='completeness-aware judge (binary_judge.grade_strict)')
    ap.add_argument('--ensemble', action='store_true', help='majority of three rubrics + completeness (binary_judge.grade_ensemble)')
    ap.add_argument('--num-ctx', type=int, default=12288)
    args = ap.parse_args()
    global NUM_CTX
    NUM_CTX = args.num_ctx
    grade = bj.grade_ensemble if args.ensemble else (bj.grade_strict if args.strict else bj.grade_routed)
    out = ROOT / 'results/package_eval' / args.set
    out.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    bj.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    results = {}
    for spec in args.packages:
        name, pkg = spec.split('=', 1)
        ctx_name = args.contexts or name
        if '@' in pkg:  # name=package@contexts_folder
            pkg, ctx_name = pkg.split('@', 1)
        m = load_package(name, pkg)
        items = json.loads((E / ctx_name / f'contexts_{args.set}.json').read_text(encoding='utf-8'))

        def fake_generate(tokenizer, model, messages, max_new_tokens):
            system, user = messages[0]['content'], messages[1]['content']
            opts = dict(temperature=0, seed=83, num_ctx=NUM_CTX, num_batch=1024, num_predict=int(max_new_tokens))
            key = ev.digest('pkg', system, user, str(max_new_tokens))
            row = ev.ANSWERS.get(key)
            if row is None:
                r = ev.generate(ev.chatml(system, user), opts)
                row = dict(key=key, answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
                ev.ANSWERS.put(row)
            fake_generate.last = row
            return row['answer']
        m._generate_plain = fake_generate

        def run(it, m=m, fake_generate=fake_generate):
            text = m._lean_answer(it['question'], it['contexts']['candidate'], None, None)
            tokens = getattr(fake_generate, 'last', {}).get('tokens', 0)
            v = grade(it['question'], it['reference'], text, it.get('domain', 'AI'))
            return it['id'], it.get('domain', 'AI'), bool(v['correct']), tokens, text

        with ThreadPoolExecutor(1) as pool:  # fake_generate.last is shared state: one worker per package
            rows = list(pool.map(run, items))
        dom = lambda d: [r[2] for r in rows if r[1] == d]
        acc = {d: round(sum(dom(d)) / len(dom(d)), 3) for d in ('DONES', 'AI') if dom(d)}
        results[name] = dict(accuracy=acc, n=len(rows), mean_tokens=round(sum(r[3] for r in rows) / len(rows)),
                             answers={r[0]: dict(ok=r[2], tokens=r[3], answer=r[4]) for r in rows})
        print(name, acc, 'tokens', results[name]['mean_tokens'], flush=True)
    tag = '_'.join(spec.split('=', 1)[0] for spec in args.packages)
    (out / f'results_{tag}.json').write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')
    (out / 'results.json').write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()

