"""Build a package's own retrieval contexts (CPU, no generation) for dev sets, timing indexing per corpus.

    python optimizer/pkg_contexts.py <package_dir> <out_folder_name> samples25 dones spiqaB60
Writes results/evaluator_v2_20261014/<out_folder_name>/contexts_<set>.json (same format as search_sweep.py)."""
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
sys.path.insert(0, str(ROOT / 'optimizer'))
from search_sweep import CORPORA  # noqa: E402


def main():
    pkg, out, sets = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(pkg))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    mod = importlib.import_module('main')
    d = E / out
    d.mkdir(parents=True, exist_ok=True)
    for s in sets:
        corpus, qfile = CORPORA[s]
        rows = json.loads((E / qfile).read_text(encoding='utf-8'))
        cd = str((ROOT / corpus).resolve())
        mod._cache.clear()
        mod._CONTEXT_SELECTION_CACHE.clear()
        t0 = time.time()
        mod._retrievers(cd)
        t1 = time.time()
        res = [dict(r, contexts=dict(candidate=mod._build_context(r['question'], cd, tok))) for r in rows]
        t2 = time.time()
        (d / f'contexts_{s}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        print(f'{s}: index {t1 - t0:.0f}s, contexts {t2 - t1:.0f}s ({(t2 - t1) / len(rows):.2f}s/q)', flush=True)


if __name__ == '__main__':
    main()
