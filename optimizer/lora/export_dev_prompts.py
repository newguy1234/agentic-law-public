"""Export the exact requests the package sends for the four local dev sets (stored contexts, no generation), so
the base model and the adapter can be compared on a rented GPU with the real bf16 model.

    python optimizer/lora/export_dev_prompts.py [package_dir] [ctx_folder] [out.jsonl]
Writes results/lora/dev_prompts.jsonl (or out.jsonl) (id, set, question, reference, messages, max_new_tokens).
"""
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'results/evaluator_v2_20261014'


def main():
    pkg = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'dist/submission_v143_v135_titleroute_candidate'
    ctx = sys.argv[2] if len(sys.argv) > 2 else 'ctx_v145'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(pkg))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    mod = importlib.import_module('main')
    seen = []

    def record(tokenizer, model, messages, max_new_tokens):
        seen.append((messages, max_new_tokens))
        return 'x'
    mod._generate_plain = record
    mod.SCIARITH_CHECK = False
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / 'results/lora/dev_prompts.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for s in ('samples25', 'dones', 'scidqa60', 'spiqaB60'):
            if not (E / ctx / f'contexts_{s}.json').exists():
                continue
            for it in json.loads((E / ctx / f'contexts_{s}.json').read_text(encoding='utf-8')):
                seen.clear()
                mod._lean_answer(it['question'], it['contexts']['candidate'], tok, None)
                messages, cap = seen[0]
                f.write(json.dumps(dict(id=it['id'], set=s, question=it['question'], reference=it['reference'],
                                        messages=messages, max_new_tokens=cap), ensure_ascii=False) + '\n')
                n += 1
    print('wrote', n, 'requests to', out)


if __name__ == '__main__':
    main()
