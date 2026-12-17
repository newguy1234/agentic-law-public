"""Training set for a reader adapter (retrieval-augmented fine-tuning, Zhang et al. 2024, RAFT).

Each example is the exact request the package sends to the model for a question (system prompt with its routing,
user message with the package's own retrieved context) and the dataset's reference answer as the target. Contexts
are built on CPU by the package's `_build_context`; no generation happens here.

Sources: QASA answerable questions (corpus data/benchmarks/qasa/pdfs) and SciDQA questions whose paper is in
data/eval_corpus/scidqa. Every paper used by a local dev question (spiqaB60, scidqa60) is excluded, so the dev sets
stay unseen at paper level.

    python optimizer/lora/build_trainset.py [package_dir] [--limit N]
Writes results/lora/train_raw.jsonl (appends; finished ids are skipped on restart).
"""
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/lora/train_raw.jsonl'
PKG = ROOT / 'dist/submission_v143_v135_titleroute_candidate'
REBUTTAL = re.compile(r'\b(we will|we have (added|updated|revised)|revis(ed|ion)|camera[- ]ready|thank|reviewer|rebuttal|'
                      r'new version|updated (the )?(paper|manuscript)|please (see|refer))\b', re.I)
WORD = re.compile(r'[a-z0-9]{4,}')


def ask(title, question):
    q = question.strip()
    return f"In the paper '{title.strip()}', {q[0].lower() + q[1:]}"


def qasa_rows():
    dev = {r['id'].split('_')[1] for r in json.loads((E / 'dev_spiqaB60.json').read_text(encoding='utf-8'))}
    have = {f.stem for f in (ROOT / 'data/benchmarks/qasa/pdfs').iterdir()}
    data = json.loads((ROOT / 'data/benchmarks/qasa/testset_answerable_1554_v1.1.json').read_text(encoding='utf-8'))
    for key, v in data.items():
        a = (v.get('composition') or '').strip()
        if v.get('arxiv_id') in dev or v.get('arxiv_id') not in have or not 5 <= len(a.split()) <= 200:
            continue
        yield dict(id=f'qasa_{key}', source='qasa', paper=v['arxiv_id'], question=ask(v['title'], v['question']), answer=a)


def scidqa_rows():
    rows = [json.loads(line) for line in open(ROOT / 'data/benchmarks/scidqa/test.jsonl', encoding='utf-8')]
    by_id = {r['id']: r for r in rows}
    dev = {by_id[int(r['id'].split('_')[1])]['pid'] for r in json.loads((E / 'dev_scidqa60.json').read_text(encoding='utf-8'))}
    titles = {}
    for f in (ROOT / 'data/eval_corpus/scidqa').iterdir():
        m = re.search(r'^#\s+(.+)$', f.read_text(encoding='utf-8', errors='replace')[:2000], re.M)
        if m:
            titles[f.stem] = m.group(1).strip()
    for r in rows:
        a = re.sub(r'^\s*A\d*\s*[:.]\s*', '', r['ans']).strip()
        if r['pid'] in dev or r['pid'] not in titles or not 5 <= len(a.split()) <= 200 or REBUTTAL.search(a):
            continue
        yield dict(id=f"scidqa_{r['id']}", source='scidqa', paper=r['pid'], question=ask(titles[r['pid']], r['que']), answer=a)


def support(answer, context):
    """Share of the answer's content words (4+ letters or digits) that occur in the context."""
    words = set(WORD.findall(answer.lower()))
    ctx = set(WORD.findall(context.lower()))
    return round(len(words & ctx) / len(words), 3) if words else 0.0


def main():
    argv = sys.argv[1:]
    limit = None
    if '--limit' in argv:
        i = argv.index('--limit')
        limit = int(argv[i + 1])
        del argv[i:i + 2]
    args = argv
    pkg = Path(args[0]).resolve() if args else PKG
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # contexts are always built on CPU on this machine
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(pkg))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    mod = importlib.import_module('main')
    seen = []

    def record(tokenizer, model, messages, max_new_tokens):  # the request the package would send
        seen.append(messages)
        return 'x'
    mod._generate_plain = record
    mod.SCIARITH_CHECK = False
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)['id'] for line in open(OUT, encoding='utf-8')} if OUT.exists() else set()
    jobs = (('data/benchmarks/qasa/pdfs', list(qasa_rows())), ('data/eval_corpus/scidqa', list(scidqa_rows())))
    print('questions:', {c: len(r) for c, r in jobs}, '| already done:', len(done), flush=True)
    with open(OUT, 'a', encoding='utf-8') as out:
        for corpus, rows in jobs:
            rows = [r for r in rows if r['id'] not in done][:limit]
            if not rows:
                continue
            cd = str((ROOT / corpus).resolve())
            mod._cache.clear()
            mod._CONTEXT_SELECTION_CACHE.clear()
            t0 = time.time()
            mod._retrievers(cd)
            print(f'{corpus}: indexed in {time.time() - t0:.0f}s, {len(rows)} questions', flush=True)
            t0 = time.time()
            for i, r in enumerate(rows, 1):
                try:
                    context = mod._build_context(r['question'], cd, tok)
                    seen.clear()
                    mod._lean_answer(r['question'], context, tok, None)
                    messages = seen[0]
                except Exception as e:
                    print(f"  skipped {r['id']}: {e!r}", flush=True)
                    continue
                r.update(messages=messages, support=support(r['answer'], context),
                         prompt_tokens=len(tok(tok.apply_chat_template(
                             messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids))
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
                out.flush()
                if i % 25 == 0:
                    print(f'  {i}/{len(rows)} {(time.time() - t0) / i:.1f}s/q', flush=True)
    print('BUILD_DONE', flush=True)


if __name__ == '__main__':
    main()
