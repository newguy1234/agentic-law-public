"""Isolate the named-source change against V57 on fixed public examples."""
import ast
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/submission_identity_20261013'
PACKAGE = ROOT / 'data/candidates/v61_identity'
IDS = [1, 6, 11, 15, 22, 25]


def prepare():
    assert not PACKAGE.exists(), 'Refusing to replace an existing candidate'
    shutil.copytree(ROOT / 'dist/submission_v57_verified_20261013', PACKAGE, ignore=shutil.ignore_patterns('__pycache__'))
    source = (ROOT / 'submission/main.py').read_text(encoding='utf-8')
    replacements = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name in
                    ('_matched_sources', '_identity_restricted_hits', '_select_context_hits')}
    original = (PACKAGE / 'main.py').read_text(encoding='utf-8')
    lines = original.splitlines(keepends=True)
    nodes = [n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name in replacements]
    assert len(nodes) == 3
    for node in sorted(nodes, key=lambda n:n.lineno, reverse=True):
        lines[node.lineno-1:node.end_lineno] = [replacements[node.name]+'\n']
    text = ''.join(lines)
    assert 'IDENTITY_MATCH = False' in text
    text = text.replace('IDENTITY_MATCH = False', 'IDENTITY_MATCH = True', 1)
    compile(text, 'main.py', 'exec')
    (PACKAGE / 'main.py').write_text(text, encoding='utf-8')
    shutil.copy2(ROOT / 'submission/source_identity.py', PACKAGE / 'source_identity.py')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prepare()
    # Release our experiment model while the embedding/reranking models use GPU.
    body = json.dumps(dict(model='olmo-3.1:32b-instruct', keep_alive=0)).encode()
    req = urllib.request.Request('http://127.0.0.1:11435/api/generate', data=body,
                                 headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        json.load(response)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(PACKAGE))
    mod = importlib.import_module('main')
    original_read = mod._read_file
    count = 0
    started = time.monotonic()

    def traced_read(path):
        nonlocal count
        result = original_read(path)
        count += 1
        if count % 10 == 0:
            print(f'Parsed {count} files, elapsed {time.monotonic()-started:.0f}s', flush=True)
        return result

    mod._read_file = traced_read
    corpus_dir = str(ROOT / 'data/sample_corpus/pdfs')
    rows = json.loads((ROOT / 'data/qa/challenge_samples.json').read_text(encoding='utf-8'))
    records = []
    for row in rows:
        if row['id'] not in IDS:
            continue
        contexts = {}
        for identity, variant in ((False, 'baseline'), (True, 'candidate')):
            mod.IDENTITY_MATCH = identity
            contexts[variant] = mod._build_context(row['question'], corpus_dir, tokenizer)
        corpus, knowledge = mod._retrievers(corpus_dir)
        named = sorted(mod._matched_sources(row['question'], corpus, knowledge))
        record = dict(id=f"sample_{row['id']:02d}", question=row['question'], reference=row['answer'],
                      domain=row['domain'], contexts=contexts, named=named,
                      changed=contexts['baseline'] != contexts['candidate'])
        records.append(record)
        (OUT / 'contexts.json').write_text(json.dumps(records, indent=1), encoding='utf-8')
        print(f"CONTEXT {record['id']}: named={len(named)}, changed={record['changed']}", flush=True)
    print(f'FINISHED contexts in {time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
