"""Offline archive integrity and package checks, without loading the answer LLM."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import sqlite3
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    failures = []
    checks = {}
    with zipfile.ZipFile(args.zip) as archive:
        names = archive.namelist()
        checks['crc_error'] = archive.testzip()
        if checks['crc_error']:
            failures.append('ZIP CRC failure')
        if len(names) != len(set(names)):
            failures.append('Duplicate archive names')
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name:
                failures.append('Unsafe archive member: ' + name)
        for required in ('main.py', 'agent_tools.py', 'paperdb.py', 'reranker.py',
                         'system_prompt.txt', 'papers.db', 'retrieval_config.json'):
            if required not in names:
                failures.append('Missing required file: ' + required)
        checks['uncompressed_bytes'] = sum(i.file_size for i in archive.infolist())
        if checks['uncompressed_bytes'] >= 1_000_000_000:
            failures.append('Uncompressed package exceeds 1 GB')
        for model in ('embed_model', 'rerank_model'):
            if not any(n.startswith(model + '/') and n.endswith(('.safetensors', '.bin')) for n in names):
                failures.append('Missing local model weights: ' + model)
        mismatch = []
        for name in names:
            if name.endswith('/'):
                continue
            data = archive.read(name)
            local = args.folder / name
            if not local.is_file() or hashlib.sha256(data).hexdigest() != sha256(local):
                mismatch.append(name)
            if name.endswith('.py'):
                compile(data, name, 'exec')
        checks['folder_mismatches'] = mismatch
        if mismatch:
            failures.append('Extracted folder differs from ZIP')
        tree = ast.parse(archive.read('main.py'))
        entry = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'answer'), None)
        checks['entrypoint_arguments'] = [a.arg for a in entry.args.args] if entry else []
        if checks['entrypoint_arguments'] != ['question', 'corpus_dir', 'model_id']:
            failures.append('Incorrect answer entrypoint')
        checks['python_files'] = sum(n.endswith('.py') for n in names)
        checks['file_count'] = len(names)
    db = (args.folder / 'papers.db').resolve()
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as conn:
        checks['database_quick_check'] = [r[0] for r in conn.execute('PRAGMA quick_check')]
        checks['paper_count'] = conn.execute('SELECT count(*) FROM papers').fetchone()[0]
        checks['chunk_count'] = conn.execute('SELECT count(*) FROM chunks').fetchone()[0]
        if checks['database_quick_check'] != ['ok']:
            failures.append('SQLite quick check failed')
    report = dict(zip=str(args.zip.resolve()), sha256=sha256(args.zip),
                  zip_bytes=args.zip.stat().st_size, checks=checks,
                  failures=failures, passed=not failures,
                  limitation='Artifact checks only; does not establish hidden-test quality or inference runtime.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
