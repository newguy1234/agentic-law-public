"""v87 = v85 + speed changes that leave answers unchanged:
  1. corpus PDFs parsed in parallel worker processes (fork; sequential fallback);
  2. prompt-lookup decoding (LLMA / prompt lookup: draft tokens copied from the context, verified in one pass;
     identical to greedy decoding up to floating-point ties), with use_cache=True and a plain-greedy fallback.
Optional: --gate-tables runs find_tables() only on pages that mention a table (or follow one).
"""
import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PARALLEL = '''

def _read_file_safe(path):
    try:
        return path, _read_file(path), None
    except Exception as e:  # reported by the parent
        return path, None, repr(e)


def _parse_all(files):
    """Parse corpus files in parallel worker processes (PyMuPDF work is CPU-bound and per file); falls back to
    sequential parsing if a pool cannot be started."""
    workers = min(PARSE_WORKERS, len(files), max(1, (os.cpu_count() or 2) - 1))
    if workers > 1:
        try:
            import multiprocessing as mp
            ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None
            if ctx is not None:
                pool = ctx.Pool(workers)
                try:  # a stuck worker must never hang the run: give up after 15 min and parse sequentially
                    out = pool.map_async(_read_file_safe, files, chunksize=1).get(timeout=900)
                    pool.close()
                    return {p: (r, err) for p, r, err in out}
                finally:
                    pool.terminate()
        except Exception as e:
            print(f"[rag] parallel parsing unavailable ({e!r}); parsing sequentially")
    return {p: (r, err) for p, r, err in map(_read_file_safe, files)}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='dist/submission_v85_notes_protected_candidate')
    ap.add_argument('--name', default='v87_fast')
    ap.add_argument('--gate-tables', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--lookup', type=int, default=10, help='prompt_lookup_num_tokens; 0 disables')
    args = ap.parse_args()
    src, dst = ROOT / args.src, ROOT / f'dist/submission_{args.name}_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')

    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    assert anchor in s
    s = s.replace(anchor, anchor + f'\nPARSE_WORKERS = {args.workers}  # corpus PDFs parsed in parallel processes'
                  f'\nPROMPT_LOOKUP = {args.lookup}  # prompt-lookup decoding draft length (0 = plain greedy)'
                  f'\nGATE_TABLES = {args.gate_tables!r}  # find_tables() only on pages that mention a table')

    # 1. parallel parsing
    old = ('    for path in files:\n'
           '        try:\n'
           '            title, paras, tables = _read_file(path)\n'
           '        except Exception as e:\n'
           '            print(f"[rag] skipping {path.name}: {e}")\n'
           '            continue\n')
    new = ('    parsed = _parse_all(files)\n'
           '    for path in files:\n'
           '        result, err = parsed.get(path, (None, "not parsed"))\n'
           '        if result is None:\n'
           '            print(f"[rag] skipping {path.name}: {err}")\n'
           '            continue\n'
           '        title, paras, tables = result\n')
    assert s.count(old) == 1, 'index loop'
    s = s.replace(old, new)
    s = s.replace('\n\ndef _index_corpus(', PARALLEL + '\n\ndef _index_corpus(', 1)

    # 2. prompt-lookup decoding in the scored one-call path
    old = ('    with torch.no_grad():\n'
           '        output = model.generate(\n'
           '            **inputs, max_new_tokens=max_new_tokens, do_sample=False,\n'
           '            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,\n'
           '        )\n'
           '    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()\n'
           '\n\ndef _lean_user(')
    new = ('    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,\n'
           '                  pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)\n'
           '    with torch.no_grad():\n'
           '        output = None\n'
           '        if PROMPT_LOOKUP:\n'
           '            try:  # draft tokens copied from the context, verified in one forward pass (lossless)\n'
           '                output = model.generate(**inputs, prompt_lookup_num_tokens=PROMPT_LOOKUP, **kwargs)\n'
           '            except Exception as e:\n'
           '                print(f"[answer] prompt lookup unavailable ({e!r}); plain greedy decoding")\n'
           '        if output is None:\n'
           '            output = model.generate(**inputs, **kwargs)\n'
           '    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()\n'
           '\n\ndef _lean_user(')
    assert s.count(old) == 1, 'generate_plain'
    s = s.replace(old, new)

    # 3. optional table gating
    if args.gate_tables:
        old = '    for page_no, page in enumerate(doc, 1):\n        try:\n            for t_no, table in enumerate(page.find_tables().tables, 1):'
        new = ('    cue = re.compile(r"\\b(table|tab\\.)\\s*[IVX\\d]", re.IGNORECASE)\n'
               '    prev = ""\n'
               '    for page_no, page in enumerate(doc, 1):\n'
               '        text = page.get_text()\n'
               '        mentions = bool(cue.search(text) or cue.search(prev[-1500:]))\n'
               '        prev = text\n'
               '        if GATE_TABLES and not mentions:\n'
               '            continue\n'
               '        try:\n'
               '            for t_no, table in enumerate(page.find_tables().tables, 1):')
        assert s.count(old) == 1, 'pdf_tables'
        s = s.replace(old, new)
    # 4. query expansion re-stitched whole documents for every acronym sense check (2.3 of 3.1 s per question on CPU):
    #    keep each document's lowercased text once (same result, no repeated _stitch)
    at = dst / 'agent_tools.py'
    a = at.read_text(encoding='utf-8-sig')
    old = ('            if doc_id:\n'
           '                text = " ".join(self._load_doc_lines(doc_id)).lower()\n'
           '                score += sum(1 for w in context_words if w in text)\n'
           '                self._doc_lines_cache.pop(doc_id, None)\n')
    new = ('            if doc_id:\n'
           '                cache = self.__dict__.setdefault("_sense_text_cache", {})\n'
           '                text = cache.get(doc_id)\n'
           '                if text is None:\n'
           '                    text = cache[doc_id] = " ".join(self._load_doc_lines(doc_id)).lower()\n'
           '                    self._doc_lines_cache.pop(doc_id, None)\n'
           '                score += sum(1 for w in context_words if w in text)\n')
    assert a.count(old) == 1, 'sense_fit'
    at.write_text(a.replace(old, new), encoding='utf-8')
    # 5. term mining (~60 s of regex over every paper) in the same kind of fork pool; identical texts and order
    tp = dst / 'terms.py'
    t = tp.read_text(encoding='utf-8-sig')
    old = ('    stored = 0\n'
           '    for (paper_id,) in db.conn.execute("SELECT id FROM papers").fetchall():\n'
           '        if paper_id in done:\n'
           '            continue\n'
           '        rows = db.conn.execute("SELECT text_z FROM chunks WHERE paper_id = ? AND kind = \'text\' ORDER BY position",\n'
           '                               (paper_id,)).fetchall()\n'
           '        text = " ".join(zlib.decompress(r[0]).decode("utf-8") for r in rows)\n'
           '        counts = Counter(extract_relations(text))\n')
    new = ('    stored = 0\n'
           '    todo = []\n'
           '    for (paper_id,) in db.conn.execute("SELECT id FROM papers").fetchall():\n'
           '        if paper_id in done:\n'
           '            continue\n'
           '        rows = db.conn.execute("SELECT text_z FROM chunks WHERE paper_id = ? AND kind = \'text\' ORDER BY position",\n'
           '                               (paper_id,)).fetchall()\n'
           '        todo.append((paper_id, " ".join(zlib.decompress(r[0]).decode("utf-8") for r in rows)))\n'
           '    relations = None\n'
           '    if len(todo) > 8:\n'
           '        try:  # regex mining is CPU-bound and per paper: fork pool, sequential fallback\n'
           '            import multiprocessing as mp\n'
           '            import os\n'
           '            if "fork" in mp.get_all_start_methods():\n'
           '                pool = mp.get_context("fork").Pool(min(16, max(1, (os.cpu_count() or 2) - 1)))\n'
           '                try:\n'
           '                    relations = pool.map_async(extract_relations, [x for _, x in todo], chunksize=4).get(timeout=600)\n'
           '                    pool.close()\n'
           '                finally:\n'
           '                    pool.terminate()\n'
           '        except Exception as e:\n'
           '            print(f"[terms] parallel mining unavailable ({e!r}); mining sequentially")\n'
           '            relations = None\n'
           '    if relations is None:\n'
           '        relations = [extract_relations(x) for _, x in todo]\n'
           '    for (paper_id, _), found in zip(todo, relations):\n'
           '        counts = Counter(found)\n')
    assert t.count(old) == 1, 'mine_terms'
    tp.write_text(t.replace(old, new), encoding='utf-8')
    if 'import os' not in s.split('\nfrom transformers')[0]:
        s = 'import os\n' + s
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'py_compile', str(p)], check=True)
    z = dst.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(dst.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                zf.write(f, f.relative_to(dst).as_posix())
    pre = ROOT / f'results/preflight_{args.name}.json'
    subprocess.run([sys.executable, str(ROOT / 'optimizer/submission_preflight.py'), str(z), '--folder', str(dst), '--out', str(pre)],
                   cwd=ROOT, capture_output=True)
    print('built', dst, pre.read_text(encoding='utf-8')[:300] if pre.exists() else 'no preflight')


if __name__ == '__main__':
    main()
