"""v138 = v135 + display-only exponents: search and ranking stay on PyMuPDF's plain text, and the final context gets its
raised exponents back ("1018 n/m2/s" -> "10^18 n/m^2/s"). See exponent_display.py for the matching rule.

The table is built by worker processes running beside indexing and has its own deadline, so a slow or failed build only
means plain text, as in v135.

    python optimizer/make_v138.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODULE = '''"""Display-only exponents (v138). Worker processes compare PyMuPDF's plain words with the exponent-preserving words of
each PDF page; a word in the final context is rewritten only between the same two neighbouring words as on such a page.
Importable without torch. Every failure leaves the context as it is.
"""
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKER_SECONDS = 600.0
_KEEP = re.compile(r"(?:\\b10\\^-?[1-9]\\d*|[A-Za-z\u03bc\u03c3]\\^(?:-[1-9]|[2-9]))")


def triples(plain: str, math: str):
    """((previous word, plain word, next word), exponent word) for each one-for-one exponent change on a page."""
    a, b = plain.split(), math.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "replace" or i2 - i1 != j2 - j1:
            continue
        for k in range(i2 - i1):
            i, x, y = i1 + k, a[i1 + k], b[j1 + k]
            if y.replace("^", "") == x and _KEEP.search(y) and 0 < i < len(a) - 1:
                yield (a[i - 1], x, a[i + 1]), y


def apply_table(text: str, table: dict) -> str:
    """Rewrite matching words in place, keeping all whitespace."""
    parts = re.split(r"(\\s+)", text)
    words = parts[::2]
    for i in range(1, len(words) - 1):
        y = table.get((words[i - 1], words[i], words[i + 1]))
        if y:
            parts[2 * i] = y
    return "".join(parts)


class Builder:
    """Table builder running beside indexing; `table()` never blocks and returns {} until all workers are done."""

    def __init__(self, corpus_dir: str, workers: int):
        self.table_, self.done = {}, False
        self.tmp = Path(tempfile.mkdtemp(prefix="exponents_"))
        pdfs = sorted(str(p) for p in Path(corpus_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
        self.jobs = []
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        for k in range(max(1, workers)):
            share = pdfs[k::max(1, workers)]
            if share:
                job, out = self.tmp / f"job{k}.json", self.tmp / f"out{k}.json"
                job.write_text(json.dumps(dict(files=share, out=str(out))), encoding="utf-8")
                self.jobs.append((subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(job)], env=env,
                                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), out))
        self.t0 = time.time()

    def wait(self, seconds: float) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline and any(p.poll() is None for p, _ in self.jobs):
            time.sleep(1.0)

    def table(self) -> dict:
        if self.done or any(p.poll() is None for p, _ in self.jobs):
            return self.table_
        self.done = True
        seen = {}
        for _, out in self.jobs:
            try:
                for key, y in json.loads(out.read_text(encoding="utf-8")):
                    seen.setdefault(tuple(key), set()).add(y)
            except Exception as e:
                print(f"[rag] exponent worker output skipped: {e!r}")
        self.table_ = {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}
        print(f"[rag] exponent table: {len(self.table_)} entries after {time.time() - self.t0:.0f}s")
        return self.table_


def _worker(job_path: str) -> None:
    import fitz
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sciarith.pdf_text import page_text
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    t0, rows = time.time(), set()
    for name in job["files"]:
        if time.time() - t0 > WORKER_SECONDS:
            break
        try:
            with fitz.open(name) as doc:
                for page in doc:
                    plain, math = page.get_text(), page_text(page, subscripts=False)[0]
                    if plain != math:
                        rows.update(triples(plain, math))
        except Exception:
            pass
    Path(job["out"]).write_text(json.dumps(sorted(rows)), encoding="utf-8")


if __name__ == "__main__":
    _worker(sys.argv[1])
'''

OLD_RETR = '''    if key not in _cache:
        knowledge = PaperDB(DEFAULT_DB_PATH, in_memory=True, device=DEVICE)
        corpus = _index_corpus(corpus_dir, knowledge.model)
'''
NEW_RETR = '''    if key not in _cache:
        builder = None
        if DISPLAY_EXPONENTS:
            try:
                from exponent_table import Builder
                builder = Builder(corpus_dir, min(4, cpu_budget()))
            except Exception as e:
                print(f"[rag] exponent table skipped: {e!r}")
        _cache[("exponents", corpus_dir)] = builder
        knowledge = PaperDB(DEFAULT_DB_PATH, in_memory=True, device=DEVICE)
        corpus = _index_corpus(corpus_dir, knowledge.model)
        if builder is not None:
            builder.wait(EXPONENT_WAIT_SECONDS)
'''
OLD_END = '''            print(f"[rag] context dedup skipped: {e!r}")
    return context


# ---- generation with tool calls'''
NEW_END = '''            print(f"[rag] context dedup skipped: {e!r}")
    builder = _cache.get(("exponents", corpus_dir))
    if builder is not None:
        try:  # raised exponents back in the text the model reads; retrieval above stays on plain text
            from exponent_table import apply_table
            context = apply_table(context, builder.table())
        except Exception as e:
            print(f"[rag] exponent display skipped: {e!r}")
    return context


# ---- generation with tool calls'''
OLD_FLAG = 'ROUTED_STOP = True'
NEW_FLAG = 'DISPLAY_EXPONENTS = True  # exponents restored in the final context only (v138)\nEXPONENT_WAIT_SECONDS = 120.0\nROUTED_STOP = True'
CHANGELOG = '''# v138 change log

v138 = v135 + display-only exponents (`exponent_table.py`, three small edits in `main.py`).

## 2026-11-02: v138

- Search and ranking stay on plain text. The final context gets raised exponents back ("1018" -> "10^18"), only between
  the same two neighbouring words as on the PDF page where the word carries an exponent.
- Worker processes build the table beside indexing, with their own 600 s deadline. If the table is late or fails, the
  context stays plain as in v135.

'''


def main():
    src, dst = ROOT / 'dist/submission_v135_v134_routedstop_candidate', ROOT / 'dist/submission_v138_v135_displayexp_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    (dst / 'exponent_table.py').write_text(MODULE, encoding='utf-8')
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_RETR) == 1 and m.count(OLD_END) == 1 and m.count(OLD_FLAG) == 1
    p.write_text(m.replace(OLD_RETR, NEW_RETR).replace(OLD_END, NEW_END).replace(OLD_FLAG, NEW_FLAG), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
