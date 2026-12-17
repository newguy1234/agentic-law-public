"""Display-only exponents (v138). Worker processes compare PyMuPDF's plain words with the exponent-preserving words of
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
_KEEP = re.compile(r"(?:\b10\^-?[1-9]\d*|[A-Za-zμσ]\^(?:-[1-9]|[2-9]))")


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
    parts = re.split(r"(\s+)", text)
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
