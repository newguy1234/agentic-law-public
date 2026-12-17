"""Corpus file reading (PDF, text, HTML, DOCX), importable without torch so it can run in worker processes.

The functions are v114's `_pdf_title`, `_pdf_tables` and `_read_file` from main.py, unchanged except that main.py's
flags arrive as `opts`. `parse_parallel` reads many files in separate Python processes started with
subprocess (`python corpus_files.py job.json`): no fork after CUDA is live, and no re-import of the caller's
__main__ as multiprocessing's spawn would do. Any failure leaves the file to the caller's sequential parse.
"""
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from segment import paragraphs_from_text  # noqa: E402

DEFAULT_OPTS = {"extract_tables": True, "gate_tables": False, "figure_passages": True, "figure_passage_plots": True,
                "figure_colormap": False, "colormap_seconds": 40.0, "figure_data": False, "math_text": True}

_JUNK_TITLE = re.compile(r"^(untitled|microsoft word|document\d*|slide \d+|\S+\.(docx?|pdf|tex))", re.IGNORECASE)


def _pdf_title(doc, fallback: str) -> str:
    """Metadata title if it looks real, else the lines set in the largest font in the top half of page 1."""
    meta = ((doc.metadata or {}).get("title") or "").strip()
    if len(meta) > 8 and not _JUNK_TITLE.match(meta):
        return meta
    try:
        page = doc[0]
        lines = [line for b in page.get_text("dict")["blocks"] for line in b.get("lines", [])
                 if abs(line["dir"][1]) < 0.01 and line["bbox"][1] < page.rect.height / 2
                 and any(s["text"].strip() for s in line["spans"])]
        if lines:
            size = max(s["size"] for line in lines for s in line["spans"] if s["text"].strip())
            # Small capitals set each word's initial in the largest font and the rest smaller ("R" + "EVEL"):
            # keep the whole line, or the title collapses to initials.
            parts = ["".join(s["text"] for s in line["spans"]).strip() for line in lines
                     if any(s["text"].strip() and abs(s["size"] - size) < 0.5 for s in line["spans"])]
            title = " ".join(" ".join(parts).split())
            if 8 < len(title) < 300:
                return title
    except Exception:
        pass
    return meta or fallback


def _pdf_tables(doc, max_tables: int = 60, gate_tables: bool = False) -> list[str]:
    """Tables as Markdown (values such as flow rates or dimensions are often only in tables)."""
    tables = []
    cue = re.compile(r"\b(table|tab\.)\s*[IVX\d]", re.IGNORECASE)
    prev = ""
    for page_no, page in enumerate(doc, 1):
        text = page.get_text()
        mentions = bool(cue.search(text) or cue.search(prev[-1500:]))
        prev = text
        if gate_tables and not mentions:
            continue
        try:
            for t_no, table in enumerate(page.find_tables().tables, 1):
                # to_markdown() wraps italic runs in "_" (e.g. "1_._69_ Â±_ 0_._18") and joins cell lines with <br>
                md = table.to_markdown().strip().replace("<br>", " ").replace("_", "")
                if md.count("|") >= 6:
                    tables.append(f"Table {t_no} on page {page_no}:\n{md}")
                if len(tables) >= max_tables:
                    return tables
        except Exception:
            continue
    return tables


def _pages_text(doc, math_text: bool) -> list[str]:
    """Each page's text; with math_text, raised exponents are kept as ^x ("10^18 n/m^2/s" instead of PyMuPDF's
    "1018 n/m2/s", sciarith.pdf_text), so a value read from the paper has its real magnitude. A page that fails falls
    back to plain text."""
    if not math_text:
        return [page.get_text() for page in doc]
    from sciarith.pdf_text import page_text
    out = []
    for page in doc:
        try:
            out.append(page_text(page, subscripts=False)[0])
        except Exception:
            out.append(page.get_text())
    return out


def read_file(path: Path, opts: dict = DEFAULT_OPTS) -> tuple[str, list[tuple[str, str]], list[str]]:
    """Return (title, [(section, paragraph)], tables) for a corpus file; ('', [], []) if unsupported."""
    from paperdb import chunk_text
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            # Keep the full extracted text in overlapping windows. On the same QASA subset, these windows
            # recovered substantially more annotated evidence than the layout-block paragraph splitter.
            pages_text = _pages_text(doc, opts.get("math_text", False))
            text = "\n".join(pages_text)
            text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
            text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)
            paras = [("body", piece) for piece in chunk_text(text)]
            tables = _pdf_tables(doc, gate_tables=opts["gate_tables"]) if opts["extract_tables"] else []
            if opts["figure_passages"]:
                # One passage per figure from the document itself (caption, text printed in the figure,
                # sentences citing it); model-free, about 0.1 s per PDF.
                try:
                    from figure_index import document_figure_passages
                    tables += document_figure_passages(doc, pages_text=pages_text,
                                                       plot_data=opts["figure_passage_plots"],
                                                       math_text=opts.get("math_text", False))
                except Exception as e:
                    print(f"[rag] figure passages skipped for {path.name}: {e!r}")
            if opts["figure_colormap"]:
                # Raster colour maps (dose/flux/damage maps): read the colour bar with the bundled label OCR and map the
                # pixels to values; model-free apart from a 6 MB CRNN, fail-safe, time-capped per document.
                try:
                    from figure_colormap import colormap_passages
                    tables += colormap_passages(doc, seconds=opts["colormap_seconds"])
                except Exception as e:
                    print(f"[rag] colour maps skipped for {path.name}: {e!r}")
            if opts["figure_data"]:
                # Line plots drawn as vector graphics become short text tables (sampled series and crossings),
                # so a text-only model can answer questions read off figures. PyMuPDF only; ~0.5 s per document.
                try:
                    from figure_data import document_figures
                    tables += document_figures(doc)
                except Exception as e:
                    print(f"[rag] figure data skipped for {path.name}: {e!r}")
            return _pdf_title(doc, path.stem), paras, tables
    if suffix in {".txt", ".md", ".rst", ".tex", ".csv", ".json", ".jsonl"}:
        raw = path.read_text(encoding="utf-8", errors="replace")
        head = re.match(r"\s*(?:#+\s*|\\title\{)([^\n{}]{8,300})", raw)  # "# Title" or \title{...}
        return (head.group(1).strip() if head else path.stem), paragraphs_from_text(raw), []
    if suffix in {".html", ".htm", ".xml"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
        title = soup.title.get_text(strip=True) if soup.title else path.stem
        return title, paragraphs_from_text(soup.get_text("\n", strip=True)), []
    if suffix == ".docx":
        import docx
        document = docx.Document(path)
        tables = ["\n".join(" | ".join(c.text.strip() for c in row.cells) for row in t.rows) for t in document.tables]
        return path.stem, paragraphs_from_text("\n".join(p.text for p in document.paragraphs)), tables
    return "", [], []


def read_file_safe(path, opts=DEFAULT_OPTS):
    try:
        return path, read_file(path, opts), None
    except Exception as e:  # reported by the parent
        return path, None, repr(e)


def cpu_budget() -> int:
    """CPUs this process may use: affinity mask and a cgroup v2 quota (containers often report the host's count)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def _shares(files, workers):
    """Files split over workers by size, largest first onto the least loaded worker."""
    sized = sorted(files, key=lambda p: -(p.stat().st_size if p.exists() else 0))
    loads, shares = [0] * workers, [[] for _ in range(workers)]
    for path in sized:
        k = loads.index(min(loads))
        shares[k].append(path)
        loads[k] += path.stat().st_size if path.exists() else 0
    return [s for s in shares if s]


def parse_parallel(files, opts, workers: int, timeout: float = 900.0) -> dict:
    """{path: (result, error)} for the files the worker processes finished; files missing from the result are left
    to the caller. Never raises."""
    out = {}
    if workers <= 1 or len(files) < 2:
        return out
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="corpus_parse_"))
    procs = []
    try:
        for k, share in enumerate(_shares(files, workers)):
            job, result = tmp / f"job{k}.json", tmp / f"out{k}.pkl"
            job.write_text(json.dumps({"files": [str(p) for p in share], "opts": opts, "out": str(result)}),
                           encoding="utf-8")
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            procs.append((subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(job)], env=env,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), result))
        deadline = t0 + timeout
        for proc, result in procs:
            try:
                _, err = proc.communicate(timeout=max(1.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                print("[rag] a parse worker timed out; its unfinished files are parsed sequentially")
                err = b""
            if err:
                tail = err.decode("utf-8", "replace").strip().splitlines()[-3:]
                if tail:
                    print("[rag] parse worker: " + " | ".join(tail))
            try:
                with open(result, "rb") as f:
                    for path, res, error in pickle.load(f):
                        out[Path(path)] = (res, error)
            except Exception:
                pass
    except Exception as e:
        print(f"[rag] parallel parsing unavailable ({e!r}); parsing sequentially")
    finally:
        for proc, _ in procs:
            if proc.poll() is None:
                proc.kill()
        for p in tmp.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp.rmdir()
        except OSError:
            pass
    print(f"[rag] parsed {len(out)}/{len(files)} files in {len(procs)} worker processes in {time.time() - t0:.0f}s")
    return out


def _worker(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    opts = {**DEFAULT_OPTS, **job["opts"]}
    results = []
    for name in job["files"]:
        path, res, err = read_file_safe(Path(name), opts)
        results.append((str(path), res, err))
        # write after every file: a worker killed at the timeout still returns what it finished
        tmp = job["out"] + ".part"
        with open(tmp, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, job["out"])


if __name__ == "__main__":
    _worker(sys.argv[1])
