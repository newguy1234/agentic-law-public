"""Index Javier Martín-Chávez / Seville IMUS public XAI material into a candidate PaperDB.

Clones v107 papers.db, adds DiCEx docs + harvested OA PDFs from the Carrizosa/Molero circle.
Does NOT touch dist/SUBMIT_THIS_v106* or the live submission/papers.db used by the winning ZIP.

    python optimizer/index_martin_chavez.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(ROOT / "submission"))

MC = ROOT / "data" / "candidates" / "martin_chavez"
TARGET = MC / "papers_martin_chavez.db"
BASE_CANDIDATES = [
    ROOT / "dist" / "submission_v107_robust_candidate" / "papers.db",
    ROOT / "dist" / "SUBMIT_THIS_v106" / "papers.db",
    ROOT / "submission" / "papers.db",
]


def _base_db() -> Path:
    for p in BASE_CANDIDATES:
        if p.exists():
            return p
    raise SystemExit("No base papers.db found")


def _add_text_doc(db, title: str, url: str, text: str, topic: str, tags: list[str]):
    from paperdb import chunk_text

    existing = db.conn.execute(
        "SELECT id FROM papers WHERE source=? OR url=? OR title=?", (url, url, title)
    ).fetchone()
    if existing:
        return existing[0], "skipped"
    chunks = []
    for text_chunk in chunk_text(text, size=1000, overlap=200):
        chunks.append(
            dict(
                kind="text",
                text=text_chunk,
                position=len(chunks),
                page=None,
                embed_text=title + "\n" + text_chunk,
                ctags=tags,
            )
        )
    if not chunks:
        return None, "empty"
    pid = db.add_paper(url, url, title, chunks, topic=topic)
    return pid, "indexed"


def _add_pdf(db, title: str, url: str, pdf: Path, topic: str, tags: list[str]):
    import fitz
    from paperdb import chunk_text

    existing = db.conn.execute(
        "SELECT id FROM papers WHERE source=? OR url=? OR title=?", (url, url, title)
    ).fetchone()
    if existing:
        return existing[0], "skipped", 0
    chunks = []
    with fitz.open(pdf) as document:
        for page_number, page in enumerate(document, 1):
            for text in chunk_text(page.get_text(), size=1000, overlap=200):
                chunks.append(
                    dict(
                        kind="text",
                        text=text,
                        position=len(chunks),
                        page=page_number,
                        embed_text=title + "\n" + text,
                        ctags=tags,
                    )
                )
    if not chunks:
        return None, "empty", 0
    pid = db.add_paper(url, url, title, chunks, topic=topic)
    return pid, "indexed", len(chunks)


def main():
    import torch
    from paperdb import PaperDB

    torch.set_num_threads(2)
    report_path = MC / "download_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    base = _base_db()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        staging = TARGET.with_suffix(".building.db")
        with closing(sqlite3.connect(base.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(staging)) as destination:
                source.backup(destination)
        staging.replace(TARGET)
        print("cloned base", base, "->", TARGET)

    db = PaperDB(TARGET, device="cpu")
    indexed = []

    # DiCEx authored docs (Martín-Chávez primary public work)
    for doc in report.get("dicex_docs") or []:
        path = ROOT / doc["path"]
        text = path.read_text(encoding="utf-8")
        pid, status = _add_text_doc(
            db,
            doc["title"],
            doc["url"],
            text,
            topic="xai-dicex-martin-chavez",
            tags=[
                "provenance:dicex-public-docs",
                "author:martin-chavez",
                "domain:explainable-ai",
                "institution:universidad-de-sevilla",
            ],
        )
        indexed.append(dict(kind="dicex_doc", title=doc["title"], paper_id=pid, status=status))
        print(status, "doc", doc["title"], pid, flush=True)

    # OA PDFs from Seville coauthor circle
    for row in report.get("saved") or []:
        pdf = MC / "pdfs" / row["file"]
        if not pdf.exists() or pdf.read_bytes()[:4] != b"%PDF":
            continue
        title = row.get("title") or pdf.stem
        url = row.get("url") or f"file://{pdf.name}"
        if url == "cached":
            # recover original url from openalex hits by filename year_slug
            url = f"https://openalex.org/local/{pdf.name}"
        pid, status, n = _add_pdf(
            db,
            title,
            url if url.startswith("http") else f"https://github.com/javiermartinch/dicex#related/{pdf.name}",
            pdf,
            topic="xai-or-seville-circle",
            tags=[
                "provenance:openalex-oa",
                "circle:carrizosa-molero-martin-chavez",
                "domain:explainable-ai",
                "institution:universidad-de-sevilla",
            ],
        )
        indexed.append(
            dict(
                kind="oa_pdf",
                title=title,
                paper_id=pid,
                status=status,
                chunks=n,
                pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest() if pdf.exists() else None,
            )
        )
        print(status, "pdf", title[:70], pid, n, flush=True)

    summary = dict(
        database=str(TARGET),
        base_database=str(base),
        indexed=indexed,
        n_indexed=sum(1 for r in indexed if r.get("status") == "indexed"),
        n_skipped=sum(1 for r in indexed if r.get("status") == "skipped"),
        total_papers=db.conn.execute("SELECT count(*) FROM papers").fetchone()[0],
        total_chunks=db.conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
        production_enabled=False,
        note=(
            "Candidate corpus only. Martín-Chávez DiCEx docs + Seville XAI OA PDFs. "
            "Winning v106 ZIP untouched. Promote only after paired eval."
        ),
    )
    db.conn.close()
    (MC / "candidate_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "indexed"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
