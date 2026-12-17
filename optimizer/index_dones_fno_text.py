"""Index the OpenReview FNO/DONES control paper from its extracted text.

The PDF host returns a browser check to this machine. The extract is the CC BY 4.0
workshop paper text already retrieved from https://openreview.net/pdf?id=FL6ePnpBhB.
"""
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "submission"))

EXTRACT = ROOT / "data/candidates/dones_ai/dones_fno_control_extract.txt"
TITLE = "Applications of Fourier Neural Operators in the IFMIF-DONES Accelerator"
URL = "https://openreview.net/pdf?id=FL6ePnpBhB"


def prose(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("|") or set(stripped) <= set("-|: "):
            continue
        lines.append(stripped)
    text = " ".join(lines)
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    import torch
    from paperdb import PaperDB, chunk_text

    torch.set_num_threads(2)
    raw = EXTRACT.read_text(encoding="utf-8")
    if "fourier neural" not in raw.casefold() or "ifmif-dones" not in raw.casefold():
        raise RuntimeError("Extract does not contain the expected paper identity")
    body = prose(raw)
    db = PaperDB(ROOT / "data/candidates/papers_v59_breadth.db", device="cpu")
    existing = db.conn.execute(
        "SELECT id FROM papers WHERE source=? OR url=? OR title=?", (URL, URL, TITLE)
    ).fetchone()
    if existing:
        print("already_indexed", existing[0], flush=True)
        return
    chunks = []
    for text in chunk_text(body, size=1000, overlap=200):
        chunks.append(dict(
            kind="text", text=text, position=len(chunks), page=None,
            embed_text=TITLE + "\n" + text,
            ctags=["provenance:openreview-text", "domain:ai-dones", "license:cc-by-4.0"],
        ))
    if len(chunks) < 5:
        raise RuntimeError(f"Extraction too short: {len(chunks)} chunks")
    pid = db.add_paper(URL, URL, TITLE, chunks, topic="ai-dones")
    print("indexed", pid, len(chunks), flush=True)
    with sqlite3.connect(ROOT / "submission/papers.db") as destination:
        db.conn.backup(destination)
    print("Working database synchronized:", db.conn.execute("SELECT count(*) FROM papers").fetchone()[0], flush=True)


if __name__ == "__main__":
    main()
