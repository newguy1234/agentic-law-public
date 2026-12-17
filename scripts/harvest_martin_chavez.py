#!/usr/bin/env python3
"""Harvest public OA work linked to Javier Martín-Chávez / Seville IMUS XAI circle.

Martín-Chávez is NOT on the official IEEE CIS QA committee (Granada/PolyU/UNISA).
His public work is Seville IMUS XAI/OR: DiCEx (directional counterfactuals) with
Carrizosa & Molero-Río. We harvest:
  - DiCEx repo docs (MIT, public) as primary authored material
  - OpenAlex OA PDFs from the Carrizosa/Molero circle (topical XAI/OR/trees)
"""
from __future__ import annotations

import json
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HITS = ROOT / "data" / "candidates" / "martin_chavez" / "openalex_hits.json"
OUT = ROOT / "data" / "candidates" / "martin_chavez" / "pdfs"
DOCS_OUT = ROOT / "data" / "candidates" / "martin_chavez" / "corpus_md"
OUT.mkdir(parents=True, exist_ok=True)
DOCS_OUT.mkdir(parents=True, exist_ok=True)

CTX = ssl._create_unverified_context()
UA = {"User-Agent": "Mozilla/5.0 agentic-law research harvester"}


def fetch_bytes(url: str, timeout: int = 90) -> tuple[bool, bytes | str]:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
            data = r.read()
        return True, data
    except Exception as e:
        return False, str(e)


def slug(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (title or "paper")[:60]).strip("_")


def candidate_urls(h: dict) -> list[str]:
    urls: list[str] = []
    for key in ("pdf", "oa_url"):
        v = (h.get(key) or "").strip()
        if v:
            urls.append(v)
    for u in h.get("urls") or []:
        if u and u not in urls:
            urls.append(u)
    # Prefer arxiv / idus / springer content pdf over sciencedirect paywall stubs
    def rank(u: str) -> int:
        lu = u.lower()
        if "arxiv.org/pdf" in lu:
            return 0
        if "idus.us.es" in lu and "download" in lu:
            return 1
        if "link.springer.com/content/pdf" in lu:
            return 2
        if "arxiv.org" in lu:
            return 3
        if "researchgate" in lu:
            return 9
        if "sciencedirect" in lu:
            return 8
        return 5

    return sorted(set(urls), key=rank)


def harvest_openalex() -> tuple[list, list]:
    hits = json.loads(HITS.read_text(encoding="utf-8"))
    for p in OUT.iterdir():
        if p.is_file() and p.suffix.lower() == ".pdf" and p.read_bytes()[:4] != b"%PDF":
            p.unlink(missing_ok=True)

    saved, failed = [], []
    for i, h in enumerate(hits):
        urls = candidate_urls(h)
        if not urls:
            continue
        dest = OUT / f"{h.get('year', 'na')}_{slug(h.get('title'))}.pdf"
        if dest.exists() and dest.stat().st_size > 1000 and dest.read_bytes()[:4] == b"%PDF":
            saved.append({"file": dest.name, "title": h.get("title"), "url": "cached"})
            continue
        ok_any = False
        last_err = ""
        for url in urls:
            ok, data = fetch_bytes(url)
            if ok and isinstance(data, bytes) and data[:4] == b"%PDF":
                dest.write_bytes(data)
                print(f"[{i+1}/{len(hits)}] OK {dest.name} ({len(data)}) <- {url[:80]}")
                saved.append({"file": dest.name, "title": h.get("title"), "url": url})
                ok_any = True
                break
            last_err = data if isinstance(data, str) else f"not-pdf len={len(data)}"
            print(f"[{i+1}/{len(hits)}] miss {url[:70]} :: {last_err}")
        if not ok_any:
            failed.append({"title": h.get("title"), "urls": urls, "err": last_err})
            dest.unlink(missing_ok=True)
        time.sleep(0.3)
    return saved, failed


def materialize_dicex_docs() -> list[dict]:
    """Copy DiCEx public docs into a markdown corpus (MIT-licensed author work)."""
    src = ROOT / "data" / "candidates" / "martin_chavez" / "dicex-main"
    items = []
    files = [
        ("README.md", "DiCEx README — Directional Counterfactual Explanations"),
        ("docs/index.md", "DiCEx documentation overview"),
        ("docs/quick-start.md", "DiCEx quick start"),
        ("docs/reproducing.md", "DiCEx reproducing the paper"),
        ("docs/citation.md", "DiCEx citation"),
        ("docs/api/index.md", "DiCEx API index"),
        ("docs/api/explainer.md", "DiCEx Dicex explainer API"),
        ("docs/api/optimizer.md", "DiCEx optimizer API (vMF-VNS)"),
        ("docs/api/perturbations.md", "DiCEx perturbation models"),
        ("docs/api/analytical.md", "DiCEx analytical solutions"),
        ("CITATION.cff", "DiCEx CITATION — Carrizosa, Martín-Chávez, Molero-Río"),
        ("experiments/README.md", "DiCEx experiments README"),
    ]
    for rel, title in files:
        p = src / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        # Strip badge HTML noise from README
        if rel == "README.md":
            text = re.sub(r"<p[\s\S]*?</p>\s*", "", text, count=1)
        out = DOCS_OUT / (slug(title) + ".md")
        header = (
            f"# {title}\n\n"
            f"Source: https://github.com/javiermartinch/dicex (MIT)\n"
            f"Authors: Emilio Carrizosa, Javier Martín-Chávez, Cristina Molero-Río "
            f"(Universidad de Sevilla / IMUS)\n"
            f"Canonical file: {rel}\n\n---\n\n"
        )
        out.write_text(header + text, encoding="utf-8")
        items.append(
            {
                "title": title,
                "path": str(out.relative_to(ROOT)),
                "url": f"https://github.com/javiermartinch/dicex/blob/main/{rel}",
                "kind": "dicex_doc",
            }
        )
        print("doc", out.name, len(text))
    return items


def main():
    saved, failed = harvest_openalex()
    docs = materialize_dicex_docs()
    report = {
        "saved": saved,
        "failed": failed,
        "n_saved": len(saved),
        "n_failed": len(failed),
        "dicex_docs": docs,
        "note": (
            "Martín-Chávez is not on the official IEEE CIS Domain-Specific QA committee. "
            "Public authored material used: DiCEx (github.com/javiermartinch/dicex) + "
            "OA PDFs from Seville coauthor circle (Carrizosa/Molero) on XAI/OR/trees. "
            "DiCEx PDF preprint remains ResearchGate-gated (403)."
        ),
    }
    (ROOT / "data/candidates/martin_chavez/download_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("SAVED", len(saved), "FAILED", len(failed), "DOCS", len(docs))


if __name__ == "__main__":
    main()
