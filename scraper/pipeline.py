"""Scrape papers, convert their figures to Mermaid, and store everything in the vector DB."""

import os

from scraper.db import DEFAULT_DB_PATH, PaperDB, chunk_text
from scraper.papers import scrape_paper
from submission.tagging import Tagger

_taggers: dict[int, Tagger] = {}

MIN_FULL_TEXT_CHARS = 2000  # anything shorter is a scanned/withdrawn paper or a landing page, not full text


def _claude_client():
    """A Claude client for figure -> Mermaid conversion, or None when no API key is configured."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    import anthropic
    return anthropic.Anthropic()


def fetch_paper(source: str, title: str = "", fetch_urls=None, figures: bool = False):
    """Download and parse one paper in memory (thread-safe: no DB access). Raises if no full text."""
    # OpenAlex results carry several open-access locations: try each until one yields real full text.
    candidates = fetch_urls or [source]
    paper, errors = None, []
    for url in candidates:
        try:
            if "openalex.org" in source:
                from scraper.openalex import resolve_pdf
                url = resolve_pdf(url)
            attempt = scrape_paper(url, title=title, figures=figures)
            if len(attempt.text.strip()) >= MIN_FULL_TEXT_CHARS:
                paper = attempt
                break
            errors.append(f"{url}: only {len(attempt.text.strip())} chars")
        except Exception as e:
            errors.append(f"{url}: {e}")
    if paper is None:
        raise ValueError("no usable full text (" + "; ".join(errors)[:300] + ")")
    return paper


def ingest_paper(db: PaperDB, source: str, client=None, max_figures: int = 10, prefetched=None, **meta) -> bool:
    """Download one paper (in memory only), vectorise it into `db`, then drop the download.

    `meta` may hold title, abstract, authors, published, topic. `prefetched` is a paper already
    downloaded by fetch_paper (e.g. in a worker thread). Returns True if the paper was added.
    """
    title = meta.pop("title", "")
    meta.pop("doi", None)
    fetch_urls = meta.pop("fetch_urls", None)
    paper = prefetched or fetch_paper(source, title, fetch_urls, figures=client is not None)
    chunks = []
    if meta.get("abstract"):
        chunks.append({"kind": "text", "position": -1, "text": f"Abstract: {meta['abstract']}"})
    chunks += [{"kind": "text", "position": n, "text": t} for n, t in enumerate(chunk_text(paper.text))]

    if client:
        import anthropic
        from scraper.figures import image_to_mermaid
        for n, figure in enumerate(paper.figures[:max_figures]):
            try:
                result = image_to_mermaid(client, figure.image, figure.caption)
            except anthropic.APIError as e:
                print(f"    figure {n}: Claude API error: {e}")
                continue
            if not result or not (result["description"] or result["mermaid"]):
                continue
            text = result["description"]
            if result["mermaid"]:
                text += f"\n```mermaid\n{result['mermaid']}\n```"
            chunks.append({"kind": "figure", "position": n, "page": figure.page, "caption": figure.caption,
                           "mermaid": result["mermaid"], "text": text})

    n_text = sum(c["kind"] == "text" for c in chunks)
    n_fig = len(chunks) - n_text
    print(f"    {paper.title[:70]!r}: {n_text} text chunks, {n_fig}/{len(paper.figures)} figures converted")
    paper_id = db.add_paper(source, paper.url, paper.title, chunks, **meta)
    if id(db) not in _taggers:
        _taggers[id(db)] = Tagger(db)
    tags = _taggers[id(db)].tag_paper(paper_id)  # saved to the DB together with the paper
    print(f"    tags: {', '.join(tags)}")
    del paper  # the downloaded PDF/HTML only ever lived in memory; release it now
    return True


def vectorise_papers(sources: list[str], db_path: str = DEFAULT_DB_PATH, convert_figures: bool = True) -> PaperDB:
    """Scrape each paper in `sources` and save text chunks + figure Mermaid to the DB."""
    db = PaperDB(db_path)
    client = _claude_client() if convert_figures else None
    for i, source in enumerate(sources, 1):
        print(f"\n[{i}/{len(sources)}] {source}")
        if db.has_paper(source):
            print("    already in the database, skipping")
            continue
        try:
            ingest_paper(db, source, client)
        except Exception as e:
            print(f"    failed: {e}")
    print(f"\nDatabase: {db.stats()}")
    return db
