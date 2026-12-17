"""Find legally open-access full texts through OpenAlex (publisher OA, repositories, author preprints).

Covers venues arXiv's API does not (JACoW accelerator proceedings, EUROfusion, IOP, MDPI, Frontiers,
Springer/Elsevier open-archive or repository copies, ...). Only open-access locations are used;
paywalled papers without an OA copy are skipped.
"""

import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

API = "https://api.openalex.org/works"
USER_AGENT = "Mozilla/5.0 (compatible; AgenticIsLawScraper/1.0)"
FIELDS = "id,doi,title,publication_year,authorships,abstract_inverted_index,best_oa_location,locations,primary_location"
_last_call = 0.0


def _get(url, **kwargs):
    global _last_call
    time.sleep(max(0.0, 0.2 - (time.time() - _last_call)))  # stay well inside OpenAlex's rate limits
    for attempt in range(5):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60, **kwargs)
            _last_call = time.time()
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
                return r
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"OpenAlex unavailable for {url}")


def _abstract(inverted: dict | None) -> str:
    if not inverted:
        return ""
    words = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
    return " ".join(word for _, word in words)


def _candidate_urls(work: dict) -> list[str]:
    """Open-access PDF links first, then OA landing pages (resolved to a PDF later)."""
    locations = [work.get("best_oa_location")] + list(work.get("locations") or [])
    pdfs, pages = [], []
    for loc in locations:
        if not loc or not loc.get("is_oa"):
            continue
        if loc.get("pdf_url"):
            pdfs.append(loc["pdf_url"])
        if loc.get("landing_page_url"):
            pages.append(loc["landing_page_url"])
    return list(dict.fromkeys(pdfs + pages))


def search(query: str, max_results: int = 25, title_only: bool = False) -> list[dict]:
    """Open-access works matching `query`, newest-relevant first (OpenAlex relevance ranking)."""
    params = {"per-page": min(max_results, 200), "select": FIELDS,
              "filter": "is_oa:true" + (f",title.search:{query}" if title_only else "")}
    if not title_only:
        params["search"] = query
    works = _get(API, params=params).json().get("results", [])
    out = []
    for w in works:
        urls = _candidate_urls(w)
        if not urls or not w.get("title"):
            continue
        out.append({
            "source": w["id"],  # stable OpenAlex id, used to de-duplicate
            "fetch_urls": urls,
            "title": " ".join(w["title"].split()),
            "abstract": _abstract(w.get("abstract_inverted_index")),
            "authors": ", ".join(a["author"]["display_name"] for a in (w.get("authorships") or [])[:20]),
            "published": str(w.get("publication_year") or ""),
            "doi": w.get("doi") or "",
        })
    return out


def resolve_pdf(url: str) -> str:
    """Turn an OA landing page into its PDF link (citation_pdf_url meta tag, or a .pdf link)."""
    if re.search(r"\.pdf($|\?)|/pdf(/|\?|$)", url, re.IGNORECASE):
        return url  # already a PDF link: no extra request
    from scraper.papers import polite_get
    r = polite_get(url, timeout=60)
    r.raise_for_status()
    if r.content[:5] == b"%PDF-" or "pdf" in r.headers.get("Content-Type", ""):
        return r.url
    soup = BeautifulSoup(r.text, "html.parser")
    meta = soup.find("meta", attrs={"name": "citation_pdf_url"})
    if meta and meta.get("content"):
        return urljoin(r.url, meta["content"])
    host = urlparse(r.url).netloc
    for a in soup.find_all("a", href=True):
        href = urljoin(r.url, a["href"])
        if re.search(r"\.pdf($|\?)", href, re.IGNORECASE) and urlparse(href).netloc.endswith(host.split(".", 1)[-1]):
            return href
    return url  # fall back to the page itself (HTML full text)
