"""Search arXiv through its public Atom API."""

import time
import xml.etree.ElementTree as ET

import requests

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
USER_AGENT = "Mozilla/5.0 (compatible; AgenticIsLawScraper/1.0)"
_last_call = 0.0


def _polite_get(params: dict, attempts: int = 6) -> str:
    """arXiv asks API clients to leave 3 seconds between calls; back off on 429/503/timeouts."""
    global _last_call
    for attempt in range(attempts):
        time.sleep(max(0.0, 3 - (time.time() - _last_call)))
        try:
            response = requests.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
            _last_call = time.time()
            if response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
                return response.text
        except (requests.ConnectionError, requests.Timeout):
            _last_call = time.time()
        if attempt < attempts - 1:
            time.sleep(15 * 2 ** attempt)  # 15s, 30s, 60s, 120s, 240s
    raise RuntimeError(f"arXiv API unavailable after {attempts} attempts")


def search(query: str, max_results: int = 25, sort_by: str = "relevance") -> list[dict]:
    """Return arXiv papers matching an arXiv API `search_query` (e.g. 'all:IFMIF')."""
    feed = ET.fromstring(_polite_get({
        "search_query": query, "max_results": max_results, "sortBy": sort_by, "sortOrder": "descending",
    }))
    papers = []
    for entry in feed.findall("a:entry", NS):
        abs_url = entry.findtext("a:id", "", NS).strip()
        arxiv_id = abs_url.rsplit("/abs/", 1)[-1]
        base_id = arxiv_id.rsplit("v", 1)[0] if arxiv_id[-1].isdigit() and "v" in arxiv_id else arxiv_id
        papers.append({
            "source": f"https://arxiv.org/abs/{base_id}",
            "title": " ".join(entry.findtext("a:title", "", NS).split()),
            "abstract": " ".join(entry.findtext("a:summary", "", NS).split()),
            "authors": ", ".join(a.findtext("a:name", "", NS) for a in entry.findall("a:author", NS)),
            "published": entry.findtext("a:published", "", NS)[:10],
        })
    return papers
