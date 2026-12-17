"""Scrape academic papers (arXiv links, direct PDFs or HTML pages) into text + figures."""

import re
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import pymupdf as fitz
import requests
from bs4 import BeautifulSoup

USER_AGENT = "Mozilla/5.0 (compatible; AgenticIsLawScraper/1.0)"
MIN_FIGURE_SIZE = 150  # px; skips logos, icons and equation snippets


@dataclass
class Figure:
    image: bytes  # PNG bytes
    page: int | None = None
    caption: str = ""


@dataclass
class Paper:
    source: str
    url: str
    title: str = ""
    text: str = ""
    figures: list[Figure] = field(default_factory=list)


HOST_INTERVAL = 2.0  # seconds between requests to the same site (downloads run in parallel threads)
_host_locks: dict[str, threading.Lock] = {}
_host_last: dict[str, float] = {}
_registry_lock = threading.Lock()


def polite_get(url: str, timeout: float = 30) -> requests.Response:
    """GET with per-host politeness: one request at a time per site, at least HOST_INTERVAL apart."""
    host = urlparse(url).netloc.lower()
    with _registry_lock:
        lock = _host_locks.setdefault(host, threading.Lock())
    with lock:
        wait = HOST_INTERVAL - (time.time() - _host_last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        try:
            return requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        finally:
            _host_last[host] = time.time()


def _get(url: str, timeout: float = 30) -> requests.Response:
    response = polite_get(url, timeout)
    response.raise_for_status()
    return response


def _resolve_url(source: str) -> str:
    """Accept arXiv IDs / abs links and turn them into PDF links; pass anything else through."""
    source = source.strip()
    if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", source):
        return f"https://arxiv.org/pdf/{source}"
    match = re.match(r"https?://arxiv\.org/abs/(.+)", source)
    if match:
        return f"https://arxiv.org/pdf/{match.group(1)}"
    if not source.startswith(("http://", "https://")):
        return f"https://{source}"
    return source


def _to_png(doc: fitz.Document, xref: int) -> bytes | None:
    pix = fitz.Pixmap(doc, xref)
    if pix.width < MIN_FIGURE_SIZE or pix.height < MIN_FIGURE_SIZE:
        return None
    if pix.n - pix.alpha >= 4:  # CMYK -> RGB
        pix = fitz.Pixmap(fitz.csRGB, pix)
    return pix.tobytes("png")


def _arxiv_title(url: str) -> str:
    match = re.search(r"arxiv\.org/(?:abs|pdf)/([^?#]+?)(?:\.pdf)?$", url)
    if not match:
        return ""
    try:
        feed = _get(f"https://export.arxiv.org/api/query?id_list={match.group(1)}").text
        titles = re.findall(r"<title>(.*?)</title>", feed, re.DOTALL)
        return " ".join(titles[1].split()) if len(titles) > 1 else ""  # titles[0] is the feed's own title
    except Exception:
        return ""


def _largest_text(page: fitz.Page) -> str:
    """Guess a paper's title as the largest-font text near the top of the first page."""
    spans = [
        span
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        if abs(line["dir"][1]) < 0.01  # horizontal text only (skips e.g. arXiv's rotated side stamp)
        for span in line["spans"]
        if span["text"].strip() and span["bbox"][1] < page.rect.height / 2
    ]
    if not spans:
        return ""
    biggest = max(span["size"] for span in spans)
    return " ".join(s["text"].strip() for s in spans if abs(s["size"] - biggest) < 0.5)


def _parse_pdf(paper: Paper, data: bytes, figures: bool = True) -> None:
    with fitz.open(stream=data, filetype="pdf") as doc:
        paper.title = (paper.title or _arxiv_title(paper.url) or (doc.metadata or {}).get("title", "")
                       or (_largest_text(doc[0]) if len(doc) else ""))
        pages = []
        seen = set()
        for page_number, page in enumerate(doc, 1):
            pages.append(page.get_text())
            for xref, *_ in (page.get_images(full=True) if figures else []):
                if xref in seen:
                    continue
                seen.add(xref)
                png = _to_png(doc, xref)
                if png:
                    paper.figures.append(Figure(image=png, page=page_number))
        paper.text = "\n".join(pages)
    if not paper.title:
        paper.title = paper.text.strip().split("\n", 1)[0][:200]


def _parse_html(paper: Paper, html: str, figures: bool = True) -> None:
    soup = BeautifulSoup(html, "html.parser")
    paper.title = paper.title or (soup.title.get_text(strip=True) if soup.title else "")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.body or soup
    paper.text = body.get_text("\n", strip=True)

    for img in (body.find_all("img") if figures else []):
        src = img.get("src")
        if not src or src.startswith("data:"):
            continue
        caption_tag = img.find_parent("figure")
        caption = ""
        if caption_tag and caption_tag.find("figcaption"):
            caption = caption_tag.find("figcaption").get_text(" ", strip=True)
        try:
            data = _get(urljoin(paper.url, src)).content
            with fitz.open(stream=data) as image_doc:  # normalise any image format to PNG
                pix = image_doc[0].get_pixmap()
            if pix.width < MIN_FIGURE_SIZE or pix.height < MIN_FIGURE_SIZE:
                continue
            paper.figures.append(Figure(image=pix.tobytes("png"), caption=caption))
        except Exception:
            continue


def scrape_paper(source: str, title: str = "", figures: bool = True) -> Paper:
    """Download one paper into memory and extract its title, full text and (optionally) raster figures.

    Nothing is written to disk: the downloaded bytes are discarded once parsed. Pass figures=False
    when figures will not be converted: image extraction is slow and the riskiest step on odd PDFs.
    """
    paper = Paper(source=source, url=_resolve_url(source), title=title)
    response = _get(paper.url)
    paper.url = response.url
    content_type = response.headers.get("Content-Type", "")
    if "pdf" in content_type or response.content[:5] == b"%PDF-":
        _parse_pdf(paper, response.content, figures)
    else:
        _parse_html(paper, response.text, figures)
    return paper
