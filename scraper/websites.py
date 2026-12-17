"""Scrape a list of websites and print a summary of each in the terminal."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

USER_AGENT = "Mozilla/5.0 (compatible; AgenticIsLawScraper/1.0)"


@dataclass
class SiteResult:
    name: str
    url: str
    status: int | None = None
    title: str = ""
    description: str = ""
    error: str = ""


class _MetaParser(HTMLParser):
    """Pulls the <title> and meta description out of an HTML page."""

    def __init__(self):
        super().__init__()
        self.title = ""
        self.description = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "title":
            self._in_title = True
        elif tag == "meta" and (attrs.get("name") or "").lower() == "description":
            self.description = (attrs.get("content") or "").strip()

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data


def to_url(name: str) -> str:
    """Turn a website name like 'bbc' or 'gov.uk' into a full URL."""
    name = name.strip()
    if name.startswith(("http://", "https://")):
        return name
    if "." not in name:
        name += ".com"
    return f"https://{name}"


def scrape_site(name: str, timeout: float = 10) -> SiteResult:
    """Fetch one website and extract its title and description."""
    result = SiteResult(name=name, url=to_url(name))
    try:
        request = Request(result.url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=timeout) as response:
            result.status = response.status
            result.url = response.url
            charset = response.headers.get_content_charset() or "utf-8"
            html = response.read().decode(charset, errors="replace")
        parser = _MetaParser()
        parser.feed(html)
        result.title = " ".join(parser.title.split())
        result.description = parser.description
    except HTTPError as e:
        result.status = e.code
        result.error = e.reason
    except (URLError, TimeoutError, OSError) as e:
        result.error = str(getattr(e, "reason", e))
    return result


def print_results(results: list[SiteResult]) -> None:
    """Print scrape results to the terminal."""
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] {r.name}")
        print(f"    URL:         {r.url}")
        print(f"    Status:      {r.status if r.status is not None else '-'}")
        if r.error:
            print(f"    Error:       {r.error}")
        if r.title:
            print(f"    Title:       {r.title}")
        if r.description:
            print(f"    Description: {r.description}")
    ok = sum(1 for r in results if not r.error)
    print(f"\n{ok}/{len(results)} websites scraped successfully.")


def scrape_websites(names: list[str], timeout: float = 10, verbose: bool = True) -> list[SiteResult]:
    """Scrape every website in `names` in parallel, print the results, and return them."""
    with ThreadPoolExecutor(max_workers=min(8, len(names) or 1)) as pool:
        results = list(pool.map(lambda n: scrape_site(n, timeout), names))
    if verbose:
        print_results(results)
    return results
