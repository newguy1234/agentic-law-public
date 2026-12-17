from scraper.websites import SiteResult, scrape_site, scrape_websites


def __getattr__(name):
    # Lazy imports so the lightweight website scraper works without the heavy ML dependencies.
    if name == "vectorise_papers":
        from scraper.pipeline import vectorise_papers
        return vectorise_papers
    if name == "PaperDB":
        from scraper.db import PaperDB
        return PaperDB
    if name == "scrape_paper":
        from scraper.papers import scrape_paper
        return scrape_paper
    raise AttributeError(name)


__all__ = ["SiteResult", "scrape_site", "scrape_websites", "vectorise_papers", "PaperDB", "scrape_paper"]
