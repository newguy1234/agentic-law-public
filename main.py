from scraper import vectorise_papers
from scraper.tools import search_figures, search_papers


if __name__ == '__main__':
    # arXiv IDs, arXiv abs/pdf links, direct PDF links or paper HTML pages all work
    papers = [
        "https://arxiv.org/abs/1706.03762",  # Attention Is All You Need
    ]
    vectorise_papers(papers)

    # The same tools the MCP server / Ollama model call
    print(search_papers("How does multi-head attention work?"))
    print(search_figures("transformer architecture"))
