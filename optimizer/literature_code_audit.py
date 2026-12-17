"""Build a local, source-linked evidence packet for reviewing this RAG codebase against papers.

This is a retrieval aid for a human/assistant audit, not an automatic claim that a paper's
method is implemented or that transferring it will improve the competition score.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_FILES = [
    "submission/main.py",
    "submission/paperdb.py",
    "submission/reranker.py",
    "submission/terms.py",
    "submission/tagging.py",
    "submission/segment.py",
    "submission/system_prompt.txt",
]

STOP = {
    "about", "after", "against", "also", "among", "and", "are", "based", "between",
    "both", "can", "does", "from", "have", "into", "more", "most", "only", "our",
    "over", "paper", "papers", "question", "rag", "retrieval", "should", "that", "their",
    "them", "there", "these", "this", "through", "using", "what", "when", "where",
    "which", "with", "within",
}


def terms(text: str) -> list[str]:
    return list(dict.fromkeys(t for t in re.findall(r"[a-z][a-z0-9-]{2,}", text.casefold()) if t not in STOP))


def load_code(path: Path, query_terms: list[str], cap: int) -> list[tuple[int, int, str, int]]:
    """Return high-matching Python functions/classes as (score, start, name, source)."""
    source = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix != ".py":
        return [(1, 1, path.name, 1, source[:12000])]
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.splitlines()
    blocks = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = node.lineno
        end = getattr(node, "end_lineno", start)
        body = "\n".join(lines[start - 1:end])
        lowered = body.casefold()
        score = sum(3 if term in node.name.casefold() else 0 for term in query_terms)
        score += sum(1 for term in query_terms if term in lowered)
        if score:
            blocks.append((score, start, node.name, end, body))
    blocks.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    selected = []
    used = set()
    for score, start, name, end, body in blocks:
        if any(line in used for line in range(start, end + 1)):
            continue
        numbered = "\n".join(f"{number:5}: {lines[number-1]}" for number in range(start, end + 1))
        if len(numbered) > 7000:
            numbered = numbered[:7000] + "\n... [excerpt capped]"
        selected.append((start, end, f"{path.as_posix()}::{name}", score, numbered))
        used.update(range(start, end + 1))
        if len(selected) >= cap:
            break
    return selected


def build_packet(query: str, files: list[Path], collection: str | None, per_view: int,
                 code_blocks: int) -> str:
    from paper_atlas.store import PaperStore

    store = PaperStore()
    views = [
        ("Core findings", query),
        ("Benefits / gains", f"{query} benefits improvements gains performance"),
        ("Limitations / costs", f"{query} limitations costs failures overhead tradeoffs"),
        ("Mixed / conflicting evidence", f"{query} mixed conflicting inconsistent negative results"),
    ]
    papers = {}
    view_membership: dict[str, list[str]] = {}
    for label, search in views:
        for paper in store.search_local(search, collection_id=collection, limit=per_view):
            papers.setdefault(paper.id, paper)
            view_membership.setdefault(paper.id, []).append(label)

    query_terms = terms(query)
    rendered = [
        f"# Literature-to-code audit packet\n\nResearch question: {query}\n",
        "This packet contains locally saved metadata/abstracts and source excerpts. It does not prove that a method transfers or improves the score. Verify claims against full text and keep benchmark evidence separate from literature evidence.\n",
        "## Code excerpts\n",
    ]
    excerpt_count = 0
    for path in files:
        try:
            excerpts = load_code(path, query_terms, code_blocks)
        except OSError as exc:
            rendered.append(f"- Could not read `{path}`: {exc}\n")
            continue
        if path.suffix == ".py":
            for start, end, name, score, body in excerpts:
                excerpt_count += 1
                rendered.append(f"### `{name}` (lines {start}-{end}; lexical match {score})\n```python\n{body}\n```\n")
        elif excerpts:
            for _, start, name, score, body in excerpts:
                excerpt_count += 1
                rendered.append(f"### `{path.name}` (text excerpt)\n```text\n{body}\n```\n")
    if not excerpt_count:
        rendered.append("No code excerpt matched the query terms. Inspect the selected files directly before concluding a feature is absent.\n")

    rendered.append("## Retrieved papers by evidence view\n")
    for label, _ in views:
        rendered.append(f"### {label}\n")
        matches = [(pid, paper) for pid, paper in papers.items() if label in view_membership.get(pid, [])]
        if not matches:
            rendered.append("No records matched this view in the local library.\n")
            continue
        for pid, paper in matches:
            url = paper.url or paper.open_access_url or (f"https://doi.org/{paper.doi}" if paper.doi else "")
            rendered.append(f"#### {paper.title} ({paper.year or 'year unknown'}) — `{pid}`\n")
            rendered.append(f"Views: {', '.join(view_membership[pid])}. Source: {url or 'URL unavailable'}.\n\n")
            rendered.append(f"{paper.abstract[:2600] or '[No abstract saved]'}\n\n")

    rendered.append("## Audit checklist for the analyst\n")
    rendered.extend([
        "- For each proposed idea, record the paper's exact method, task, baseline, metric, and result; mark abstract-only evidence.",
        "- Link the idea to concrete code locations above and classify implementation as present, partial, absent, or not comparable.",
        "- Look for contrary results and stated costs in the separate limitations/mixed views; distinguish conflicting outcomes from different settings.",
        "- Convert only compatible claims into an ablation. State the expected failure mode and a metric that could falsify the hypothesis.",
        "- Keep local proxy scores, evidence recall, external competition scores, and paper-reported results in separate columns.",
    ])
    rendered.append("")
    return "\n".join(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Method or weakness to investigate")
    parser.add_argument("--file", action="append", dest="files", help="Code file to inspect; repeatable")
    parser.add_argument("--collection", help="Restrict literature search to a saved Paper Atlas collection")
    parser.add_argument("--per-view", type=int, default=5, help="Maximum papers per evidence view")
    parser.add_argument("--code-blocks", type=int, default=5, help="Top matching functions/classes per file")
    parser.add_argument("--out", type=Path, help="Write Markdown packet to this path (otherwise stdout)")
    args = parser.parse_args()
    files = [((ROOT / name).resolve() if not Path(name).is_absolute() else Path(name))
             for name in (args.files or DEFAULT_FILES)]
    packet = build_packet(args.query, files, args.collection, max(1, args.per_view), max(1, args.code_blocks))
    if args.out:
        target = args.out if args.out.is_absolute() else ROOT / args.out
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(packet, encoding="utf-8")
        print(target)
    else:
        print(packet)


if __name__ == "__main__":
    main()
