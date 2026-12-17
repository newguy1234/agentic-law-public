"""Citation graph among the documents of one corpus index, and its communities (clusters labelled by citation).

Every indexed paper keeps its reference section as passages tagged section:references. A paper A cites paper B of the
same corpus when B's title (normalised, at least five words) appears in A's references with a rapidfuzz partial
ratio >= 90. Communities come from Louvain modularity on the undirected graph (networkx, available on the server);
each community is labelled by the most distinctive title words of its members. Isolated papers (no citation link to
any other corpus paper) are reported separately: distractor documents tend to be isolated.

    python optimizer/citation_graph.py --index results/hh/index_hh_train.sqlite --out results/hh/citations_hh_train.json
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sqlite3
import zlib

import networkx as nx
from rapidfuzz import fuzz

_W = re.compile(r'[a-z0-9]+')
_STOP = set('a an the of in on for to and with by from via using towards toward its their is are as at into based study analysis approach method methods'.split())


def norm(text):
    return ' '.join(_W.findall((text or '').lower()))


def build(index_path, min_words=5, threshold=90):
    con = sqlite3.connect(index_path)
    papers = {pid: (source, title) for pid, source, title in con.execute('SELECT id, source, title FROM papers')}
    # PDF passages are indexed with section 'body', so reference lists are found by content: passages in the back
    # half of a paper that are dense in citation markers (years, 'et al.', [n], doi, journal words).
    rows = {}
    for pid, pos, blob, tags in con.execute("SELECT paper_id, position, text_z, ctags FROM chunks WHERE kind='text'"):
        if blob:
            rows.setdefault(pid, []).append((pos or 0, zlib.decompress(blob).decode('utf-8', errors='replace'), tags or ''))
    marker = re.compile(r'\bet al\.|\[\d{1,3}\]|\b(?:19|20)\d{2}[a-z]?\b|\bdoi\b|arxiv|proceedings|journal|conference|vol\.|pp\.', re.I)
    refs = {}
    for pid, chunks in rows.items():
        chunks.sort()
        cut = len(chunks) // 2
        for i, (pos, text, tags) in enumerate(chunks):
            density = len(marker.findall(text)) / max(1, len(text.split()))
            if 'section:references' in tags or (i >= cut and density >= 0.06):
                refs.setdefault(pid, []).append(norm(text))
    titles = {pid: norm(t) for pid, (s, t) in papers.items()}
    usable = {pid: t for pid, t in titles.items() if len(t.split()) >= min_words}
    g = nx.Graph()
    g.add_nodes_from(papers)
    edges = []
    for citing, chunks in refs.items():
        blob = ' '.join(chunks)
        for cited, title in usable.items():
            if cited == citing:
                continue
            if title in blob or fuzz.partial_ratio(title, blob) >= threshold:
                edges.append((citing, cited))
                g.add_edge(citing, cited)
    communities = [c for c in nx.community.louvain_communities(g, seed=7) if len(c) > 1]
    doc_freq = Counter(w for t in titles.values() for w in set(t.split()))
    labelled = []
    for c in sorted(communities, key=len, reverse=True):
        counts = Counter(w for pid in c for w in set(titles[pid].split()) if w not in _STOP and len(w) > 2)
        score = {w: n * math.log(len(titles) / doc_freq[w]) for w, n in counts.items()}
        labelled.append(dict(size=len(c), label=[w for w, _ in sorted(score.items(), key=lambda kv: -kv[1])[:6]],
                             members=[papers[p][0] for p in sorted(c)]))
    isolated = [papers[p][0] for p in g.nodes if g.degree(p) == 0]
    adjacency = {papers[n][0]: sorted(papers[m][0] for m in g.neighbors(n)) for n in g.nodes if g.degree(n)}
    return dict(papers=len(papers), with_references=len(refs), edges=len(edges), communities=labelled,
                isolated=len(isolated), isolated_sources=isolated,
                source_community={src: i for i, c in enumerate(labelled) for src in c['members']}, adjacency=adjacency)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    report = build(args.index)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('papers', 'with_references', 'edges', 'isolated')}, indent=1))
    for c in report['communities'][:12]:
        print(f"  community of {c['size']:3d}: {', '.join(c['label'])}")
