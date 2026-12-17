"""Connections in diagrams (flowcharts, block diagrams, schematics): which labelled parts are joined by lines/arrows.

Vector figures (the PDF holds the drawn paths and the label text): label boxes become nodes (a drawn rectangle with
text inside is one node; free-standing text lines are nodes too); every drawn line chain whose two ends touch two
different nodes is an edge; a small filled triangle at one end makes it directed. Output: "A -> B" lines, so a
text-only model can answer "what follows X" / "what feeds Y" questions.

    python optimizer/figure_graph.py <pdf> <page> [--fig N]
"""
import math
import re
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _labels(page, R):
    """Text lines inside the region as (text, Rect)."""
    out = []
    d = page.get_text('dict', clip=R)
    for b in d['blocks']:
        for ln in b.get('lines', []):
            t = ' '.join(''.join(s['text'] for s in ln['spans']).split())
            if len(t) >= 2 and re.search(r'[A-Za-z]', t):
                out.append([t, pymupdf.Rect(ln['bbox'])])
    return out


def _dist(p, r):
    dx = max(r.x0 - p.x, 0, p.x - r.x1)
    dy = max(r.y0 - p.y, 0, p.y - r.y1)
    return math.hypot(dx, dy)


def vector_graph(page, R, touch=6.0):
    """Nodes: drawn closed shapes (rectangles, rounded boxes) that contain text, plus remaining text lines.
    Connectors: all line/curve segments that are not node outlines, joined into networks where their ends meet;
    each network links the nodes its free ends touch (arrowheads mark targets; no arrowhead = source)."""
    labels = _labels(page, R)
    if len(labels) < 2:
        return []
    numeric = sum(1 for w in page.get_text('words', clip=R) if re.fullmatch(r'[-+−]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?%?', w[4]))
    if numeric >= 6:
        return []  # axis tick labels: a plot, whose legend frames would pose as diagram boxes
    # straight horizontal/vertical lines have zero-area rects, which never "intersect": inflate before testing
    grow = lambda r: pymupdf.Rect(r.x0 - 1, r.y0 - 1, r.x1 + 1, r.y1 + 1)
    drawings = [dr for dr in page.get_drawings() if grow(pymupdf.Rect(dr['rect'])).intersects(R)]
    centre = lambda r: r.tl + (r.br - r.tl) * 0.5
    # node shapes: a drawing whose bounding box contains whole label lines and is not huge
    nodes, used, outline_ids = [], set(), set()
    for k, dr in enumerate(drawings):
        box = pymupdf.Rect(dr['rect'])
        if box.width < 10 or box.height < 6 or box.get_area() > 0.25 * R.get_area():
            continue
        inside = [i for i, (t, r) in enumerate(labels) if i not in used and box.contains(centre(r))]
        if inside and (len(dr['items']) >= 3 or any(it[0] in ('re', 'qu') for it in dr['items'])):
            nodes.append((' '.join(labels[i][0] for i in sorted(inside, key=lambda i: (labels[i][1].y0, labels[i][1].x0))), box))
            used.update(inside)
            outline_ids.add(k)
    nodes = [(t, b) for t, b in nodes if len(t.split()) <= 12]  # long text = legend/panel frame, not a part
    boxed = {id(b) for _, b in nodes}  # nodes drawn as shapes (diagram boxes), not free text
    if len(boxed) < 3:
        return []  # not a box diagram (plots, photos): free text near lines gives false connections
    for i, (t, r) in enumerate(labels):
        if i not in used:
            nodes.append((t, r))
    # group frames (a box that encloses other node boxes, e.g. "Primary Engineering Responses") are not nodes
    nodes = [(t, b) for t, b in nodes
             if not any(o is not b and b.contains(o) and o.get_area() < b.get_area() * 0.8 for _, o in nodes)]
    if len(nodes) < 2:
        return []
    heads = [centre(pymupdf.Rect(dr['rect'])) for dr in drawings
             if dr.get('fill') is not None and pymupdf.Rect(dr['rect']).get_area() < 40 and 2 <= len(dr['items']) <= 4]
    # segments of connector drawings
    segs = []
    for k, dr in enumerate(drawings):
        if k in outline_ids or (dr.get('fill') is not None and pymupdf.Rect(dr['rect']).get_area() < 40):
            continue
        for it in dr['items']:
            if it[0] == 'l':
                segs.append((it[1], it[2]))
            elif it[0] == 'c':
                segs.append((it[1], it[4]))
    if not segs or len(segs) > 2500:
        return []  # CAD renderings carry thousands of strokes and no box diagram
    # union-find over segment endpoints that coincide (lines meeting at corners/branches); grid-bucketed
    parent = list(range(len(segs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    cell = 4.0
    grid = {}
    for i, (a, b) in enumerate(segs):
        for p in (a, b):
            grid.setdefault((int(p.x // cell), int(p.y // cell)), []).append((i, p))
    for (gx, gy), pts in grid.items():
        near = [q for dx in (-1, 0, 1) for dy in (-1, 0, 1) for q in grid.get((gx + dx, gy + dy), [])]
        for i, p in pts:
            for j, q in near:
                if i != j and abs(p.x - q.x) < 1.6 and abs(p.y - q.y) < 1.6:
                    parent[find(i)] = find(j)
    # a segment end lying on an axis-aligned segment's interior (T-junction) also joins
    axis = [(j, c, d) for j, (c, d) in enumerate(segs) if abs(c.x - d.x) < 1.2 or abs(c.y - d.y) < 1.2]
    for i, (a, b) in enumerate(segs):
        for p in (a, b):
            for j, c, d in axis:
                if i != j and min(c.x, d.x) - 1.2 <= p.x <= max(c.x, d.x) + 1.2 and \
                        min(c.y, d.y) - 1.2 <= p.y <= max(c.y, d.y) + 1.2:
                    parent[find(i)] = find(j)
    groups = {}
    for i in range(len(segs)):
        groups.setdefault(find(i), []).append(i)
    edges = set()
    for members in groups.values():
        pts = [p for i in members for p in segs[i]]
        touched = {}
        for p in pts:
            k = min(range(len(nodes)), key=lambda n: _dist(p, nodes[n][1]))
            if _dist(p, nodes[k][1]) <= touch:
                is_head = any(math.hypot(h.x - p.x, h.y - p.y) < 6 for h in heads)
                touched[k] = touched.get(k, False) or is_head
        touched = {k: h for k, h in touched.items() if id(nodes[k][1]) in boxed}  # box-to-box connections only
        if len(touched) < 2:
            continue
        srcs = [k for k, h in touched.items() if not h]
        dsts = [k for k, h in touched.items() if h]
        if srcs and dsts:
            for s in srcs:
                for t in dsts:
                    edges.add((nodes[s][0], '->', nodes[t][0]))
        else:
            ks = sorted(touched)
            for a in range(len(ks)):
                for b in range(a + 1, len(ks)):
                    A, B = sorted((nodes[ks[a]][0], nodes[ks[b]][0]))
                    edges.add((A, '--', B))
    edges = sorted(e for e in edges if e[0] != e[2])
    return edges if len(edges) >= 3 else []


def _vector_graph_v1(page, R, touch=7.0):
    labels = _labels(page, R)
    if len(labels) < 2:
        return []
    drawings = [dr for dr in page.get_drawings() if pymupdf.Rect(dr['rect']).intersects(R)]
    # nodes: rectangles containing text (merge their labels), else single text lines
    nodes = []
    used = set()
    for dr in drawings:
        for it in dr['items']:
            if it[0] == 're':
                box = pymupdf.Rect(it[1])
                if box.width < 8 or box.height < 6 or box.get_area() > 0.5 * R.get_area():
                    continue
                inside = [i for i, (t, r) in enumerate(labels) if box.contains(r.tl + (r.br - r.tl) * 0.5)]
                if inside:
                    nodes.append((' '.join(labels[i][0] for i in inside), box))
                    used.update(inside)
    for i, (t, r) in enumerate(labels):
        if i not in used:
            nodes.append((t, r))
    # merge text lines of one label block that sit directly under each other (multi-line labels)
    merged = []
    for t, r in sorted(nodes, key=lambda n: (n[1].y0, n[1].x0)):
        for m in merged:
            if abs(m[1].x0 - r.x0) < 6 and 0 <= r.y0 - m[1].y1 < 4 and not m[2]:
                m[0] = m[0] + ' ' + t
                m[1] = m[1] | r
                break
        else:
            merged.append([t, r, False])
    nodes = [(t, r) for t, r, _ in merged]
    # arrowheads: small filled polygons
    heads = []
    for dr in drawings:
        rr = pymupdf.Rect(dr['rect'])
        if dr.get('fill') is not None and rr.get_area() < 60 and 2 < len(dr['items']) <= 4:
            heads.append(rr.tl + (rr.br - rr.tl) * 0.5)
    # connector chains: consecutive line/curve items of a stroked path
    edges = set()
    for dr in drawings:
        if dr.get('fill') is not None and dr.get('color') is None:
            continue
        pts = []
        for it in dr['items']:
            if it[0] == 'l':
                a, b = it[1], it[2]
            elif it[0] == 'c':
                a, b = it[1], it[4]
            else:
                continue
            if pts and math.hypot(pts[-1][-1].x - a.x, pts[-1][-1].y - a.y) < 1.5:
                pts[-1].append(b)
            else:
                pts.append([a, b])
        for chain in pts:
            a, b = chain[0], chain[-1]
            if math.hypot(a.x - b.x, a.y - b.y) < 8:
                continue
            na = min(range(len(nodes)), key=lambda i: _dist(a, nodes[i][1]))
            nb = min(range(len(nodes)), key=lambda i: _dist(b, nodes[i][1]))
            if na == nb or _dist(a, nodes[na][1]) > touch or _dist(b, nodes[nb][1]) > touch:
                continue
            head_a = any(math.hypot(h.x - a.x, h.y - a.y) < 6 for h in heads)
            head_b = any(math.hypot(h.x - b.x, h.y - b.y) < 6 for h in heads)
            A, B = nodes[na][0], nodes[nb][0]
            if head_a and not head_b:
                edges.add((B, '->', A))
            elif head_b and not head_a:
                edges.add((A, '->', B))
            else:
                edges.add(tuple(sorted((A, B))) + ('--',) if False else (min(A, B), '--', max(A, B)))
    return sorted(edges)


def describe(edges, limit=40):
    if not edges:
        return ''
    return 'Connections drawn in the figure: ' + '; '.join(f'{a} {op} {b}' for a, op, b in edges[:limit]) + '.'


if __name__ == '__main__':
    from figure_index import _CAPTION, _blocks, _graphic_rects, _region
    doc = pymupdf.open(sys.argv[1])
    page = doc[int(sys.argv[2]) - 1]
    want = sys.argv[sys.argv.index('--fig') + 1] if '--fig' in sys.argv else None
    for b in _blocks(page):
        m = _CAPTION.match(b['text'])
        if not m or (want and m.group(2) != want):
            continue
        reg = _region(b['bbox'], _graphic_rects(page), page.rect)
        if reg:
            e = vector_graph(page, pymupdf.Rect(reg))
            print(m.group(1), len(e), 'edges\n', describe(e))
