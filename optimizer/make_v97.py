"""v97 = v93_base + diagram-connection passages (optimizer/figure_graph.py): for vector box diagrams (flowcharts,
architectures, concept maps) one passage lists which labelled parts are joined by lines/arrows. Plots, photos and CAD
drawings yield nothing (tick-label, box-count and stroke-count gates). Fail-safe; capped per document.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HOOK = '''            if DIAGRAM_GRAPHS:
                # Vector box diagrams: which labelled parts are joined by drawn lines/arrows (figure_graph.py).
                try:
                    from figure_graph import diagram_passages
                    tables += diagram_passages(doc, seconds=DIAGRAM_SECONDS)
                except Exception as e:
                    print(f"[rag] diagram graphs skipped for {path.name}: {e!r}")
'''

PASSAGES = '''

def diagram_passages(doc, seconds=15.0):
    """One passage per vector box diagram: caption + the connections drawn between its labelled parts."""
    import time
    from figure_index import _CAPTION, _blocks, _graphic_rects, _region
    t0 = time.time()
    out = []
    for pno, page in enumerate(doc, 1):
        if time.time() - t0 > seconds:
            break
        for b in _blocks(page):
            m = _CAPTION.match(b['text'])
            if not m:
                continue
            reg = _region(b['bbox'], _graphic_rects(page), page.rect)
            if not reg:
                continue
            try:
                edges = vector_graph(page, pymupdf.Rect(reg))
            except Exception:
                continue
            if edges:
                out.append(f"[Diagram connections, {m.group(1)}, page {pno}] {b['text'][:300]} {describe(edges)}")
    return out
'''


def main():
    src, dst = ROOT / 'dist/submission_v93_base_candidate', ROOT / 'dist/submission_v97_diagrams_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    g = (ROOT / 'optimizer/figure_graph.py').read_text(encoding='utf-8')
    (dst / 'figure_graph.py').write_text(g.split("\nif __name__ == '__main__':")[0] + PASSAGES, encoding='utf-8')
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nDIAGRAM_GRAPHS = True  # connections in vector box diagrams (figure_graph.py)'
                  '\nDIAGRAM_SECONDS = 15.0  # cap per document')
    old = '            if FIGURE_DATA:\n'
    assert s.count(old) == 1
    s = s.replace(old, HOOK + old)
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
