"""Model-free figure passages for any PDF: one searchable text passage per figure, built only from what the
document itself contains, so it cannot contradict the paper.

For each caption ("Fig. 3." / "Figure 3:") on a page, the passage holds
  caption     the caption text;
  labels      text printed inside the figure region (axis titles, legends, annotations, values written on
              diagrams), found as the text spans inside the union of image/drawing rectangles above the caption;
  discussed   up to three sentences of the paper that cite the figure ("as shown in Fig. 3, ...");
  plot data   for vector line plots on that page whose caption matches, sampled series values and crossings
              (figure_data.page_figures), when enabled.
Needs only PyMuPDF.

    python optimizer/figure_index.py <pdf>          # print the passages
"""
import re
import sys

_CAPTION = re.compile(r'^\s*(Fig(?:ure)?\.?\s*(\d+(?:[.\-]\d+)?))\s*[.:]?\s+\S')


def _blocks(page):
    out = []
    for b in page.get_text('blocks'):
        if b[6] == 0 and b[4].strip():
            out.append(dict(bbox=b[:4], text=' '.join(b[4].split())))
    return out


def _graphic_rects(page):
    """Bounding boxes of everything drawn on the page (paths and images) from the display-list log, which is far
    cheaper than decoding the paths themselves."""
    rects = []
    try:
        for kind, r in page.get_bboxlog():
            if kind in ('fill-path', 'stroke-path', 'fill-image', 'fill-imgmask', 'fill-shade') and \
                    (r[2] - r[0] > 2 or r[3] - r[1] > 2):
                rects.append(tuple(r))
    except Exception:
        pass
    return rects


def _region(caption_bbox, rects, page_rect):
    """Union of graphics just above the caption that overlap it horizontally (the figure body)."""
    cx0, cy0, cx1, _ = caption_bbox
    near = [r for r in rects if r[3] <= cy0 + 2 and r[3] >= cy0 - 520 and r[2] > cx0 - 40 and r[0] < cx1 + 40]
    if not near:
        return None
    # grow upwards from the caption through graphics that are vertically connected
    near.sort(key=lambda r: -r[3])
    x0, y0, x1, y1 = near[0]
    if cy0 - y1 > 80:
        return None
    for r in near[1:]:
        if r[3] >= y0 - 40:
            x0, y0, x1, y1 = min(x0, r[0]), min(y0, r[1]), max(x1, r[2]), max(y1, r[3])
    return (max(x0, page_rect.x0), max(y0, page_rect.y0), min(x1, page_rect.x1), min(y1, cy0))


def _region_text(page, region, math_text):
    """Text printed inside a figure; with math_text its exponents are kept ("10^14 n/cm^2/s", sciarith.pdf_text)."""
    if math_text:
        try:
            from sciarith.pdf_text import page_text
            return page_text(page, subscripts=False, clip=region)[0]
        except Exception:
            pass
    return page.get_text('text', clip=region)


def _citing_sentences(full):
    """Sentences that mention a figure, split once per document."""
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+(?=[A-Z(])', full)
            if 'Fig' in x and 30 < len(x) < 600 and not _CAPTION.match(x)]


def _sentences_citing(cites, label_no):
    pat = re.compile(r'(?<![\w.])(?:Fig(?:ure)?s?\.?\s*)' + re.escape(label_no) + r'(?![\d.]\d)')
    return [x for x in cites if pat.search(x)][:3]


def document_figure_passages(doc, plot_data=False, max_labels=600, pages_text=None, plot_budget=1.5, math_text=False):
    pages_text = pages_text or [p.get_text() for p in doc]
    full = ' '.join(' '.join(t.split()) for t in pages_text)
    full = re.sub(r'(?<=[a-z])- (?=[a-z])', '', full)
    cites = _citing_sentences(full)
    import time
    out, seen = [], set()
    spent = 0.0  # seconds of plot decoding in this document
    quick = re.compile(r'(?m)^\s*Fig(?:ure)?\.?\s*\d')
    for page in doc:
        try:
            if not quick.search(pages_text[page.number]):
                continue  # no caption on this page: skip the layout pass
            blocks = _blocks(page)
            caps = [b for b in blocks if _CAPTION.match(b['text'])]
            if not caps:
                continue
            rects = _graphic_rects(page)
            plots = None
            for cap in caps:
                m = _CAPTION.match(cap['text'])
                label, number = m.group(1), m.group(2)
                if number in seen:
                    continue  # the first caption-like block is the caption; later ones are usually in-text mentions
                region = _region(cap['bbox'], rects, page.rect)
                if region is None:
                    continue  # a sentence starting with "Figure 3 shows", not a caption
                seen.add(number)
                labels = []
                if region:
                    clip = _region_text(page, region, math_text)
                    cap_words = set(cap['text'].split())
                    labels = [w for w in clip.split() if w not in cap_words]
                label_text = ' '.join(labels)[:max_labels]
                cited = _sentences_citing(cites, number)
                parts = [f'[Figure {number}, page {page.number + 1}] {cap["text"][:500]}']
                if label_text:
                    parts.append(f'Text in the figure: {label_text}')
                if cited:
                    parts.append('Discussed in the text: ' + ' '.join(cited))
                ticks = len(re.findall(r'(?<![\w.])\d+(?:\.\d+)?(?![\w.])', label_text))
                if plot_data and ticks >= 6 and spent < plot_budget and len(rects) <= 4000:
                    # only figures whose own text has axis-like numbers are decoded, within a per-document budget
                    if plots is None:
                        import figure_data
                        t0 = time.monotonic()
                        plots = figure_data.page_figures(page)
                        spent += time.monotonic() - t0
                    for block in plots or []:
                        head = block.split('\n')[0]
                        if re.search(r'Fig(?:ure)?\.?\s*' + re.escape(number) + r'\b', head):
                            parts.append('Plot data: ' + block.split('\n', 1)[1][:900])
                out.append('\n'.join(parts))
        except Exception:
            continue
    return out


if __name__ == '__main__':
    import pymupdf
    with pymupdf.open(sys.argv[1]) as d:
        for t in document_figure_passages(d, plot_data='--plots' in sys.argv):
            print(t, '\n')
