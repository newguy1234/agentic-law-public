"""Vector-plot derendering for text-only answering: turn line plots drawn as PDF vector graphics into a short text
table (sampled series values and the points where series cross), in the spirit of DePlot's plot-to-table step
(Liu et al. 2023) and ChartDetective's vector extraction (Masson et al. 2023), but automatic and model-free.

Per page: numeric tick labels aligned in a row give the x axis and in a column the y axis; each axis is fitted as
linear or logarithmic (whichever fits the label positions better); stroked paths inside the plot area are grouped
by colour into series, named by the nearest text span of the same colour; the caption is the nearest text block
starting with "Fig". Needs only PyMuPDF (installed on the competition server).

    python optimizer/figure_data.py <pdf> [page ...]
"""
import math
import re
import sys

_NUM = re.compile(r'^[−\-]?\d+(?:[.,]\d+)?(?:[eE][−\-+]?\d+)?$')


def _num(text):
    t = text.strip().replace('−', '-').replace(',', '.')
    return float(t) if _NUM.match(text.strip()) else None


def _spans(page):
    out = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for s in line['spans']:
                if s['text'].strip():
                    out.append(dict(text=s['text'].strip(), bbox=s['bbox'], color=s['color'], size=s['size'],
                                    vertical=abs(line['dir'][1]) > 0.5))
    return out


def _merge_powers(spans):
    """'10' followed by a smaller raised digit span ('4') is the tick label 10^4."""
    out, used = [], set()
    for i, s in enumerate(spans):
        if i in used:
            continue
        if s['text'] == '10':
            for j, t in enumerate(spans):
                if j != i and j not in used and re.fullmatch(r'[−\-]?\d{1,2}', t['text']) and t['size'] < s['size'] * 0.85 \
                        and 0 <= t['bbox'][0] - s['bbox'][2] < 3 and t['bbox'][3] < (s['bbox'][1] + s['bbox'][3]) / 2 + 1 and t['bbox'][1] > s['bbox'][1] - s['size']:
                    used.add(j)
                    s = dict(s, text=f"1e{t['text'].replace(chr(0x2212), '-')}", value=10 ** int(t['text'].replace(chr(0x2212), '-')))
                    break
        out.append(s)
    return out


def _fit(coords, values):
    """Least-squares map coord->value, linear or log10; returns (f, kind, r2) or None."""
    best = None
    if len(set(values)) < 3:
        return None
    for kind in ('lin', 'log'):
        if kind == 'log' and min(values) <= 0:
            continue
        ys = [math.log10(v) if kind == 'log' else v for v in values]
        n = len(coords)
        mx, my = sum(coords) / n, sum(ys) / n
        sxx = sum((c - mx) ** 2 for c in coords)
        if sxx == 0:
            continue
        b = sum((c - mx) * (y - my) for c, y in zip(coords, ys)) / sxx
        a = my - b * mx
        ss = sum((y - my) ** 2 for y in ys) or 1e-12
        r2 = 1 - sum((y - (a + b * c)) ** 2 for c, y in zip(coords, ys)) / ss
        if best is None or r2 > best[2] + 1e-4:
            f = (lambda c, a=a, b=b: 10 ** (a + b * c)) if kind == 'log' else (lambda c, a=a, b=b: a + b * c)
            best = (f, kind, r2)
    return best if best and best[2] > 0.995 else None


def _groups(items, key, tol):
    items = sorted(items, key=key)
    groups, cur = [], []
    for it in items:
        if cur and abs(key(it) - key(cur[-1])) > tol:
            groups.append(cur)
            cur = []
        cur.append(it)
    if cur:
        groups.append(cur)
    return groups


def _axes(spans):
    nums = []
    for s in spans:
        v = s.get('value', _num(s['text']))
        if v is not None and not s['vertical']:
            nums.append(dict(s, value=v, cx=(s['bbox'][0] + s['bbox'][2]) / 2, cy=(s['bbox'][1] + s['bbox'][3]) / 2))
    seen, uniq = set(), []
    for s in nums:  # bold labels are often drawn twice at the same place
        k = (s['text'], round(s['cx']), round(s['cy']))
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    nums = uniq
    xs = [g for g in _groups(nums, lambda s: s['cy'], 2.0) if len(g) >= 3]
    ys = []
    for g in _groups(nums, lambda s: s['bbox'][2], 3.0):  # one column per plot: split stacked plots at large gaps
        ys += [h for h in _groups(g, lambda s: s['cy'], 60.0) if len(h) >= 3]
    plots = []
    for xg in xs:
        xg = sorted(xg, key=lambda s: s['cx'])
        if len({round(s['value'], 9) for s in xg}) < len(xg):
            continue
        fx = _fit([s['cx'] for s in xg], [s['value'] for s in xg])
        if not fx:
            continue
        x0, x1, ybase = xg[0]['bbox'][0], xg[-1]['bbox'][2], xg[0]['bbox'][1]
        for yg in ys:
            yg = sorted(yg, key=lambda s: s['cy'])
            right = max(s['bbox'][2] for s in yg)
            if not (x0 - 60 < right < x0 + 25 and yg[-1]['cy'] < ybase + 12 and yg[0]['cy'] > ybase - 500):
                continue
            fy = _fit([s['cy'] for s in yg], [s['value'] for s in yg])
            if fy:
                plots.append(dict(fx=fx, fy=fy, box=(right, yg[0]['cy'] - 5, x1 + 5, ybase), xg=xg, yg=yg))
                break
    return plots


def _fmt(v):
    if v == 0:
        return '0'
    a = abs(v)
    return f'{v:.3g}' if 1e-3 <= a < 1e5 else f'{v:.2e}'


def page_figures(page, max_points=14):
    spans = _merge_powers(_spans(page))
    plots = _axes(spans)
    if not plots:
        return []
    drawings = page.get_drawings()
    out = []
    for p in plots:
        bx0, by0, bx1, by1 = p['box']
        series = {}
        for d in drawings:
            col = d.get('color')
            if not col or d.get('fill') is not None and d.get('color') is None:
                continue
            pts = []
            for it in d['items']:
                if it[0] == 'l':
                    pts += [it[1], it[2]]
                elif it[0] == 'c':
                    pts += [it[1], it[4]]
            pts = [(q.x, q.y) for q in pts if bx0 - 1 <= q.x <= bx1 + 1 and by0 - 1 <= q.y <= by1 + 1]
            r = d['rect']
            if len(pts) < 2 or (r.width < 7 and r.height < 7):
                continue  # data markers and their outlines
            xs_, ys_ = [q[0] for q in pts], [q[1] for q in pts]
            if max(xs_) - min(xs_) < 2 or (max(ys_) - min(ys_) < 0.5 and max(xs_) - min(xs_) > 0.9 * (bx1 - bx0)):
                continue  # vertical ticks/error bars, or a full-width axis/frame line
            key = tuple(round(c, 2) for c in col)
            series.setdefault(key, []).extend(pts)
        named = []
        for col, pts in series.items():
            xs_ = sorted({round(q[0], 1) for q in pts})
            # a curve has many distinct x positions spread over a good part of the plot width
            if len(xs_) < 12 or xs_[-1] - xs_[0] < 0.25 * (bx1 - bx0):
                continue
            ints = tuple(int(round(c * 255)) for c in col)
            rgb = (ints[0] << 16) + (ints[1] << 8) + ints[2]
            label_spans = [s for s in spans if s['color'] == rgb and _num(s['text']) is None and len(s['text']) > 1]
            cx = sum(q[0] for q in pts) / len(pts)
            cy = sum(q[1] for q in pts) / len(pts)
            label = _legend(spans, drawings, col) or (
                min(label_spans, key=lambda s: abs(s['bbox'][0] - cx) + abs(s['bbox'][1] - cy))['text'] if label_spans else
                ('black curve' if rgb == 0 else f'curve #{rgb:06x}'))
            data = sorted({(round(p['fx'][0](x), 6), p['fy'][0](y)) for x, y in pts})
            named.append((label, data))
        if not named:
            continue
        # sample each series at evenly spaced x positions (in axis space)
        lines = []
        for label, data in named:
            step = max(1, len(data) // max_points)
            sample = data[::step][:max_points]
            if data[-1] not in sample:
                sample.append(data[-1])
            peak = max(data, key=lambda q: q[1])
            low = min(data, key=lambda q: q[1])
            lines.append(f"{label}: " + '; '.join(f'({_fmt(x)}, {_fmt(y)})' for x, y in sample)
                         + f" | maximum {_fmt(peak[1])} at x = {_fmt(peak[0])}; minimum {_fmt(low[1])} at x = {_fmt(low[0])}")
        crossings = _crossings(named, p['fx'][1] == 'log', p['fy'][1] == 'log')
        cap = _caption(spans, p['box'])
        xl, yl = _axis_labels(spans, p)
        text = (f"[Figure data, page {page.number + 1}] {cap}\n"
                f"x axis: {xl} ({p['fx'][1]}); y axis: {yl} ({p['fy'][1]}). Series as (x, y):\n" + '\n'.join(lines)
                + (('\nCrossings: ' + '; '.join(crossings)) if crossings else ''))
        out.append(text)
    return out


def _legend(spans, drawings, col):
    """Legend entry: a short horizontal stroke of this colour with a text span just to its right."""
    for d in drawings:
        if not d.get('color') or tuple(round(c, 2) for c in d['color']) != col:
            continue
        r = d['rect']
        if 8 < r.width < 45 and r.height < 3:
            cy = (r.y0 + r.y1) / 2
            near = [s for s in spans if 0 <= s['bbox'][0] - r.x1 < 12 and abs((s['bbox'][1] + s['bbox'][3]) / 2 - cy) < 4
                    and _num(s['text']) is None]
            if near:
                return near[0]['text'][:60]
    return None


def _interp(data, x):
    for (x0, y0), (x1, y1) in zip(data, data[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def _crossings(named, xlog, ylog):
    out = []
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            (la, da), (lb, db) = named[i], named[j]
            lo, hi = max(da[0][0], db[0][0]), min(da[-1][0], db[-1][0])
            if hi <= lo:
                continue
            grid = [10 ** (math.log10(lo) + k * (math.log10(hi) - math.log10(lo)) / 60) if xlog and lo > 0 else lo + k * (hi - lo) / 60
                    for k in range(61)]
            prev = None
            for x in grid:
                a, b = _interp(da, x), _interp(db, x)
                if a is None or b is None or (ylog and (a <= 0 or b <= 0)):
                    continue
                diff = (math.log10(a) - math.log10(b)) if ylog else a - b
                if prev is not None and diff * prev[1] < 0:
                    upper = la if prev[1] > 0 else lb
                    lower = lb if upper == la else la
                    out.append(f'{upper} falls below {lower} at x ~ {_fmt(x)}')
                    break  # first crossing per pair; later ones are usually noise
                prev = (x, diff) if diff != 0 else prev
    return out[:8]


def _caption(spans, box):
    cands = [s for s in spans if re.match(r'^(Fig\.?|Figure)\s*\d+', s['text']) and s['bbox'][1] >= box[3] - 5]
    if not cands:
        return ''
    first = min(cands, key=lambda s: s['bbox'][1] - box[3])
    y = first['bbox'][1]
    words = [s['text'] for s in sorted(spans, key=lambda s: (round(s['bbox'][1]), s['bbox'][0]))
             if y - 1 <= s['bbox'][1] <= y + 40 and not s['vertical']]
    return ' '.join(words)[:300]


def _axis_labels(spans, p):
    bx0, by0, bx1, by1 = p['box']
    below = [s for s in spans if not s['vertical'] and _num(s['text']) is None and bx0 <= s['bbox'][0] <= bx1
             and by1 + 4 < s['bbox'][1] < by1 + 30]
    left = [s for s in spans if s['vertical'] and s['bbox'][2] < bx0 and by0 - 20 < s['bbox'][1] < by1 + 20]
    return (' '.join(s['text'] for s in below[:3]) or 'unlabelled', ' '.join(s['text'] for s in left[:2]) or 'unlabelled')


def document_figures(doc):
    out = []
    for page in doc:
        try:
            out += page_figures(page)
        except Exception:
            continue
    return out


if __name__ == '__main__':
    import pymupdf
    d = pymupdf.open(sys.argv[1])
    pages = [int(a) for a in sys.argv[2:]] or range(len(d))
    for i in pages:
        for t in page_figures(d[i]):
            print(t, '\n')
