"""Decode raster colour maps (dose, flux, damage maps) into numbers, model-free except the small label OCR:
find the colour bar, read its tick labels (figure_ocr), fit the scale (linear or log), map every pixel of the map to
a value through the bar colours, and report range, maximum and where it is.

    python optimizer/figure_colormap.py <pdf> <page> [--fig N]
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

_TICK = re.compile(r'^[-+]?(?:\d+(?:\.\d+)?)(?:[eE][-+]?\d{1,3})?$')


def _num(t):
    t = t.replace('−', '-').replace(',', '.').rstrip('.')
    m = re.fullmatch(r'([-+]?\d+(?:\.\d+)?)(?:[eE]([-+]?\d{1,3}))?', t)
    if not m:
        return None
    v = float(m.group(1)) * (10 ** int(m.group(2)) if m.group(2) else 1)
    return v


def find_bars(rgb, min_len_frac=0.25):
    """Candidate colour bars as (x0, y0, x1, y1, axis): narrow bands whose colour is uniform across the band and
    changes strongly and smoothly along it."""
    h, w, _ = rgb.shape
    a = rgb.astype(np.float32)
    sat = a.max(-1) - a.min(-1)
    bars = []
    for axis in (0, 1):  # 0: vertical bar (colour varies along y), 1: horizontal
        arr = a if axis == 0 else a.transpose(1, 0, 2)
        s = sat if axis == 0 else sat.T
        L, M = arr.shape[0], arr.shape[1]
        # columns (of the long axis) whose neighbour column is nearly identical and that vary a lot along the axis
        same = np.abs(arr[:, 1:] - arr[:, :-1]).mean(axis=(0, 2))  # per column pair
        var = arr.std(axis=0).mean(-1)                               # per column
        colourful = (s > 60).mean(axis=0)
        good = np.zeros(M, bool)
        good[:-1] = (same < 6) & (var[:-1] > 35) & (colourful[:-1] > 0.15)
        runs, start = [], None
        for i, g in enumerate(list(good) + [False]):
            if g and start is None:
                start = i
            elif not g and start is not None:
                runs.append((start, i))
                start = None
        for c0, c1 in runs:
            if not 3 <= c1 - c0 <= max(6, M // 8):
                continue
            col = arr[:, (c0 + c1) // 2]
            colourful = (col.max(-1) - col.min(-1)) > 40
            # longest contiguous colourful stretch (two stacked maps give two bars in the same column band)
            stretches, s0 = [], None
            for i, v in enumerate(list(colourful) + [False]):
                if v and s0 is None:
                    s0 = i
                elif not v and s0 is not None:
                    stretches.append((s0, i - 1))
                    s0 = None
            for r0, r1 in [s for s in stretches if s[1] - s[0] >= min_len_frac * L * 0.5]:
                seg = arr[r0:r1 + 1]
                outside = [seg[:, max(0, c0 - 10):max(0, c0 - 5)], seg[:, c1 + 5:c1 + 10]]  # past the anti-aliased edge
                bounded = all(o.size and ((o.max(-1) - o.min(-1)) < 40).mean() > 0.7 for o in outside)
                hues = len({tuple((c // 64).astype(int)) for c in seg[:, (c0 + c1) // 2]})
                if bounded and hues >= 5:
                    bars.append((c0, r0, c1, r1, 'v') if axis == 0 else (r0, c0, r1, c1, 'h'))
            continue
            # a real colour bar: background (low saturation, light) right outside it on both sides, and many
            # distinct colours along it (shaded 3D faces in the map are smooth too, but not bounded like this)
            seg = arr[r0:r1 + 1]
            outside = [seg[:, max(0, c0 - 4):max(0, c0 - 1)], seg[:, c1 + 1:c1 + 4]]
            bounded = all(o.size and ((o.max(-1) - o.min(-1)) < 40).mean() > 0.7 for o in outside)
            hues = len({tuple((c // 64).astype(int)) for c in seg[:, (c1 - c0) // 2]})
            if bounded and hues >= 5:
                bars.append((c0, r0, c1, r1, 'v') if axis == 0 else (r0, c0, r1, c1, 'h'))
    return bars


def tick_values(words):
    """[(text, conf, box)] -> [(value, box)], reading '10' + superscript exponent as a power of ten and returning a
    '×10^k' multiplier separately."""
    nums, mult = [], None
    used = set()
    for i, (t, c, b) in enumerate(words):
        if i in used:
            continue
        h = b[3] - b[1]
        if re.fullmatch(r'[x×]?10', t):
            # exponent: a smaller word just right of "10", raised above its centre
            for j, (t2, c2, b2) in enumerate(words):
                if j != i and j not in used and re.fullmatch(r'[-−]?\d{1,3}', t2) and 0 <= b2[0] - b[2] <= 0.6 * h \
                        and b2[3] <= b[1] + 0.75 * h and (b2[3] - b2[1]) < 0.9 * h:
                    v = 10.0 ** int(t2.replace('−', '-'))
                    used |= {i, j}
                    if t.startswith(('x', '×')):
                        mult = (v, b)
                    else:
                        nums.append((v, b))
                    break
            continue
        v = _num(t)
        if v is not None:
            nums.append((v, b))
    return nums, mult


def _regular(inl, log=False):
    """Reject fits through scattered misreads: ticks must be monotonic with a constant value-per-pixel slope; linear
    ticks must also be evenly spaced (log bars may use 1-2-5 ticks, which are not evenly spaced)."""
    pts = sorted({(round(p, 1), round(y, 6)) for p, y in inl})
    if len(pts) < 3:
        return False
    dp = np.diff([p for p, _ in pts])
    dy = np.diff([y for _, y in pts])
    if (dp <= 0).any() or (dy == 0).any() or not ((dy > 0).all() or (dy < 0).all()):
        return False
    slope_ok = np.all(np.abs(dy / dp - (dy / dp).mean()) <= 0.2 * abs((dy / dp).mean()))
    if log:
        return bool(slope_ok)
    unit = dp.min()
    mult = dp / unit
    return bool(slope_ok and np.all(np.abs(mult - np.round(mult)) < 0.2))


def scale_from_ticks(ticks, bar=None, min_inliers=3):
    """ticks: [(value, centre_along_bar_px)] -> function px -> value, and whether the scale is log. Robust: every pair
    of ticks proposes a scale (linear and, for positive values, log); the proposal most other ticks agree with wins,
    so misread labels and stray numbers (rotated unit labels) are ignored. Needs >= min_inliers agreeing ticks."""
    ticks = [t for t in ticks if t[0] is not None]
    if len(ticks) < min_inliers:
        return None, None
    # merged superscripts by value: >= 3 consecutive integers 100, 101, 102 ... are 10^0, 10^1, 10^2 ...
    ints = sorted((p, int(v)) for v, p in ticks if float(v).is_integer() and 100 <= v <= 118)
    if len(ints) >= 3:
        steps = {b[1] - a[1] for a, b in zip(ints, ints[1:])}
        if steps <= {1, 2} or steps <= {-1, -2}:
            ticks = [(10.0 ** (v - 100), p) for p, v in ints]
    best = (0, None, None)
    for log in (True, False):
        pts = [(p, math.log10(v)) for v, p in ticks if v > 0] if log else [(p, v) for v, p in ticks]
        if len(pts) < min_inliers:
            continue
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (p1, y1), (p2, y2) = pts[i], pts[j]
                if abs(p2 - p1) < 5 or y1 == y2:
                    continue
                a = (y2 - y1) / (p2 - p1)
                b = y1 - a * p1
                tol = 0.12 if log else 0.06 * abs(y2 - y1)  # relative to this pair, not the whole set
                inl = [(p, y) for p, y in pts if abs(a * p + b - y) <= tol]
                ys = [y for _, y in inl]
                if log and max(ys) - min(ys) < math.log10(20):
                    continue  # a log scale must span at least 20x; otherwise read it as linear
                # distinct values only (the same number read twice is not two ticks)
                n = len({round(y, 6) for _, y in inl})
                if n >= min_inliers and not _regular(inl, log):
                    continue
                if n > best[0] or (n == best[0] and log and best[2] is False):
                    A = np.array([[p, 1.0] for p, _ in inl])
                    coef = np.linalg.lstsq(A, np.array([y for _, y in inl]), rcond=None)[0]
                    best = (n, coef, log)
    n, coef, log = best
    if n < min_inliers:
        return None, None
    return (lambda p: 10 ** (coef[0] * p + coef[1])) if log else (lambda p: coef[0] * p + coef[1]), log


def _merged_powers(near, texts):
    """Ticks printed as 10 with a superscript exponent are often read with the exponent merged ('101', '102', '10-2').
    If >= 3 ticks look like that and their exponents step by 1 along the bar, read them as powers of ten."""
    exps = []
    for (v, p), t in zip(near, texts):
        m = re.fullmatch(r'10([-−]?\d{1,2})', t.replace(' ', ''))
        exps.append(int(m.group(1).replace('−', '-')) if m else None)
    pairs = sorted((p, e) for (v, p), e in zip(near, exps) if e is not None)
    if len(pairs) < 3:
        return near
    steps = {pairs[i + 1][1] - pairs[i][1] for i in range(len(pairs) - 1)}
    if not (steps <= {1, 2} or steps <= {-1, -2}):
        return near
    return [(10.0 ** e, p) for p, e in pairs]


def decode(page, rect, dpi=200):
    import pymupdf
    from figure_ocr import detect_words, recognise
    pix = page.get_pixmap(dpi=dpi, clip=rect)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    bars = find_bars(rgb)
    if not bars:
        return []  # most raster figures (photos, schematics) have no colour bar: skip OCR entirely
    gray = rgb.mean(-1).astype(np.uint8)
    words = recognise(gray, detect_words(gray), min_conf=0.6)
    # numbers printed as real text in the PDF also count (cheaper and exact)
    sx = pix.width / rect.width
    for w in page.get_text('words', clip=rect):
        if _TICK.match(w[4].replace('−', '-')):
            x0, y0, x1, y1 = [(v - o) * sx for v, o in zip(w[:4], (rect.x0, rect.y0, rect.x0, rect.y0))]
            words.append((w[4], 1.0, (int(x0), int(y0), int(x1), int(y1))))
    nums, _ = tick_values(words)
    out = []
    for bx0, by0, bx1, by1, axis in bars:
        if axis == 'v':
            cand = [(v, b) for v, b in nums
                    if b[0] >= bx1 - 2 and b[0] - bx1 < 0.12 * pix.width and by0 - 15 <= (b[1] + b[3]) / 2 <= by1 + 15]
            # tick labels are left-aligned in one column next to the bar: keep the most populated column, nearest first
            cols = {}
            for v, b in cand:
                cols.setdefault(round(b[0] / 6), []).append((v, b))
            if cols:
                # the nearest aligned column with >= 3 labels (rotated unit labels further out also give digits)
                grouped = {k: cols.get(k - 1, []) + cols[k] + cols.get(k + 1, []) for k in cols}
                ok = [k for k in sorted(grouped) if len({round(v, 9) for v, _ in grouped[k]}) >= 3]
                cand = grouped[ok[0]] if ok else []
            near = [(v, (b[1] + b[3]) / 2) for v, b in cand]
            text_of = {tuple(b): t for t, _, b in words}
            near = _merged_powers(near, [text_of.get(tuple(b), '') for _, b in cand])
            # "×10^k" printed above the bar scales all ticks
            _, mult = tick_values([w for w in words if w[2][3] < by0 + 5 and abs(w[2][0] - bx0) < 0.15 * pix.width])
            if mult:
                near = [(v * mult[0], p) for v, p in near]
        else:
            near = [(v, (b[0] + b[2]) / 2) for v, b in nums
                    if b[1] >= by1 - 2 and b[1] - by1 < 0.12 * pix.height and bx0 - 15 <= (b[0] + b[2]) / 2 <= bx1 + 15]
        f, log = scale_from_ticks(near, None)
        if f is None:
            continue
        # colour lookup table along the bar
        if axis == 'v':
            ps = np.arange(by0, by1 + 1)
            lut = rgb[by0:by1 + 1, (bx0 + bx1) // 2].astype(np.float32)
        else:
            ps = np.arange(bx0, bx1 + 1)
            lut = rgb[(by0 + by1) // 2, bx0:bx1 + 1].astype(np.float32)
        vals = np.array([f(p) for p in ps])
        # map pixels (excluding the bar and its labels) to the nearest bar colour, only if close in colour
        img = rgb.astype(np.float32)
        # each bar decodes only its own map: for a vertical bar the rows alongside it (with a margin) left of it,
        # for a horizontal bar the columns above it -- stacked maps each have their own bar
        mask = np.zeros(gray.shape, bool)
        if axis == 'v':
            m = int(0.15 * (by1 - by0))
            mask[max(0, by0 - m):by1 + m, :max(0, bx0 - 8)] = True
        else:
            m = int(0.15 * (bx1 - bx0))
            mask[:max(0, by0 - 8), max(0, bx0 - m):bx1 + m] = True
        ys, xs = np.where(mask & ((img.max(-1) - img.min(-1)) > 40))
        if len(ys) < 200:
            continue
        sample = np.random.default_rng(0).choice(len(ys), min(len(ys), 15000), replace=False)
        px = img[ys[sample], xs[sample]]
        d = ((px[:, None, :] - lut[None, :, :]) ** 2).sum(-1)
        k = d.argmin(1)
        ok = d[np.arange(len(k)), k] < 30 ** 2
        if ok.mean() < 0.3:
            continue
        pv = vals[k[ok]]
        hi = np.quantile(pv, 0.995)  # robust maximum: a few red label/arrow pixels must not set it
        sel = np.where(pv >= hi)[0]
        py, px_ = ys[sample][ok][sel], xs[sample][ok][sel]
        yy, xx = float(np.median(py)), float(np.median(px_))
        ry = ys[sample][ok]
        rx = xs[sample][ok]
        fy = (yy - ry.min()) / max(1, ry.max() - ry.min())
        fx = (xx - rx.min()) / max(1, rx.max() - rx.min())
        where = (('upper' if fy < 1 / 3 else 'lower' if fy > 2 / 3 else 'middle') + '-' +
                 ('left' if fx < 1 / 3 else 'right' if fx > 2 / 3 else 'centre'))
        q = np.quantile(pv, [0.5, 0.9])
        out.append(dict(scale='log' if log else 'linear', bar_min=float(vals.min()), bar_max=float(vals.max()),
                        map_max=float(hi), map_median=float(q[0]), map_p90=float(q[1]), max_at=where,
                        ticks=len(near), coverage=round(float(ok.mean()), 2)))
    return out


def fmt(v):
    return f'{v:.2g}' if (abs(v) >= 1e4 or 0 < abs(v) < 1e-2) else f'{v:.3g}'


def describe(results):
    return ' '.join(f"Colour map ({r['scale']} scale {fmt(r['bar_min'])} to {fmt(r['bar_max'])}, {r['ticks']} ticks read): "
                    f"maximum about {fmt(r['map_max'])} at the {r['max_at']} of the figure; median {fmt(r['map_median'])}, "
                    f"90th percentile {fmt(r['map_p90'])}." for r in results)


if __name__ == '__main__':
    import pymupdf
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
            res = decode(page, pymupdf.Rect(reg))
            print(m.group(1), res, '\n ', describe(res))
