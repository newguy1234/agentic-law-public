"""Algorithm (pseudocode) blocks of a PDF as structured text, one line per pseudocode line with indentation kept.

PDF text extraction flattens an algorithm box into one run of text (keywords, assignments and comments merged, often
split across two passages), so the reader sees "for sampled minibatch {xk}N k=1 do for all k ... end for return".
This module finds each "Algorithm N" caption on a page and returns the box below it line by line, reading only the
caption's column: the box ends at the first horizontal rule below the caption rule or, without rules, at the first
large vertical gap. A candidate counts as a box only if enough of its lines look like pseudocode.

Used at answer time only for passages that already contain a flattened algorithm block (main.py, v153).
"""
import re

_CAPTION = re.compile(r"^\s*Algorithm\s*(\d+)(?!\d)")
_CODE = re.compile(
    r"^\s*(\d+\s*[:.]\s*)?((input|inputs|output|outputs|require|ensure|for|foreach|while|do|end|endfor|endwhile|endif|"
    r"return|if|else|elif|repeat|until|initiali[sz]e|procedure|function|parameters?|def|let|set|compute|update|"
    r"sample|draw|select|obtain|calculate|append|add|break|continue)\b|#|//|▷)"
    r"|←|<-|:=|\s=\s|\w\s*=\s*\w", re.I)

_RETURN = re.compile(r"^\s*(\d+\s*[:.]\s*)?return\b", re.I)
_END = re.compile(r"^\s*(\d+\s*[:.]\s*)?(end|until)\b", re.I)


def _join(spans):
    """Span texts of one line, with a space where the spans are visibly apart (PyMuPDF drops it)."""
    out = spans[0]["text"]
    for prev, sp in zip(spans, spans[1:]):
        gap = sp["bbox"][0] - prev["bbox"][2]
        out += (" " if gap > 0.15 * max(1.0, sp["size"]) and not out.endswith(" ") and not sp["text"].startswith(" ") else "") + sp["text"]
    return out.strip()


def _pieces(page, left=None, right=None):
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [sp for sp in line["spans"] if sp["text"].strip()
                     and (left is None or (sp["bbox"][0] >= left - 1 and sp["bbox"][2] <= right + 5))]
            if spans:
                out.append([min(sp["bbox"][0] for sp in spans), min(sp["bbox"][1] for sp in spans),
                            max(sp["bbox"][2] for sp in spans), max(sp["bbox"][3] for sp in spans), _join(spans)])
    return out


def _lines(page, left=None, right=None):
    """Visual lines built from spans; with left/right only the spans inside that column. Pieces whose vertical
    extents overlap by half the smaller height are one line (line numbers sit slightly lower than their code)."""
    pieces = sorted(_pieces(page, left, right), key=lambda l: ((l[1] + l[3]) / 2, l[0]))
    groups = []
    for l in pieces:
        g = groups[-1] if groups else None
        if g is not None:
            top, bot = min(x[1] for x in g), max(x[3] for x in g)
            overlap = min(bot, l[3]) - max(top, l[1])
            if overlap >= 0.5 * min(bot - top, l[3] - l[1]):
                g.append(l)
                continue
        groups.append([l])
    lines = []
    for g in groups:
        g.sort(key=lambda x: x[0])
        lines.append([g[0][0], min(x[1] for x in g), max(x[2] for x in g), max(x[3] for x in g),
                      " ".join(x[4] for x in g)])
    return lines


def _rules(page, x0, x1):
    """y positions of horizontal rules that span most of the column."""
    ys = []
    try:
        for d in page.get_drawings():
            r = d.get("rect")
            if r is not None and r.height < 2.5 and r.width > 0.5 * (x1 - x0) and r.x0 < x0 + 40 and r.x1 > x1 - 40:
                ys.append((r.y0 + r.y1) / 2)
    except Exception:
        pass
    return sorted(ys)


def blocks(doc, max_lines: int = 45) -> dict:
    """{N: (page_number, "Algorithm N <caption>\\n<line>\\n...")} for every algorithm box found in the document."""
    found = {}
    for page_no, page in enumerate(doc, 1):
        if "Algorithm" not in page.get_text():
            continue
        width = page.rect.width
        raw = _pieces(page)
        two_col = sum(1 for l in raw if l[2] < width * 0.53 or l[0] > width * 0.47) > 0.6 * max(1, len(raw))
        columns = [(0, width * 0.53), (width * 0.47, width), (0, width)] if two_col else [(0, width)]
        for lo, hi in columns:
          for cx0, cy0, cx1, cy1, text in _lines(page, lo, hi):
            m = _CAPTION.match(text)
            if not m:
                continue
            if two_col and hi - lo == width and cx1 < width * 0.6 and cx0 < width * 0.45:
                continue  # column captions are handled in their own column
            left, right = cx0 - 15, hi
            body = [l for l in _lines(page, left, right) if l[1] > cy1 - 1]
            rules = [y for y in _rules(page, max(0, left), right) if y > cy1 + 4]
            bottom = rules[0] if rules else None
            heights = sorted(l[3] - l[1] for l in body[:20]) or [10]
            h = heights[len(heights) // 2]
            take, last_y = [], cy1
            for l in body:
                if bottom is not None and l[1] > bottom:
                    break
                if bottom is None and (l[1] - last_y > 2.2 * h or len(take) >= max_lines):
                    break
                take.append(l)
                last_y = l[3]
            take = take[:max_lines]
            for k, l in enumerate(take):  # a box ends with its return statement (and closing "end" lines)
                if _RETURN.match(l[4]):
                    j = k + 1
                    while j < len(take) and _END.match(take[j][4]):
                        j += 1
                    take = take[:j]
                    break
            code = sum(bool(_CODE.search(l[4])) for l in take)
            if len(take) < 2 or code < max(2, 0.3 * len(take)):
                continue  # a mention of an algorithm in running text, not a box
            n = int(m.group(1))
            if n in found and (found[n][2] >= code or (lo, hi) == (0, width) and two_col):
                continue
            base = min(l[0] for l in take)
            body_text = "\n".join("  " * max(0, min(8, round((l[0] - base) / 9))) + l[4] for l in take)
            found[n] = (page_no, f"{text}\n{body_text}", code)
    return {n: v[:2] for n, v in found.items()}
