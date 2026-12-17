"""Model-free arithmetic check of a generated answer: recompute products written as "a [unit] × b [unit] × c = d"
and replace d when it is off by more than 0.5% (the model multiplies badly: sample_09's 137 × 111 × 40.5 came out as
"about 617,000" instead of 615,883.5). Only ×, x, *, · chains of plain numbers are touched (no "/", which is ambiguous
with units such as l/s, and nothing with powers of ten).

v107 fixes versus v106:
  * Unit exponents are not multiplicands (`2 m2 x 3 m2` stays 6, not 24).
  * Zero / non-finite products are left alone (no ZeroDivisionError).
  * Later restatements of the wrong result are replaced as whole numbers, not last digit groups.

    python optimizer/arith_check.py "137 m × 111 m × 40.5 m = 617,000 m³"
"""
import math
import re

# thousands may be grouped with commas or (thin) spaces: "410,589", "410 589", "410 589" (sample_09 wrote "410 419")
_NUM = r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:[   ]\d{3})+(?![\d.])|\d+(?:\.\d+)?'
_UNIT = r'(?:\s*(?:[a-zA-Zµμ°%]{1,4}[²³]?(?:\^?\d)?))?'
_OP = r'\s*[×x\*·]\s*'
_CHAIN = re.compile(rf'(?<![\w.^])((?:(?:{_NUM}){_UNIT}{_OP})+(?:{_NUM}){_UNIT})\s*(=|≈|~)\s*(?:about\s+|approximately\s+|roughly\s+)?({_NUM})')


def _f(s):
    return float(re.sub(r'[,\s  ]', '', s))


def _fmt(v, like):
    decimals = len(like.split('.')[1]) if '.' in like else 0
    if decimals == 0 and abs(v - round(v)) > 1e-9 and abs(v) < 1e6:
        decimals = 1
    s = f'{v:,.{decimals}f}' if re.search(r'[,\s  ]', like) else f'{v:.{decimals}f}'
    return s


def check(text: str) -> tuple[str, list[str]]:
    fixes = []
    replacements = []

    def repl(m):
        chain, op, result = m.group(1), m.group(2), m.group(3)
        if re.match(r'\s*,\s?\d', m.string[m.end():m.end() + 4]):
            return m.group(0)  # "615, 166.5": the number continues ambiguously; do not splice (sample_09 garble)
        if re.search(r'10\s*\^|10[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]|e[-+]?\d', chain):
            return m.group(0)
        # Split on operators first so unit exponents (m2, cm2) are not treated as factors.
        nums = [re.match(rf'\s*({_NUM})', factor).group(1) for factor in re.split(_OP, chain)]
        if len(nums) < 2:
            return m.group(0)
        value = math.prod(_f(n) for n in nums)
        written = _f(result)
        tol = 0.02 if op in ('≈', '~') else 0.005
        if not math.isfinite(value) or value == 0 or written == 0 or abs(value - written) / abs(value) <= tol:
            return m.group(0)
        new = _fmt(value, result)
        replacements.append((result, new))
        fixes.append(f'{chain} {op} {result} -> {new}')
        return m.group(0)[:m.start(3) - m.start(0)] + new + m.group(0)[m.end(3) - m.start(0):]

    out = _CHAIN.sub(repl, text)
    # the same wrong value restated later ("Answer: 410 419 m³") gets the corrected value too
    for old, new in replacements:
        if len(re.sub(r'\D', '', old)) >= 3:
            out = re.sub(r'(?<![\d.,])' + re.escape(old) + r'(?![\d.,])', new, out)
    return out, fixes


if __name__ == '__main__':
    import sys
    tests = sys.argv[1:] or ['137 m × 111 m × 40.5 m = 617,000 m³', 'V = 137 m × 111 m × 40.5 m = 615883.5 m^3',
                             'about 137 × 111 × 27 ≈ 410,000 m³', 'flow 97.5 l/s × 0.02 = 1.95 l/s', '2.4 × 10^10 n/cm2/s = 5',
                             'Table 3 x 4 = 12', '0.693 x 53 = 2', '2 m2 x 3 m2 = 6 m4',
                             '137 m x 111 m x 40.5 m = 410 419 m3. Answer: 410 419 m3']
    for t in tests:
        out, fx = check(t)
        print(f'{t!r}\n  -> {out!r} {fx}')
