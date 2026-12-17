r"""Model-free checker for the arithmetic in LLM answers.

``check(text)`` finds "expression = result" chains in an answer, recomputes them, and rewrites a written result
that is wrong, in the answer's own style (digit grouping, decimals, ``× 10⁻⁷`` / ``10^-7`` / ``e-7`` notation), plus
later restatements of the same wrong value. It also checks unit conversions such as ``125 mA = 1.25 × 10⁻⁴ A``.

What it reads
  * plain text, Unicode (``×``, ``·``, ``−``, ``–``, superscripts ``10⁻⁷``, ``m²``) and LaTeX (``\frac``, ``\sqrt``,
    ``\times``, ``\cdot``, ``\mathrm``, ``\( \)``, ``$$``), through a character-mapped plain view;
  * ``+ − × ÷ /``, powers, parentheses, ``ln log exp sqrt √``, ``π``;
  * numbers with thousands separators (``615,883.5``, ``615 883.5``), powers of ten (``2.4 × 10^10``, ``5.0E-4``),
    and units after numbers (``m``, ``days⁻¹``, ``N/C``, ``A m^-2``).

When a result counts as right
  * within 0.05% for ``=`` and 2% for ``≈`` / ``~``, or within half a unit of its last written digit
    (``≈ 0.013`` for 0.01307 is fine; ``= 617,000`` for 615,883.5 is not: three significant digits give 616,000);
  * a literal is checked only against the expression just before it, never against an older step of the chain.

What it never touches (it prefers missing an error to breaking a right answer)
  * anything glued to a variable (``2q/m0``, ``ε0 (4/9)``, ``= 6 ε0``) or multiplied by a number in front
    (``-300 ln(0.24)``); percentages; a result whose unit is not among the expression's units (``2 km × 3 = 6000 m``);
  * a literal followed by more maths; ``-`` without spaces (``10-20`` is a range); list bullets (``- 311 / 5.73``);
  * the steps of a chain that disagree with each other (only the last literal against its own step is checked).

    >>> check("137 m × 111 m × 40.5 m = 627,000 m³")[0]
    '137 m × 111 m × 40.5 m = 615,883.5 m³'
"""
import math
import re

# thousands may be grouped with commas or (thin) spaces: "410,589", "410 589", "410 589" (sample_09 wrote "410 419")
_NUM = r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:[ \u2009\u202f]\d{3})+(?:\.\d+)?(?!\d)|\d+(?:\.\d+)?|\.\d+'
_SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺·', '0123456789-+.')
_SUPCH = '⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺'
# exponent brackets must balance: "10^9)" inside \frac{..}{8.99 \times 10^9} must not take the closing parenthesis
_EXPN = r'[-+−]?\d+(?:\.\d+)?'
_EXPB = rf'(?:\{{\s*{_EXPN}\s*\}}|\(\s*{_EXPN}\s*\)|\{{\(\s*{_EXPN}\s*\)\}}|{_EXPN})'
_SUPNUM = '[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+'  # a superscript exponent has digits ("s⁻" alone is not one)
_EXPO = rf'(?:\^\s*{_EXPB}|{_SUPNUM})'
# a plain number with an optional power-of-ten tail: "1.52 × 10⁻⁷", "2.4 x 10^10", "5.0E-4", "5.44 \times 10^{-8}"
_POW10 = rf'(?:\s*(?:[×x\*·]|\\times|\\cdot)\s*10{_EXPO})'
_SCI = re.compile(rf'({_NUM})(?:({_POW10})|([eE][-+−]?\d+)(?![\w.]))?')
_BARE10 = re.compile(rf'(?<![\w.^])10({_EXPO})')

_UNITS = set('''m cm mm km nm um µm μm pm s ms us µs μs ns h hr hrs min d day days y yr yrs year years week weeks month
months g kg mg µg t W kW MW GW TW mW J kJ MJ GJ Wh kWh MWh GWh eV keV MeV GeV TeV Bq kBq MBq GBq TBq Ci mCi Sv mSv µSv
μSv Gy mGy kGy MGy Pa kPa MPa GPa bar mbar atm Torr K A mA µA μA kA V kV MV T mT Hz kHz MHz GHz l L ml mL dl m3 n p sr
mol mmol dpa fpy b mb barn barns C µC μC N kN rpm rev fps FPS FLOPs GFLOPs TFLOPs ops params tokens iter iters
epoch epochs pixels px dB EUR USD € $ °C °F deg rad'''.split())
_UNIT_TOKEN = r'(?:[a-zA-Zµμ°€$]{1,7})'
# unit exponents: "m^2", "m^(-2)" -- brackets balanced, or "m^2)" in \frac{..m^2}{..} takes the fraction's bracket
_UNIT_EXP = rf'(?:[{_SUPCH}]+|\^\s*(?:\(\s*[-+−]?\d\s*\)|\{{\s*[-+−]?\d\s*\}}|[-+−]?\d)|[23](?![\d.])|-[123](?![\d.]))?'
_UNIT_RE = re.compile(rf'[ \t]{{0,3}}({_UNIT_TOKEN}{_UNIT_EXP}(?:(?:/|·|\s)(?:{_UNIT_TOKEN}){_UNIT_EXP})*)')
_EQ = re.compile(r'\s*(=|≈|≃|~)\s*(?:about\s+|approximately\s+|roughly\s+|approx\.\s+)?')
_FUNCS = {'ln': math.log, 'log': math.log10, 'log10': math.log10, 'exp': math.exp, 'sqrt': math.sqrt, '√': math.sqrt}
_VAR = re.compile(r'(?:[A-Za-z\u0370-\u03ff](?:_?[\w{}]{0,3})?|\\[a-zA-Z]+)$')  # q, m0, ε0, V_0, \frac
# short English words that look like variables but never multiply the number after them: "is 125 mA = ..." was
# skipped as if "is" were a variable
_WORDS = frozenset('a an as at be by do if in is it of on or so to up we and are but can for has its per the was '
                   'get got use yes'.split())


def _f(s):
    return float(re.sub(r'[,\s\u2009\u202f]', '', s))


def _expo(s):
    s = s.translate(_SUP).replace('−', '-')
    return float(re.sub(r'[\^{}()\s]', '', s))


def _base_unit(u):
    u = re.sub(rf'[{_SUPCH}]+|\^.*|[23]$|-[123]$', '', u)
    return u[:-1] if len(u) > 3 and u.endswith('s') and u[:-1] in _UNITS else u


class _Tok:
    __slots__ = ('kind', 'val', 'start', 'end', 'text', 'units')

    def __init__(self, kind, val, start, end, text, units=()):
        self.kind, self.val, self.start, self.end, self.text, self.units = kind, val, start, end, text, units


def _units_at(text, i):
    """Known unit words right after a number ("m", "days⁻¹", "s/day", "A m^-2"); returns (end, base units)."""
    m = _UNIT_RE.match(text, i)
    if not m:
        return i, ()
    parts = re.split(r'/|·|\s', m.group(1))
    bases = []
    end = m.start(1)
    pos = m.start(1)
    for part in parts:
        b = _base_unit(part)
        if b not in _UNITS:
            break
        pos = text.index(part, pos) + len(part)
        end = pos
        bases.append(b)
    if not bases:
        return i, ()
    return end, tuple(bases)


def _tokenize(text):
    toks, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        m = _EQ.match(text, i)
        if m and m.group(1):
            toks.append(_Tok('eq', m.group(1), i, m.end(), m.group(0)))
            i = m.end()
            continue
        m = _SCI.match(text, i)
        if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in '_.^')):
            j = m.end()
            try:  # "10^{1919}" or 999⁹⁹⁹ overflow a float: not a usable number, read as text
                v = _f(m.group(1))
                if m.group(2):
                    v *= 10 ** _expo(re.search(_EXPO, m.group(2)).group())
                elif m.group(3):
                    v *= 10 ** float(m.group(3)[1:].replace('−', '-'))
                if m.group(2) is None and m.group(3) is None:  # plain number: a superscript right after it is a power
                    p = re.match(_SUPNUM, text[j:])
                    if p and m.group(1) != '10':
                        v **= _expo(p.group())
                        j += p.end()
                if not math.isfinite(v):
                    raise OverflowError
            except (OverflowError, ValueError):
                toks.append(_Tok('other', None, i, m.end(), text[i:m.end()]))
                i = m.end()
                continue
            ue, units = _units_at(text, j)
            toks.append(_Tok('num', v, i, j, text[i:j], units))
            i = ue
            continue
        m = _BARE10.match(text, i)
        if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in '_.^')):
            try:
                val = 10 ** _expo(m.group(1))
            except OverflowError:
                toks.append(_Tok('other', None, i, m.end(), m.group(0)))
                i = m.end()
                continue
            toks.append(_Tok('num', val, i, m.end(), m.group(0)))
            i, units = _units_at(text, m.end())
            toks[-1].units = units
            continue
        # "-" and the en dash "–" are minus only with spaces around ("10-20" is a range); "14.731 – 1 = 13.731"
        # is a subtraction (unread, a corrected numerator next to an uncorrected denominator turned $804.6 into $344)
        m = re.match(r'\\times|\\cdot|\\div|[×\*·÷/+−]|x(?=\s*[\d(.])|[-–](?=\s)', text[i:])
        if m and m.group() in '-−–' and re.search(r'(?:^|\n)[ \t]*$', text[:i]):
            toks.append(_Tok('other', None, i, i + 1, m.group()))  # "- 311 / 5.73": a list bullet, not a minus
            i += 1
            continue
        if c == '-' and re.match(r'-[\d.(]', text[i:]) and toks and toks[-1].kind in ('eq', 'lp', 'op') \
                and (i == 0 or not text[i - 1].isalnum()):
            toks.append(_Tok('op', '-', i, i + 1, '-'))  # "≈ -4.77", "(-2)": a sign (negative results were never checked)
            i += 1
            continue
        if m and (m.group() not in '-–' or (i > 0 and text[i - 1].isspace())):
            op = {'×': '*', 'x': '*', '·': '*', '\\times': '*', '\\cdot': '*', '÷': '/', '\\div': '/', '−': '-',
                  '–': '-'}.get(m.group(), m.group())
            toks.append(_Tok('op', op, i, i + m.end(), m.group()))
            i += m.end()
            continue
        if c == '^':
            m = re.match(rf'\^\s*({_EXPB})', text[i:])
            if m:
                toks.append(_Tok('pow', _expo(m.group(1)), i, i + m.end(), m.group()))
                i += m.end()
            else:
                toks.append(_Tok('op', '^', i, i + 1, '^'))
                i += 1
            continue
        m = re.match(_SUPNUM, text[i:])
        if m:
            toks.append(_Tok('pow', _expo(m.group()), i, i + m.end(), m.group()))
            i += m.end()
            continue
        if c in '({':
            toks.append(_Tok('lp', c, i, i + 1, c))
            i += 1
            continue
        if c in ')}':
            toks.append(_Tok('rp', c, i, i + 1, c))
            i += 1
            continue
        m = re.match(r'(ln|log10|log|exp|sqrt)(?=\s*\()|√', text[i:])
        if m and (i == 0 or not text[i - 1].isalpha()):
            toks.append(_Tok('fn', m.group(), i, i + m.end(), m.group()))
            i += m.end()
            continue
        m = re.match(r'\\[a-zA-Z]+|[\w\u0370-\u03ff]+|.', text[i:])
        toks.append(_Tok('other', None, i, i + m.end(), m.group()))
        i += m.end()
    return toks


class _Parser:
    """Recursive descent over math tokens: expr := term (('+'|'-') term)*; term := unary (('*'|'/') unary)*;
    unary := '-' unary | power; power := atom ('^' unary | pow)*; atom := num | '(' expr ')' | fn '(' expr ')'."""

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self, kind=None, val=None):
        if self.i < len(self.t):
            tok = self.t[self.i]
            if (kind is None or tok.kind == kind) and (val is None or tok.val in val):
                return tok
        return None

    def take(self):
        self.i += 1
        return self.t[self.i - 1]

    def expr(self):
        v = self.term()
        while self.peek('op', '+-'):
            v = v + self.term() if self.take().val == '+' else v - self.term()
        return v

    def term(self):
        v = self.unary()
        while self.peek('op', ('*', '/')):
            op = self.take().val
            r = self.unary()
            v = v * r if op == '*' else v / r
        return v

    def unary(self):
        if self.peek('op', '-'):
            self.take()
            return -self.unary()
        return self.power()

    def power(self):
        v = self.atom()
        while True:
            if self.peek('pow'):
                v = v ** self.take().val
            elif self.peek('op', ('^',)):
                self.take()
                v = v ** self.unary()
            else:
                return v

    def atom(self):
        tok = self.peek()
        if tok is None:
            raise ValueError('end')
        if tok.kind == 'num':
            return self.take().val
        if tok.kind == 'lp':
            self.take()
            v = self.expr()
            if not self.peek('rp'):
                raise ValueError('paren')
            self.take()
            return v
        if tok.kind == 'fn':
            fn = _FUNCS[self.take().val]
            return fn(self.atom())
        raise ValueError(tok.kind)


def _segments(toks):
    """Split the token stream into runs of maths tokens separated by '='/'≈'; each run is (tokens, preceded_by_eq,
    followed_by_eq). Runs touching a variable or other non-maths token are marked unusable."""
    runs, cur = [], []
    for k, tok in enumerate(toks):
        if tok.kind in ('num', 'op', 'pow', 'lp', 'rp', 'fn'):
            if tok.kind in ('num', 'lp', 'fn') and cur and cur[-1][1].kind in ('num', 'rp', 'pow'):
                runs.append(cur)  # "15,207 m²\n15,207 × 40.5": no operator between, so a new expression starts
                cur = []
            cur.append((k, tok))
            continue
        if cur:
            runs.append(cur)
        cur = []
        runs.append([(k, tok)])
    if cur:
        runs.append(cur)
    return runs


def _value(seg):
    p = _Parser(seg)
    v = p.expr()
    if p.i != len(seg):
        raise ValueError('trailing')
    return v


def _decimals(s):
    m = re.match(rf'({_NUM})', s.strip())
    num = m.group(1) if m else s
    return len(num.split('.')[1]) if '.' in num else 0


def _halfulp(tok):
    """Half a unit of the last written digit, relative to the written value."""
    m = _SCI.match(tok.text)
    mant = _f(m.group(1))
    dec = _decimals(m.group(1))
    if mant == 0:
        return 1.0
    if m.group(1) and re.search(r'(?<![.\d])\d{1,3}(?:,\d{3})*$', m.group(1)) and dec == 0 and mant >= 1000:
        # "about 617,000": trailing zeros of a rounded integer are not significant
        digits = re.sub(r'\D', '', m.group(1))
        sig = len(digits.rstrip('0')) or 1
        return 0.5 * 10 ** (len(digits) - sig) / mant
    return 0.5 * 10 ** -dec / mant


def _fmt(v, tok):
    """Write v in the style of the written result (decimals, digit grouping, power-of-ten notation)."""
    m = _SCI.match(tok.text)
    like = m.group(1)
    dec = _decimals(like)
    if m.group(2) or m.group(3):
        dec = max(dec, 2)  # at least three significant digits: "≈ 2 × 10^5" for 2.48e5 would be 19% off
        e = math.floor(math.log10(abs(v)))
        mant = v / 10 ** e
        if round(abs(mant), dec) >= 10:
            mant, e = mant / 10, e + 1
        if m.group(2):
            old = re.search(_EXPO, m.group(2)).group()
            if old[0] in _SUPCH:
                ex = str(e).translate(str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻'))
            else:
                inner = str(e) if '−' not in old else str(e).replace('-', '−')
                ex = re.sub(r'[-+−]?\d+(?:\.\d+)?', inner, old, count=1)
            # the base "10" is the first one after the operator: in " × 10^-10" the last "10" is the exponent
            base = re.match(r'\s*(?:[×x\*·]|\\times|\\cdot)\s*10', m.group(2)).group()
            return f'{mant:.{dec}f}' + base + ex
        return f'{mant:.{dec}f}' + m.group(3)[0] + str(e)
    # Significant digits, not decimal places: at least three, or as many as were written. Copying the decimals
    # lost precision when the value changes magnitude ("15.5" -> "1.5" for 1.5465, "0.00114" -> "0.00011").
    if dec == 0:  # an integer was written ("= 617,000", "= 2")
        if abs(v - round(v)) > 1e-9 and abs(v) < 1e6:
            dec = 1
        if 0 < abs(v) < 1:
            dec = max(dec, 2 - math.floor(math.log10(abs(v))))
    else:
        sig = max(3, len(re.sub(r'\D', '', like).lstrip('0')))
        dec = max(0, sig - 1 - math.floor(math.log10(abs(v))))
    grouped = re.search(r'\d[,\s\u2009\u202f]\d{3}', like)
    s = f'{v:,.{dec}f}' if grouped else f'{v:.{dec}f}'
    if grouped and ',' not in like:
        sep = re.search(r'\d([\s\u2009\u202f])\d{3}', like).group(1)
        s = s.replace(',', sep)
    return s


_LATEX_DROP = re.compile(r'\\(?:left|right|big|Big|bigg|Bigg|displaystyle)\b|\$|\\[()\[\]]')  # \( \) \[ \]: maths delimiters
_LATEX_SPACE = re.compile(r'\\[,;:! ]|~')
_LATEX_WRAP = re.compile(r'\\(?:mathrm|text|textrm|mathbf|mathit|operatorname|rm)\s*\{')
_LATEX_WORD = {'\\approx': '≈', '\\simeq': '≈', '\\sim': '~', '\\ln': 'ln', '\\log': 'log', '\\exp': 'exp',
               '\\pi': '(3.141592653589793)', '\\%': '%', '\\mu': 'µ'}  # \times \cdot \div: read by the tokenizer


def _latex_view(text):
    """Plain-maths view of LaTeX answers ("\\frac{4.4\\,\\mathrm{N}}{150} = 0.0293" -> "((4.4 N)/(150)) = 0.0293"),
    with idx[i] = position in text of view[i] (-1 for inserted characters). Returns None when there is no LaTeX."""
    if '\\' not in text and '$' not in text and 'π' not in text:
        return None
    out, idx = [], []

    def emit(s, pos):
        out.extend(s)
        idx.extend([pos] * len(s) if pos < 0 else range(pos, pos + len(s)))

    def group(i):
        """End of the {...} group starting at text[i] == '{' (index after the closing brace), or -1."""
        depth = 0
        for j in range(i, len(text)):
            depth += text[j] == '{'
            depth -= text[j] == '}'
            if depth == 0:
                return j + 1
        return -1

    def walk(i, end):
        while i < end:
            c = text[i]
            m = re.match(r'\\[dt]?frac\s*\{', text[i:end])
            if m:
                a0 = i + m.end() - 1
                a1 = group(a0)
                if a1 > 0 and a1 < end and text[a1] == '{':
                    b1 = group(a1)
                    if b1 > 0:
                        emit('((', -1); walk(a0 + 1, a1 - 1); emit(')/(', -1); walk(a1 + 1, b1 - 1); emit('))', -1)
                        i = b1
                        continue
            m = re.match(r'\\sqrt\s*\{', text[i:end])
            if m:
                a0 = i + m.end() - 1
                a1 = group(a0)
                if a1 > 0:
                    emit('sqrt(', -1); walk(a0 + 1, a1 - 1); emit(')', -1)
                    i = a1
                    continue
            m = _LATEX_WRAP.match(text, i, end)
            if m:
                a1 = group(m.end() - 1)
                if a1 > 0:
                    emit(' ', -1); walk(m.end(), a1 - 1)
                    i = a1
                    continue
            m = _LATEX_DROP.match(text, i, end)
            if m:
                i = m.end()
                continue
            m = _LATEX_SPACE.match(text, i, end)
            if m:
                emit(' ', -1)
                i = m.end()
                continue
            m = re.match(r'\\[a-zA-Z]+|\\%', text[i:end])
            if m and m.group() in _LATEX_WORD:
                w = _LATEX_WORD[m.group()]
                emit(w, -1 if len(w) != len(m.group()) else i)
                i += m.end()
                continue
            if c == 'π':
                emit('(3.141592653589793)', -1)
                i += 1
                continue
            emit(c, i)
            i += 1

    walk(0, len(text))
    return ''.join(out), idx


def _find_fix(text):
    """First wrong literal result in text, as (start, end, new_text, description), or None. LaTeX answers are checked
    on their plain view; a fix is mapped back only when the result is written identically in the original."""
    view = _latex_view(text)
    if view is not None:
        plain, idx = view
        fix = _find_fix_plain(plain)
        if fix is None:
            return None
        s, e, new, desc = fix
        pos = idx[s:e]
        if -1 in pos or pos != list(range(pos[0], pos[0] + len(pos))) or text[pos[0]:pos[-1] + 1] != plain[s:e]:
            return None
        return pos[0], pos[-1] + 1, new, desc
    return _find_fix_plain(text)


def _find_fix_plain(text):
    toks = _tokenize(text)
    runs = _segments(toks)
    # chains: math run, eq, math run, eq, ...
    i = 0
    while i < len(runs):
        chain, j = [], i
        while j < len(runs):
            run = runs[j]
            # a run of brackets only (the ")" of a label such as "(a) = 12.3 nm") does not start a chain
            if run[0][1].kind in ('other', 'eq') or not any(t.kind in ('num', 'fn') for _, t in run):
                break
            chain.append(run)
            if j + 1 < len(runs) and runs[j + 1][0][1].kind == 'eq':
                j += 2
            else:
                j += 1
                break
        if len(chain) >= 2:
            fix = _check_chain(text, toks, chain, runs, i, j)
            if fix:
                return fix
        i = max(j, i + 1)
    return None


def _check_chain(text, toks, chain, runs, i, j):
    first_k = chain[0][0][0]
    # a chain glued to a variable or to an operator on its left ("λ (per s) × 86,400 = ...", "(2q/m0)1/2 = ...")
    prev = toks[first_k - 1] if first_k > 0 else None
    if prev is not None and prev.kind == 'other':
        gap = text[prev.end:toks[first_k].start]
        if gap == '' and prev.text not in ':,;(':
            return None  # glued: "T1/2 = 53", "(2q/m0)1/2 = ..."
        if _VAR.match(prev.text) and prev.text not in ('a', 'A', 'I') and prev.text.lower() not in _WORDS \
                and len(prev.text) <= 3:
            # "ε0 (4/9) = ..." or "q 2 x 3 = ..." would mean implicit multiplication
            if gap.strip() == '' or gap == ' ':
                return None
    if prev is not None and prev.kind in ('op', 'pow', 'rp'):
        return None
    if prev is not None and prev.kind == 'num' and not re.search(r'[\n;:,]', text[prev.end:toks[first_k].start]):
        return None  # "-300 ln(0.24) ≈ ...": a number in front on the same line multiplies the expression
    if '%' in text[max(0, toks[first_k].start - 2):toks[chain[-1][-1][0]].end + 3]:
        return None
    ref, ref_units, ref_tok = None, set(), None
    for n, run in enumerate(chain):
        seg = [t for _, t in run]
        is_literal = len(seg) == 1 and seg[0].kind == 'num' or (len(seg) == 2 and seg[0].kind == 'op'
                                                                and seg[0].val == '-' and seg[1].kind == 'num')
        if n and len(seg) == 1 and seg[0].kind == 'num' and len(chain[n - 1]) == 1 and chain[n - 1][0][1].kind == 'num':
            fix = _check_conversion(text, chain[n - 1][0][1], seg[0], runs_eq(runs, chain, n))
            if fix:
                return fix
        if not is_literal:
            # Every expression becomes the reference for the literal that follows it. A literal is checked against
            # the NEAREST expression only: in "2*4*12*0.04 = 3.84*8 = 30.72" the "=" chain is not a true equality and
            # 30.72 is right; checking it against the first expression rewrote it to 3.84 (calc set, v134).
            prev_ref = ref
            try:
                ref = _value(seg)
            except (ValueError, ZeroDivisionError, OverflowError):
                ref = None  # an unreadable step: nothing after it is checked against an older one
                continue
            if not math.isfinite(ref) or ref == 0 or not any(t.kind in ('op', 'fn', 'pow') for t in seg):
                ref = None
                continue
            if prev_ref is not None and abs(ref - prev_ref) > 0.02 * max(abs(ref), abs(prev_ref)):
                # two steps that disagree ("(m N_A)/Z = (1.44 × 10⁰)/4 = 3.6": 3.6e5 vs 0.36): which one is right is
                # unknown, so nothing in this chain is rewritten
                return None
            ref_units = {u for t in seg for u in t.units}
            ref_tok = run
            continue
        if ref is None:
            continue  # "84,000,000 = 48,000,000 + 36,000,000": a statement checked from its expression only
        tok = seg[-1]
        neg = len(seg) == 2
        written = -tok.val if neg else tok.val
        last_k = run[-1][0]
        nxt = toks[last_k + 1] if last_k + 1 < len(toks) else None
        after = text[tok.end:tok.end + 4]
        if re.match(r'\s*,\s?\d', after) or re.match(r'\s*%', text[tok.end:]):
            return None  # "615, 166.5" continues ambiguously; percentages are compared on another scale
        if nxt is not None and nxt.kind == 'other' and _VAR.match(nxt.text) and len(nxt.text) <= 3 \
                and nxt.start == _units_at(text, tok.end)[0] + (1 if text[_units_at(text, tok.end)[0]:nxt.start] == ' ' else 0) \
                and not tok.units and nxt.text.lower() not in ('a', 'an', 'at', 'in', 'is', 'of', 'or', 'to', 'on', 'by', 'and', 'for'):
            return None  # "= 2 ε0": the result is an expression in a variable
        if nxt is not None and nxt.kind in ('lp', 'fn'):
            return None
        if tok.units and ref_units and not set(tok.units) <= ref_units:
            return None  # implicit unit conversion ("2 km × 3 = 6000 m")
        op = runs_eq(runs, chain, n)
        # "=" claims the exact value: rounding is covered by the written precision, so only typos are left
        # (15,207 × 40.5 = 615,283.5 is 0.1% off and was accepted by the old 0.5% tolerance)
        tol = 0.02 if op in ('≈', '~', '≃') else 0.0005
        expr_ref, ref = ref, None  # one literal per expression: "42 - 30 = 12 cm = 0.12 m" -- 0.12 m is a conversion
        if (expr_ref < 0) != neg:
            # the sign differs: "-26670 × 0.0033 = 87.8" reports a magnitude (accepted when it matches); never write
            # a value of the opposite sign to the one written
            if abs(abs(written) - abs(expr_ref)) / abs(expr_ref) <= max(tol, _halfulp(tok) * 1.01):
                continue
            continue
        rel = abs(written - expr_ref) / abs(expr_ref)
        if rel <= max(tol, _halfulp(tok) * 1.01):
            continue
        new = _fmt(abs(expr_ref), tok)
        if new == tok.text:
            continue
        return tok.start, tok.end, new, f'{text[ref_tok[0][1].start:ref_tok[-1][1].end]} {op} {tok.text} -> {new}'
    return None


_PREFIX = {'p': 1e-12, 'n': 1e-9, 'µ': 1e-6, 'μ': 1e-6, 'u': 1e-6, 'm': 1e-3, 'c': 1e-2, 'k': 1e3, 'M': 1e6,
           'G': 1e9, 'T': 1e12}
_BASE = {'A': ('A', 1.0), 'V': ('V', 1.0), 'W': ('W', 1.0), 'J': ('J', 1.0), 'eV': ('J', 1.602176634e-19),
         'Hz': ('Hz', 1.0), 'm': ('m', 1.0), 's': ('s', 1.0), 'g': ('g', 1.0), 'Bq': ('Bq', 1.0), 'Gy': ('Gy', 1.0),
         'Sv': ('Sv', 1.0), 'Pa': ('Pa', 1.0), 'C': ('C', 1.0), 'N': ('N', 1.0), 'L': ('L', 1.0), 'l': ('L', 1.0),
         'b': ('b', 1.0), 'barn': ('b', 1.0)}


def _si(unit):
    """'mA' -> ('A', 1e-3), 'MeV' -> ('J', 1.602e-13), 'm' -> ('m', 1); None if not a plain prefixed SI unit."""
    if unit in _BASE:
        return _BASE[unit]
    for base in sorted(_BASE, key=len, reverse=True):
        if unit.endswith(base) and unit[:-len(base)] in _PREFIX:
            dim, f = _BASE[base]
            return dim, f * _PREFIX[unit[:-len(base)]]
    return None


def _check_conversion(text, a, b, op):
    """'125 mA = 1.25 × 10⁻⁴ A': two literals with units of the same dimension that differ only by SI prefix (or
    eV/J) must agree after conversion; the right-hand value is corrected when they do not (the 7B writes milli as
    10⁻⁶ and carries the slip through the whole calculation)."""
    if len(a.units) != 1 or len(b.units) != 1 or a.units == b.units:
        return None
    ua, ub = _si(a.units[0]), _si(b.units[0])
    if not ua or not ub or ua[0] != ub[0] or a.val == 0 or b.val == 0:
        return None
    def powered(tok):  # "cm²", "m^2": an exponent on the unit scales the factor; not handled
        after = text[tok.end:tok.end + 10].split()
        return bool(after) and bool(re.search(r'[⁰¹²³⁴⁵⁶⁷⁸⁹^]|\D[23]$', after[0]))
    if powered(a) or powered(b):
        return None
    want = a.val * ua[1] / ub[1]
    tol = 0.02 if op in ('≈', '~', '≃') else 0.0005
    if abs(b.val - want) / abs(want) <= max(tol, _halfulp(b) * 1.01):
        return None
    new = _fmt(want, b)
    if new == b.text:
        return None
    return b.start, b.end, new, f'{a.text} {a.units[0]} {op} {b.text} {b.units[0]} -> {new}'


def runs_eq(runs, chain, n):
    """The relation written just before chain[n] ('=' or '≈')."""
    k = runs.index(chain[n])
    return runs[k - 1][0][1].val if k > 0 and runs[k - 1][0][1].kind == 'eq' else '='


def _restate_rounded(tail, old, new):
    """'15,207 × 40.5 = 615,283.5 ... approximately 615,284 m³': a later plain number equal to the wrong value at its
    own written precision is the same value rounded, so it gets the corrected value at that precision. Only numbers
    with at least four significant digits ('about 615,000' is a deliberate rounding and is left alone)."""
    try:
        old_v, new_v = _f(old), _f(new)
    except ValueError:
        return tail

    def repl(m):
        s = m.group(0)
        if len(re.sub(r'\D', '', s).strip('0')) < 4:
            return s
        dec = _decimals(s)
        if round(old_v, dec) != _f(s) or round(new_v, dec) == _f(s):
            return s
        out = f'{new_v:,.{dec}f}' if re.search(r'\d,\d{3}', s) else f'{new_v:.{dec}f}'
        return out

    return re.sub(rf'(?<![\d.,]){_NUM}(?![\d])', repl, tail)


def check(text: str) -> tuple[str, list[str]]:
    fixes = []
    out = text
    done = []  # spans already rewritten: never rewrite a value twice
    for _ in range(12):  # one fix at a time, left to right, so a corrected value feeds the next step
        try:
            fix = _find_fix(out)
        except Exception:
            break
        if not fix:
            break
        start, end, new, desc = fix
        if any(start < e and s < end for s, e in done):
            break
        done.append((start, start + len(new)))
        old = out[start:end]
        out = out[:start] + new + out[end:]
        fixes.append(desc)
        # the same wrong value restated later ("Answer: 410 419 m³") gets the corrected value too
        if len(re.sub(r'\D', '', old)) >= 3:
            tail = out[start + len(new):]
            tail = re.sub(r'(?<![\d.,])' + re.escape(old) + r'(?![\d.,])', lambda _: new, tail)  # "\times" stays literal
            tail = _restate_rounded(tail, old, new)
            out = out[:start + len(new)] + tail
    return out, fixes


def fix(text: str) -> str:
    """The answer with wrong results rewritten (``check(text)[0]``)."""
    return check(text)[0]
