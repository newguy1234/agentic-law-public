"""Unit and number normalisation: every common way of writing a quantity maps to one canonical form.

Generated, not hand-listed: SI prefixes x base units x spellings (symbol, singular/plural name, UK/US spelling,
micro as µ/μ/u/"micro"), compound units with "/", "per" or negative exponents, and a few non-SI units used in
DONES and accelerator papers. `find_quantities(text)` returns (value, canonical unit) pairs, so
"98 litres per second", "98 L/s" and "9.8 × 10^1 l s-1" all give (98.0, "L/s").

    python optimizer/units.py "The trap runs at five hundred degrees Celsius, about 0.5 µSv h-1 outside."
"""
import re
import sys

PREFIXES = {'T': ('tera', 1e12), 'G': ('giga', 1e9), 'M': ('mega', 1e6), 'k': ('kilo', 1e3), '': ('', 1.0),
            'c': ('centi', 1e-2), 'm': ('milli', 1e-3), 'µ': ('micro', 1e-6), 'n': ('nano', 1e-9), 'p': ('pico', 1e-12), 'f': ('femto', 1e-15)}
# symbol: (singular name, plural name, extra spellings, prefixes allowed)
BASE = {
    'm': ('metre', 'metres', ['meter', 'meters'], 'kcmµnpf'),
    's': ('second', 'seconds', ['sec', 'secs'], 'mµnpf'),
    'g': ('gram', 'grams', ['gramme', 'grammes'], 'kmµ'),
    'A': ('ampere', 'amperes', ['amp', 'amps'], 'kmµn'),
    'K': ('kelvin', 'kelvins', [], ''),
    'eV': ('electronvolt', 'electronvolts', ['electron volt', 'electron volts', 'electron-volt', 'electron-volts'], 'kMGT'),
    'V': ('volt', 'volts', [], 'kMGmµ'),
    'W': ('watt', 'watts', [], 'kMGmµ'),
    'J': ('joule', 'joules', [], 'kMG'),
    'Hz': ('hertz', 'hertz', [], 'kMGT'),
    'Pa': ('pascal', 'pascals', [], 'kMG'),
    'T': ('tesla', 'teslas', [], 'mµ'),
    'Sv': ('sievert', 'sieverts', [], 'mµn'),
    'Gy': ('gray', 'grays', [], 'kMmµ'),
    'Bq': ('becquerel', 'becquerels', [], 'kMGT'),
    'L': ('litre', 'litres', ['liter', 'liters'], 'mµ'),
    'bar': ('bar', 'bars', [], 'm'),
    'b': ('barn', 'barns', [], 'mµ'),
    'mol': ('mole', 'moles', [], 'mµ'),
}
STANDALONE = {  # canonical: spellings (no prefixes)
    '°C': ['°C', '° C', 'ºC', 'degC', 'deg C', 'degrees Celsius', 'degree Celsius', 'degrees C', 'Celsius', 'centigrade'],
    '°F': ['°F', 'degF', 'degrees Fahrenheit', 'Fahrenheit'],
    '%': ['%', 'percent', 'per cent', 'pct'],
    'dpa': ['dpa', 'displacements per atom'],
    'wppm': ['wppm', 'weight ppm', 'wt ppm', 'wt. ppm'],
    'appm': ['appm', 'atomic ppm'],
    'ppm': ['ppm', 'parts per million'],
    'min': ['min', 'mins', 'minute', 'minutes'],
    'h': ['h', 'hr', 'hrs', 'hour', 'hours'],
    'd': ['d', 'day', 'days'],
    'y': ['y', 'yr', 'yrs', 'year', 'years', 'a'],
    'Torr': ['Torr', 'torr'],
    'atm': ['atm', 'atmosphere', 'atmospheres'],
    't': ['t', 'tonne', 'tonnes', 'metric ton', 'metric tons'],
    'fpy': ['fpy', 'full power year', 'full power years', 'full-power year', 'full-power years'],
    'rad': ['rad', 'radian', 'radians'],
    'n': ['neutrons', 'neutron'],
}
MICRO = ('µ', 'μ', 'u')


def _spellings():
    """(lower-cased or exact spelling, canonical, needs_exact_case) for every simple unit."""
    out = []
    for sym, (single, plural, extra, allowed) in BASE.items():
        for p in allowed + ('' if '' in allowed else '') + '':
            pass
        for p in [''] + list(allowed):
            canon = p + sym
            pname = PREFIXES[p][0]
            symbols = [p + sym] if p != 'µ' else [m + sym for m in MICRO]
            for s in symbols:
                out.append((s, canon, True))          # symbols are case-sensitive (mm vs Mm)
            for name in [single, plural] + extra:
                if len(name) <= 1:
                    continue
                out.append((pname + name, canon, False))
                if pname:
                    out.append((pname + '-' + name, canon, False))
                    out.append((pname + ' ' + name, canon, False))
    out += [('l', 'L', True), ('ml', 'mL', True), ('µl', 'µL', True), ('n', 'n', True)]
    for canon, names in STANDALONE.items():
        for name in names:
            out.append((name, canon, len(name) <= 3 and name not in ('°C', '°F', '%')))
    return out


SPELLINGS = sorted(_spellings(), key=lambda t: -len(t[0]))
_SIMPLE = '|'.join(re.escape(s) for s, _, _ in SPELLINGS)
_LOOKUP_EXACT = {s: c for s, c, exact in SPELLINGS if exact}
_LOOKUP_LOWER = {s.lower(): c for s, c, exact in SPELLINGS if not exact}
_SQUARE = r'(?:\^?\s?2|²|\s*squared)'
_CUBE = r'(?:\^?\s?3|³|\s*cubed)'
_INV = r'(?:\s?\^?\s?[-−–]\s?[123]|⁻¹|⁻²|⁻³)'
_UNIT_TERM = rf'(?:(?:square|cubic)\s+)?(?:{_SIMPLE})(?:{_SQUARE}|{_CUBE})?'
_COMPOUND = rf'(?P<unit>{_UNIT_TERM}(?:\s*(?:/|per|·|\*|\s)\s*{_UNIT_TERM}{_INV}?|{_INV}){{0,3}})'
_NUMBER = (r'(?<![\w.])(?P<num>(?:(?<![\d.]\s)[-−])?(?:\d{1,3}(?:[ ,  ]\d{3})+|\d+)(?:[.,]\d+)?'
           r'(?:\s*(?:×|x|\*|·)\s*10\s*\^?\s*\{?(?P<exp>[-−–]?\s?\d+)\}?|[eE](?P<eexp>[-+]?\d+))?)')
_QUANTITY = re.compile(_NUMBER + r'\s*(?:-\s*|to\s+|–\s*)?' + _COMPOUND + r'(?![A-Za-z])', re.I)
_WORD_NUMBERS = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
                 'eleven': 11, 'twelve': 12, 'fifteen': 15, 'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60,
                 'hundred': 100, 'thousand': 1000, 'million': 1e6, 'billion': 1e9}


def _term(token):
    """(canonical simple unit, power) for one written term such as 'm3', 'square metres', 's-1', 'h⁻¹'."""
    token = token.strip()
    power = 1
    m = re.match(r'^(square|cubic)\s+(.+)$', token, re.I)
    if m:
        power, token = (2 if m.group(1).lower() == 'square' else 3), m.group(2)
    m = re.match(r'^(.+?)\s*(?:\^\s*)?([-−–]?\s*\d|⁻¹|²|³)$', token)
    if m and not (_LOOKUP_EXACT.get(token) or _LOOKUP_LOWER.get(token.lower())):
        exp = m.group(2).replace('⁻¹', '-1').replace('²', '2').replace('³', '3').replace('−', '-').replace('–', '-').replace(' ', '')
        token, power = m.group(1).strip(), power * int(exp)
    m = re.match(r'^(.+?)\s+(squared|cubed)$', token, re.I)
    if m:
        token, power = m.group(1), power * (2 if m.group(2).lower() == 'squared' else 3)
    canon = _LOOKUP_EXACT.get(token) or _LOOKUP_LOWER.get(token.lower())
    return (canon, power) if canon else None


def canonical_unit(text):
    """Canonical form of one written unit expression ('µSv h-1' -> 'µSv/h'), or None if any part is unknown."""
    text = ' '.join(text.strip().split())
    whole = _LOOKUP_EXACT.get(text) or _LOOKUP_LOWER.get(text.lower())
    if whole:   # names containing 'per': 'per cent', 'parts per million', 'displacements per atom'
        return whole
    pieces = re.split(r'\s*(/|\bper\b)\s*', text)
    numerator, denominator = [], []
    inverse = False
    for piece in pieces:
        if piece in ('/', 'per'):
            inverse = True
            continue
        if not piece:
            continue
        # A piece may itself be a product written with spaces or dots: 'µSv h-1', 'n cm-2 s-1', 'mm·mrad'.
        tokens = [x for x in re.split(r'\s*[·*]\s*|\s+(?=[^\s\d^⁻²³-])', piece) if x]
        merged = []
        for tok in tokens:   # rejoin multi-word names ('degrees Celsius', 'electron volts')
            if merged and _term(merged[-1] + ' ' + tok) and not _term(tok):
                merged[-1] += ' ' + tok
            elif merged and _term(merged[-1] + ' ' + tok) and not _term(merged[-1]):
                merged[-1] += ' ' + tok
            else:
                merged.append(tok)
        for tok in merged:
            term = _term(tok)
            if term is None:
                return None
            unit, power = term
            if inverse:
                power = -power
            (numerator if power > 0 else denominator).append(unit + (str(abs(power)) if abs(power) != 1 else ''))
        inverse = False
    if not numerator and not denominator:
        return None
    return ('·'.join(numerator) or '1') + ('/' + '·'.join(denominator) if denominator else '')


def _value(match):
    raw = match.group('num').replace('−', '-').replace('–', '-').replace(' ', '').replace(' ', '').replace(' ', '')
    raw = re.sub(r'[×x*·]10\^?\{?[-+]?\d+\}?$', '', raw, flags=re.I)
    raw = re.sub(r'[eE][-+]?\d+$', '', raw)
    if re.fullmatch(r'-?\d{1,3}(,\d{3})+(\.\d+)?', raw):
        raw = raw.replace(',', '')
    raw = raw.replace(',', '.')
    try:
        value = float(raw)
    except ValueError:
        return None
    exp = match.group('exp') or match.group('eexp')
    if exp:
        value *= 10 ** int(exp.replace('−', '-').replace('–', '-').replace(' ', ''))
    return value


def words_to_numbers(text):
    """'five hundred degrees' -> '500 degrees' (simple cardinal phrases only)."""
    def convert(m):
        total, current = 0, 0
        for w in re.findall(r'[a-z]+', m.group(0).lower()):
            v = _WORD_NUMBERS.get(w)
            if v is None:
                continue
            if v in (100, 1000, 1e6, 1e9):
                current = max(current, 1) * v
                if v >= 1000:
                    total, current = total + current, 0
            else:
                current += v
        return str(int(total + current))
    pattern = r'\b(?:' + '|'.join(_WORD_NUMBERS) + r')(?:[\s-]+(?:and\s+)?(?:' + '|'.join(_WORD_NUMBERS) + r'))*\b'
    return re.sub(pattern, convert, text, flags=re.I)


def find_quantities(text):
    """[(value, canonical unit, matched text)] for every number written with a recognised unit."""
    text = words_to_numbers(text)
    out = []
    for m in _QUANTITY.finditer(text):
        unit = canonical_unit(m.group('unit'))
        value = _value(m)
        if unit and value is not None:
            # a range written with the unit once ('500–600 °C', '2 to 5 mm'): keep the lower end too
            before = re.search(r'(?<![\w.])(\d+(?:[.,]\d+)?)\s*(?:–|-|to)\s*$', text[:m.start()])
            if before:
                out.append((float(before.group(1).replace(',', '.')), unit, before.group(0).strip() + ' ' + m.group(0).strip()))
            out.append((value, unit, m.group(0).strip()))
    return out


def find_quantity_spans(text):
    """[(value, canonical unit, start, end)] with character offsets into `text` (number words are not converted,
    so offsets stay valid)."""
    out = []
    for m in _QUANTITY.finditer(text):
        unit = canonical_unit(m.group('unit'))
        value = _value(m)
        if unit and value is not None:
            out.append((value, unit, m.start(), m.end()))
    return out


def same_quantity(a, b, rel=0.02):
    """Two (value, unit) pairs agree: same canonical unit and values within 2%."""
    (va, ua), (vb, ub) = a[:2], b[:2]
    return ua == ub and (abs(va - vb) <= rel * max(abs(va), abs(vb)) or va == vb)


if __name__ == '__main__':
    for text in sys.argv[1:] or ['98 litres per second', '98 L/s', '9.8 × 10^1 l s-1', '500–600 degrees Celsius', '0.5 µSv h-1',
                                  'five hundred degrees Celsius', '12.1 m3', '49.7 kg/s', '1.2e-3 mSv/h', '40 MeV deuterons', '125 mA']:
        print(f'{text!r:45} -> {find_quantities(text)}')
