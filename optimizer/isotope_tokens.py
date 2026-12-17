"""Canonical isotope tokens for the BM25 keyword index (idea from RaulGhisa's BM25 v2 report: DONES papers write
'7Be' while questions write 'Be7' or 'Be-7', so the keyword index never matched them).

`canon(tok)` maps 'be7', '7be', 'be-7' -> 'be7' (element symbol + mass number) and leaves every other token unchanged.
A token is an isotope only if its element symbol is real and the mass number A is plausible for that element
(Z <= A <= 3Z + 10), which rejects reaction notation such as '2n' in 56Fe(d,2n) and model names such as 'b-52'.
Tokens are renamed in place (never added), so document lengths and every non-isotope query's scores are unchanged.
"""
import re

_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr "
            "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W "
            "Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm").split()
_Z = {s.lower(): z for z, s in enumerate(_SYMBOLS, 1)}
_SYM_FIRST = re.compile(r"^([a-z]{1,2})-?(\d{1,3})(m?)$")   # be7, be-7, co-60, co60m


# Plausibility rules, set after measuring merges over the 594k-token library vocabulary:
#  - mass number A between Z and 3Z+10, and A >= 1.7Z above oxygen (real nuclides; rejects '62nd' -> Nd-62, '20k');
#  - boron excluded ('7b', '8b', '13b' are mostly model sizes, 4,500+ uses);
#  - hydrogen only as tritium ('2h'/'1h' are mostly hours or NMR, 'h2' is hydrogen gas);
#  - carbon only C-11..C-14 ('c6'..'c10' are chain lengths, '6c' temperatures); potassium only K-39..K-43 ('50k').
_ONLY = {"b": set(), "h": {3}, "c": {11, 12, 13, 14}, "k": {39, 40, 41, 42, 43}}


def _ok(sym: str, a: int) -> bool:
    z = _Z.get(sym)
    if z is None or not (z <= a <= 3 * z + 10):
        return False
    if z > 8 and a < 1.7 * z:
        return False
    return a in _ONLY[sym] if sym in _ONLY else True


def canon(tok: str) -> str:
    m = _SYM_FIRST.match(tok)
    if m and _ok(m.group(1), int(m.group(2))):
        return f"{m.group(1)}{int(m.group(2))}{m.group(3)}"
    m = re.match(r"^(\d{1,3})([a-z]{1,3})$", tok)
    if m:
        a, rest = int(m.group(1)), m.group(2)
        # '54mn' is manganese-54, '58mco' is metastable cobalt-58: try the plain symbol first, then 'm' + symbol
        if _ok(rest, a):
            return f"{rest}{a}"
        if rest.startswith("m") and _ok(rest[1:], a):
            return f"{rest[1:]}{a}m"
    return tok


if __name__ == "__main__":
    tests = ["be7", "7be", "be-7", "co-60", "60co", "co60", "58mco", "li-6", "6li", "h-3", "3h", "2n", "3n", "d",
             "56fe", "fe-56", "b-52", "f-35", "u-235", "235u", "therms-900", "rq-kmeans", "zerodiff", "ifmif-dones",
             "h2", "co2", "2d", "3d", "in", "be", "1h", "4he", "he-4", "mn-54", "54mn", "41ar", "ar-41", "w-181"]
    for t in tests:
        print(f"{t:>12} -> {canon(t)}")


def variants(tok: str) -> list[str]:
    """Other spellings of an isotope token ('be7' -> ['7be', 'be-7']); [] for any non-isotope token. Used to expand
    the QUERY only, so documents, the vocabulary and every IDF stay exactly as before."""
    c = canon(tok)
    m = re.match(r"^([a-z]{1,2})(\d{1,3})(m?)$", c)
    if not m or not _ok(m.group(1), int(m.group(2))):
        return []
    sym, a, meta = m.groups()
    forms = [f"{sym}{a}{meta}", f"{a}{meta}{sym}", f"{sym}-{a}{meta}"]
    return [f for f in dict.fromkeys(forms) if f != tok]
