"""Term-relation dictionary mined from the corpus itself (no network, no LLM).

Relations, each with the documents it was found in:
  acronym   "Impurity Control System (ICS)" -> ICS = Impurity Control System
            (Schwartz & Hearst 2003 abbreviation-definition algorithm)
  alias     "X, also known as Y" / "X (also called Y)" / "X, i.e., Y" / "X, or Y,"
  isa       "X is a Y" / "X is an Y" (short noun phrases only)
  related   terms that co-occur as tags/keyphrases of the same papers (computed on demand)

General dictionaries such as WordNet do not contain the domain's acronyms and part names, which are
exactly what questions hinge on, so the dictionary is built from the documents that will be searched.
"""

import re
import zlib
from collections import Counter, defaultdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS terms (
    term     TEXT NOT NULL,      -- lower-cased lookup key (e.g. "ics")
    surface  TEXT NOT NULL,      -- as written (e.g. "ICS")
    relation TEXT NOT NULL,      -- acronym | alias | isa
    target   TEXT NOT NULL,      -- e.g. "Impurity Control System"
    paper_id INTEGER NOT NULL,
    count    INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (term, relation, target, paper_id)
);
CREATE INDEX IF NOT EXISTS idx_terms_term ON terms(term);
"""

_PAREN = re.compile(r"([^()]{3,160}?)\s*\(\s*([^()]{2,60}?)\s*\)")
_ACRONYM = re.compile(r"^[A-Za-z][A-Za-z0-9\-/&\.]{1,11}$")
_ALIAS = [
    re.compile(r"\b([A-Z][\w\-]*(?:\s+[\w\-]+){0,5}),?\s+(?:also\s+)?(?:known|referred\s+to)\s+as\s+(?:the\s+)?([\w\-]+(?:\s+[\w\-]+){0,5})", re.I),
    re.compile(r"\b([\w\-]+(?:\s+[\w\-]+){0,4})\s+\((?:also\s+)?(?:called|named|termed)\s+([^()]{2,60})\)", re.I),
    re.compile(r"\b([\w\-]+(?:\s+[\w\-]+){0,4}),\s+i\.e\.,?\s+([\w\-]+(?:\s+[\w\-]+){0,5})", re.I),
]
_ISA = re.compile(r"\b(?:The\s+)?([A-Z][\w\-]{1,30}(?:\s+[A-Z][\w\-]{1,30}){0,3})\s+is\s+an?\s+((?:[\w\-]+\s+){0,5}[\w\-]+)")
_STOP = set("a an the of for and or in on to with by from at as is are was were be this that which".split())


def _best_long_form(short: str, candidate: str) -> str | None:
    """Schwartz & Hearst: shortest suffix of `candidate` whose characters cover the acronym, right to left."""
    s, l = short.lower(), candidate.lower()
    si, li = len(s) - 1, len(l) - 1
    while si >= 0:
        c = s[si]
        if not c.isalnum():
            si -= 1
            continue
        while li >= 0 and (l[li] != c or (si == 0 and li > 0 and l[li - 1].isalnum())):
            li -= 1
        if li < 0:
            return None
        si -= 1
        li -= 1
    start = l.rfind(" ", 0, li + 1) + 1
    long_form = candidate[start:].strip(" ,;:")
    words = long_form.split()
    if not words or len(words) > min(len(short) + 5, len(short) * 2) or long_form.lower() == short.lower():
        return None
    return long_form


_HYPHEN_BREAK = re.compile(r"(\w)- (?=[a-z])")      # "scatter- ing" (PDF line-break hyphenation)
_PRONOUN_START = re.compile(r"^(?:we|it|they|this|these|that|which|our|its|their|there|here)\b", re.I)
_TRAILING_STOP = re.compile(r"(?:\s+(?:a|an|the|of|for|and|or|in|on|to|with|by|from|at|as|that|which|is|are|n))+$", re.I)


def _clean(phrase: str) -> str:
    return _TRAILING_STOP.sub("", " ".join(phrase.split()).strip(" ,;:.")).strip()


def _plausible(phrase: str, max_words: int = 7) -> bool:
    words = phrase.split()
    return 1 <= len(words) <= max_words and not _PRONOUN_START.match(phrase) and phrase.lower() not in _STOP


def norm_key(phrase: str) -> str:
    """Grouping key: case, hyphens and spaces do not distinguish variants."""
    return re.sub(r"[\s\-]+", "", phrase.lower())


def extract_relations(text: str) -> list[tuple[str, str, str]]:
    """(surface term, relation, target) triples found in one document."""
    text = _HYPHEN_BREAK.sub(r"\1", text)
    out = []
    for m in _PAREN.finditer(text):
        before, inside = m.group(1).strip(), m.group(2).strip()
        if _ACRONYM.match(inside) and any(c.isupper() for c in inside):  # "Long Form (LF)"
            long_form = _best_long_form(inside, before)
            if long_form:
                out.append((inside, "acronym", long_form))
        else:  # "LF (Long Form)"
            last = before.split()[-1] if before.split() else ""
            if _ACRONYM.match(last) and sum(c.isupper() for c in last) >= 2:
                long_form = _best_long_form(last, inside)
                if long_form:
                    out.append((last, "acronym", long_form))
    for pattern in _ALIAS:
        for m in pattern.finditer(text):
            a, b = _clean(m.group(1)), _clean(m.group(2))
            if _plausible(a) and _plausible(b) and norm_key(a) != norm_key(b):
                out.append((a, "alias", b))
                out.append((b, "alias", a))
    for m in _ISA.finditer(text):
        subject, kind = _clean(m.group(1)), _clean(m.group(2))
        if len(kind.split()) >= 2 and _plausible(subject, 4) and _plausible(kind, 6):
            out.append((subject, "isa", kind))
    return out


def mine_terms(db, only_missing: bool = True) -> int:
    """Mine relations from every paper's full text into the `terms` table. Returns relations stored."""
    db.conn.executescript(SCHEMA)
    done = {r[0] for r in db.conn.execute("SELECT DISTINCT paper_id FROM terms")} if only_missing else set()
    stored = 0
    todo = []
    for (paper_id,) in db.conn.execute("SELECT id FROM papers").fetchall():
        if paper_id in done:
            continue
        rows = db.conn.execute("SELECT text_z FROM chunks WHERE paper_id = ? AND kind = 'text' ORDER BY position",
                               (paper_id,)).fetchall()
        todo.append((paper_id, " ".join(zlib.decompress(r[0]).decode("utf-8") for r in rows)))
    relations = None
    if False:  # v93: no fork pool (see main.PARSE_WORKERS)
        try:  # regex mining is CPU-bound and per paper: fork pool, sequential fallback
            import multiprocessing as mp
            import os
            if "fork" in mp.get_all_start_methods():
                pool = mp.get_context("fork").Pool(min(16, max(1, (os.cpu_count() or 2) - 1)))
                try:
                    relations = pool.map_async(extract_relations, [x for _, x in todo], chunksize=4).get(timeout=600)
                    pool.close()
                finally:
                    pool.terminate()
        except Exception as e:
            print(f"[terms] parallel mining unavailable ({e!r}); mining sequentially")
            relations = None
    if relations is None:
        relations = [extract_relations(x) for _, x in todo]
    for (paper_id, _), found in zip(todo, relations):
        counts = Counter(found)
        with db.conn:
            db.conn.executemany(
                "INSERT OR REPLACE INTO terms (term, surface, relation, target, paper_id, count) VALUES (?, ?, ?, ?, ?, ?)",
                [(s.lower(), s, rel, tgt, paper_id, n) for (s, rel, tgt), n in counts.items()])
        stored += len(counts)
    return stored


def lookup(db, term: str) -> dict[str, list[tuple[str, int, list[int]]]]:
    """relation -> [(target, total count, paper ids)] for a term, best-supported first."""
    try:
        rows = db.conn.execute("SELECT relation, target, paper_id, count FROM terms WHERE term = ?",
                               (term.lower().strip(),)).fetchall()
    except Exception:  # DB without a terms table
        return {}
    agg: dict[tuple[str, str], dict] = {}
    for relation, target, paper_id, count in rows:
        entry = agg.setdefault((relation, norm_key(target)), {"target": target, "count": 0, "papers": []})
        entry["count"] += count
        entry["papers"].append(paper_id)
    out: dict[str, list] = defaultdict(list)
    for (relation, _), e in agg.items():
        out[relation].append((e["target"], e["count"], e["papers"]))
    # best supported first: found in more papers, then more mentions
    return {rel: sorted(items, key=lambda x: (-len(x[2]), -x[1]))[:8] for rel, items in out.items()}


def expansions(db, term: str, max_n: int = 2) -> list[str]:
    """Most-supported long forms / aliases of a term (for automatic query expansion)."""
    rel = lookup(db, term)
    return [t for t, _, _ in (rel.get("acronym", []) + rel.get("alias", []))][:max_n]
