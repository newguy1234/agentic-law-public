"""Conservative paper identity cues, separate from topical retrieval relevance.

Only explicit IDs, full titles, and unambiguous title-leading method names can
promote a source. Generic title-word overlap belongs in the retriever.
"""
from collections import defaultdict
from functools import lru_cache
import re
import unicodedata
import weakref
import zlib

_ARXIV = re.compile(r'(?<![\w.])(\d{4}\.\d{4,5}|[a-z][a-z.-]+/\d{7})(?:v\d+)?(?!\w|\.\d)', re.I)
_WORDS = re.compile(r'[a-z0-9]+')
_QUOTES = re.compile(r'["“]([^"”]{3,240})["”]|(?<!\w)[\'‘]([^\'’]{3,240})[\'’](?!\w)')
_GENERIC_NAMES = {'ai','ml','rl','gan','gans','cnn','cnns','rnn','rnns','llm','llms','gpu','cpu',
                  'rf','fel','qa','nlp','pdf','a','an','the','we','our','on','in','towards','toward',
                  'learning','training','stability','control','beam','physics','design','neural',
                  'network','deep','simulation','quantum','review','survey','accelerator','data',
                  'applications','performance','efficient','analysis','theory','novel','high','low',
                  'large','small','using','improving','new'}
_INTRO = re.compile(r'(?i:\b(?:we (?:introduce|present|propose)|this paper (?:introduces|presents|proposes)))\s+'
                    r'(?:(?:a|an|the)\s+[^.!?:]{0,100}?\s+(?:called|named)\s+)?'
                    r'([A-Z][A-Za-z0-9-]{2,})\b')
_CATALOGUES = weakref.WeakKeyDictionary()
_PARENTHESISED = re.compile(r'\(([A-Z][A-Za-z0-9-]{2,})\)')
_TITLE_FILLER = {'a','an','the','of','and','for','in','on','to','with','by','from','via','using'}


def normalize(text):
    return ' '.join(_WORDS.findall(unicodedata.normalize('NFKC', text).casefold()))


def arxiv_ids(text):
    return {m.group(1).casefold() for m in _ARXIV.finditer(text)}


def _name(title):
    # Leading branded tokens: BERT, SqueezeNet, GPT-3, R-FCN, Fashion-MNIST.
    first = re.match(r'^\s*([A-Za-z][A-Za-z0-9.-]*)', title)
    if not first:
        return None
    raw = first.group(1).rstrip('.')
    key = normalize(raw).replace(' ', '')
    acronym = raw.isupper() and len(key) <= 10 and any(c.islower() for c in title[first.end():])
    branded_prefix = title[first.end():].lstrip().startswith(':') and raw[0].isupper()
    distinctive = (branded_prefix or acronym or bool(re.search(r'[a-z][A-Z]|\d', raw))
                   or bool(re.search(r'-[A-Z]{2,}', raw)))
    return key if len(key) >= 3 and key not in _GENERIC_NAMES and distinctive else None


@lru_cache(maxsize=8)
def _index(metadata):
    titles = defaultdict(set)
    ids = defaultdict(set)
    aliases = defaultdict(set)
    _originals = {}
    for source, title, url, declared_aliases in metadata:
        if not source:
            continue
        normalized = normalize(title)
        if normalized:
            titles[normalized].add(source)
            _originals.setdefault(normalized, title)
        for identity in arxiv_ids(source + ' ' + title + ' ' + url):
            ids[identity].add(source)
        alias = _name(title)
        if alias:
            # Duplicate copies of the same title are fine; different titles make
            # an alias ambiguous, so it cannot force either source to the front.
            aliases[alias].add(normalized)
        for alias in declared_aliases:
            if normalized:
                aliases[alias].add(normalized)
    # A method name the title gives in parentheses: "... CounterFactuals (ONB-MACF): ...".
    # Field acronyms also appear this way (LLM, LHC), so keep only longer names
    # that no other title in the catalogue uses.
    for normalized in list(titles):
        for raw in _PARENTHESISED.findall(_originals[normalized]):
            words = normalize(raw)
            alias = words.replace(' ', '')
            if len(alias) < 5 or alias in _GENERIC_NAMES or sum(c.isupper() for c in raw) < 2:
                continue
            if sum(' ' + words + ' ' in ' ' + other + ' ' for other in titles) == 1:
                aliases[alias].add(normalized)
    return titles, ids, aliases


def catalogue(db):
    """Cache explicit self-introduction names from opening text, not citations.

    Existing PaperDB schemas suffice. A normal mention of another method cannot
    identify its citing paper. Mutation invalidation uses SQLite's change count.
    """
    conn = getattr(db, 'conn', None)
    if conn is None:
        return db.list_papers()
    stamp = (conn.total_changes, conn.execute('PRAGMA data_version').fetchone()[0])
    cached = _CATALOGUES.get(db)
    if cached and cached[0] == stamp:
        return cached[1]
    papers = db.list_papers()
    by_id = {p['id']: dict(p, aliases=set()) for p in papers}
    for pid, blob in conn.execute("SELECT paper_id, text_z FROM chunks WHERE kind='text' AND position < 3"):
        if pid not in by_id or not blob:
            continue
        text = zlib.decompress(blob).decode('utf-8', errors='replace')
        for name in _INTRO.findall(' '.join(text.split())):
            # Require a branded/acronym form for a name learned from prose.
            if re.search(r'[a-z][A-Z]|\d', name) or name.isupper():
                alias = normalize(name).replace(' ', '')
                if alias not in _GENERIC_NAMES:
                    by_id[pid]['aliases'].add(alias)
    result = [dict(p, aliases=tuple(sorted(p['aliases']))) for p in by_id.values()]
    _CATALOGUES[db] = (stamp, result)
    return result


def _written_as_names(question):
    """Aliases the question writes as a name rather than as an ordinary word.

    "stable FCMs" must not name a paper titled "STABLE: ...". A mention counts
    when it carries a digit or a capital after its first letter (SimCLR, BERT,
    GPT-3), or is capitalised away from the start of the question (Mamba).
    """
    tokens = re.findall(r'[A-Za-z0-9]+', unicodedata.normalize('NFKC', question))
    names = set()
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            raw = ''.join(tokens[i:i+n])
            if re.search(r'\d', raw) or raw[1:] != raw[1:].lower() or (i > 0 and raw[0].isupper()):
                names.add(raw.casefold())
    return names


def _in_order(words, sequence):
    remaining = iter(sequence)
    return all(word in remaining for word in words)


def match_sources(question, papers):
    metadata = tuple((p.get('source') or '', p.get('title') or '', p.get('url') or '',
                      tuple(p.get('aliases') or ())) for p in papers)
    titles, ids, aliases = _index(metadata)
    matched = set()
    for identity in arxiv_ids(question):
        matched.update(ids.get(identity, ()))
    quoted = {normalize(a or b) for a,b in _QUOTES.findall(question)}
    for title in quoted.intersection(titles):
        matched.update(titles[title])
    # A quoted title is often shortened: "General Purpose Artificial Intelligence
    # Systems: Definition and Taxonomy" for "... Systems (GPAIS): Properties,
    # Definition, Taxonomy, ...". Accept when its content words appear in order
    # in exactly one catalogue title.
    for phrase in quoted.difference(titles):
        content = [w for w in phrase.split() if w not in _TITLE_FILLER]
        if len(content) < 5:
            continue
        found = [title for title in titles if _in_order(content, title.split())]
        if len(found) == 1:
            matched.update(titles[found[0]])
    # A quoted full title can itself mention other methods; those words do not
    # independently name extra papers. Preserve mentions outside that title.
    remaining = _QUOTES.sub(lambda m: ' ' if normalize(m.group(1) or m.group(2)) in titles else m.group(0), question)
    q = normalize(remaining)
    # Consume longer full titles first. A title may contain another paper's
    # title or method name; those nested words are not independent citations.
    # Replace only the matched span, preserving separate mentions elsewhere.
    for title in sorted(titles, key=len, reverse=True):
        if len(title.split()) < 5 or len(title) < 24:
            continue
        if ' ' + title + ' ' not in ' ' + q + ' ':
            continue
        pattern = r'(?<!\S)' + re.escape(title) + r'(?!\S)'
        if re.search(pattern, q):
            matched.update(titles[title])
            q = re.sub(pattern, ' ', q)
    words = q.split()
    # Only join up to three whole tokens for punctuation variants, never match
    # a substring: BERT must not match ALBERT, ColBERT, or BERTology.
    query_names = {''.join(words[i:i+n]) for n in (1,2,3) for i in range(len(words)-n+1)}
    query_names &= _written_as_names(question)
    for alias in query_names.intersection(aliases):
        if len(aliases[alias]) == 1:
            matched.update(titles[next(iter(aliases[alias]))])
    return matched
