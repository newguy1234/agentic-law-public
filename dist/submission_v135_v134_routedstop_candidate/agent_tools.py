"""Tools the base (harness) prompt can rely on, shared by the prompt optimiser and the submission.

Besides semantic search, the toolbox implements Direct Corpus Interaction (DCI; Li et al., 2026,
arXiv:2605.05242): agents do better when they can grep the raw corpus for exact terms, intersect
several weak clues, and peek at the local context around a match, instead of seeing only a fixed
top-k similarity slice. Here those primitives are sandboxed Python over the in-memory corpus
(no shell, no network), and every result is capped so a small model's context does not overflow.

The same schemas, text protocol and parser are used during evolution (Ollama) and at evaluation
time (transformers), so an evolved prompt sees identical tool behaviour in both places.
Tool calls are accepted natively (OpenAI-style JSON) or as one-line text commands.
"""

import json
import re
import zlib

try:  # imported as a top-level module inside the submission, or as submission.agent_tools elsewhere
    import terms as _terms
    from tagging import TAXONOMY
except ImportError:
    from submission import terms as _terms
    from submission.tagging import TAXONOMY

MAX_RESULT_CHARS = 4000  # cap per tool result (DCI's context management: truncate tool outputs)
LINE_CHARS = 220         # documents are split into numbered "lines" of about this length


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_STR = {"type": "string"}
# Native function schemas (OpenAI style). Descriptions match the implementation below exactly.
TOOL_SCHEMAS = [
    _schema("deep_search", "Best-evidence search for a whole question: hybrid keyword + semantic retrieval over all "
                           "documents, re-ranked by a cross-encoder relevance model. Returns the 4 best passages "
                           "(up to 900 characters each) labelled with document ids.",
            {"question": {**_STR, "description": "The full question, in natural language"}}, ["question"]),
    _schema("search_papers", "Hybrid keyword + semantic search over all documents; acronyms in the query are expanded "
                             "with the dictionary (sense chosen from the query's other words). Returns the 3 most "
                             "relevant passages (up to 900 characters each, at most 2 per document) with document ids.",
            {"query": {**_STR, "description": "Topic or question, in natural language"}}, ["query"]),
    _schema("grep", "Case-insensitive regular-expression search over the full text of every document (text is split "
                    "into numbered lines of about 220 characters). Returns the total number of matches and up to 20 "
                    "matching lines (at most 4 per document) as: doc id, line number, title, line text. An invalid "
                    "regex is searched as plain text.",
            {"pattern": {**_STR, "description": "Regex, e.g. 'bypass|by-pass' or '125 ?mA'"}}, ["pattern"]),
    _schema("grep_all", "Documents in which ALL of 2-5 patterns occur (anywhere in the document). Returns up to 12 "
                        "documents with the match count of each pattern and the first line matching the rarest one.",
            {"patterns": {"type": "array", "items": _STR, "description": "2-5 case-insensitive regexes"}}, ["patterns"]),
    _schema("read", "Read consecutive numbered lines of one document (default 30, maximum 60).",
            {"doc_id": {**_STR, "description": "Document id such as D12"},
             "start_line": {"type": "integer", "description": "First line to read (1 = start of the document)"},
             "num_lines": {"type": "integer", "description": "Number of lines, at most 60"}}, ["doc_id", "start_line"]),
    _schema("find_docs", "Documents whose title or tags contain ALL the given words (words of 3+ letters). Returns "
                         "up to 25 documents with their line counts and first tags.",
            {"name": {**_STR, "description": "Words from the title, or a tag"}}, ["name"]),
    _schema("define", "Look up a term in the dictionary mined from the documents themselves: acronym expansions, "
                      "aliases and 'is a' relations, each with how many documents support it and their ids. "
                      "Ambiguous acronyms list up to 4 senses, best supported first.",
            {"term": {**_STR, "description": "Acronym or term exactly as written, e.g. ICS"}}, ["term"]),
    _schema("related", "Tags and keyphrases that co-occur with a term across the documents tagged with it, with "
                       "counts. Useful to find the vocabulary of an unfamiliar topic before searching.",
            {"term": {**_STR, "description": "Term, tag or acronym"}}, ["term"]),
    _schema("search_in", "Hybrid search restricted to paragraphs carrying ALL the given paragraph tags: sections "
                         "(abstract, introduction, background, method, experiment, results, discussion, conclusion, "
                         "appendix, table), content (numbers, equation, table, definition, list) or question types "
                         "(factual, comparative, causal, procedural, predictive). Returns the 3 best paragraphs.",
            {"tags": {"type": "array", "items": _STR, "description": "e.g. [\"results\", \"numbers\"]"},
             "query": {**_STR, "description": "What to search for within those paragraphs"}}, ["tags", "query"]),
    _schema("list_tags", "All topic tags of the collection with document counts, plus the most frequent keyphrases.",
            {}, []),
    _schema("search_tag", "Hybrid search restricted to documents carrying a tag (exact tag, or any tag containing the "
                          "given text). Returns the 3 best passages with document ids.",
            {"tag": {**_STR, "description": "A tag from TAGS, e.g. lithium-target"},
             "query": {**_STR, "description": "What to search for within those documents"}}, ["tag", "query"]),
]

TEXT_PROTOCOL = """

TOOLS (skills). To use tools, reply with one to three command lines, one command per line, and nothing
else; you will then receive the results. Every passage and line in a result is labelled with a document
id such as D12; cite those ids. Results longer than 4000 characters are cut off, so prefer precise queries.

DEEP_SEARCH: <full question>
  What: the strongest single search for a whole question (keyword + semantic retrieval, re-ranked by a
  relevance model). Returns the 4 best passages.
  When: first look-up for most questions, especially when the wording of the question may differ from
  the documents.

SEARCH: <topic or question>
  What: keyword + semantic search; acronyms are expanded automatically (ICS -> its long form, chosen to
  fit your other words). Returns the 3 best passages, at most 2 per document.
  When: a focused sub-topic, a second angle on the question, or the long form of a term.

GREP: <regex>
  What: case-insensitive exact/regex match over the full text of every document. Returns the number of
  matches and up to 20 lines (doc id, line number, title, text).
  When: exact names, acronyms, part numbers, values or units (e.g. GREP: bypass|by-pass, GREP: 53\\.2).
  Short distinctive patterns work best; very common words return too many lines.

GREP_ALL: <regex> && <regex> [&& ...]
  What: documents where ALL 2-5 patterns occur, with per-pattern counts and the first matching line.
  When: combining several clues to find the one document that discusses them together.

READ: <doc_id> <start_line> [num_lines]
  What: consecutive numbered lines of one document (default 30, max 60).
  When: after GREP/GREP_ALL found the right document and line - read around it to get the full
  statement, table or equation (e.g. READ: D12 40 20 reads lines 40-59 of D12).

DEFINE: <term or acronym>
  What: dictionary mined from these documents: expansions, aliases and "is a" relations, each with the
  number of supporting documents and their ids; ambiguous acronyms list up to 4 senses, best
  supported first.
  When: an acronym or name you are unsure about; then search with the right long form.

RELATED: <term>
  What: tags and keyphrases that co-occur with the term across the documents.
  When: you need the vocabulary of an unfamiliar topic to form better queries.

FIND: <title words or tag>
  What: documents whose title or tags contain all the given words (up to 25).
  When: the question names a paper, facility subsystem or method and you want its document id.

SEARCH_TAG: <tag> | <query>
  What: search only within documents carrying that tag (see TAGS). Returns the 3 best passages.
  When: a topic-restricted search, e.g. SEARCH_TAG: lithium-target | flow velocity.

SEARCH_IN: <paragraph tags> | <query>
  What: search only paragraphs that carry ALL the given tags. Every paragraph is tagged with its section
  (abstract, introduction, method, experiment, results, discussion, conclusion, appendix), its content
  (numbers, equation, table, definition, list) and the question types it can answer (factual,
  comparative, causal, procedural, predictive). Returns the 3 best paragraphs. Very fast.
  When: you know where the answer lives, e.g. SEARCH_IN: results, numbers | flow rate of the main loop
  or SEARCH_IN: table | dimensions of the main building or SEARCH_IN: method, equation | weighting.

TAGS:
  What: all topic tags with document counts and the most frequent keyphrases.

When you have enough information, reply with the final answer only (no commands)."""

_COMMANDS = {"DEEP_SEARCH": "deep_search", "SEARCH_TAG": "search_tag", "SEARCH": "search_papers", "GREP_ALL": "grep_all", "GREP": "grep",
             "READ": "read", "FIND": "find_docs", "TAGS": "list_tags", "FIGURES": "search_figures",
             "DEFINE": "define", "RELATED": "related", "SEARCH_IN": "search_in"}
_TEXT_CALL = re.compile(r"^\s*`?(DEEP_SEARCH|SEARCH_TAG|SEARCH_IN|SEARCH|GREP_ALL|GREP|READ|FIND|TAGS|FIGURES|DEFINE|RELATED)\s*:\s*(.*?)`?\s*$",
                        re.IGNORECASE | re.MULTILINE)
_JSON_CALL = re.compile(r"\{[^{}]*\"name\"\s*:\s*\"(\w+)\"[^{}]*\{[^{}]*\}[^{}]*\}", re.DOTALL)


def _text_args(name: str, raw: str) -> dict:
    raw = re.sub(r"\[D\d+\]", "", raw)  # document-id tags are not search terms
    raw = raw.strip().strip("`").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":  # models often quote the argument
        raw = raw[1:-1].strip()
    if name == "grep_all":
        return {"patterns": [p.strip() for p in re.split(r"\s*&&\s*", raw) if p.strip()]}
    if name == "read":
        parts = raw.replace(",", " ").split()
        args = {"doc_id": parts[0] if parts else ""}
        if len(parts) > 1 and parts[1].isdigit():
            args["start_line"] = int(parts[1])
        if len(parts) > 2 and parts[2].isdigit():
            args["num_lines"] = int(parts[2])
        return args
    if name == "grep":
        return {"pattern": raw}
    if name in ("define", "related"):
        return {"term": raw}
    if name == "search_in":
        tags, _, query = raw.partition("|")
        return {"tags": [t.strip() for t in re.split(r"[,;]", tags) if t.strip()], "query": query.strip()}
    if name == "find_docs":
        return {"name": raw}
    if name == "list_tags":
        return {}
    if name == "deep_search":
        return {"question": raw}
    if name == "search_tag":
        tag, _, query = raw.partition("|")
        return {"tag": tag.strip(), "query": query.strip() or tag.strip()}
    return {"query": raw}


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    """Find a tool call in raw model output: a text command line or an inline JSON function call."""
    match = _TEXT_CALL.search(text)
    if match and len(text.strip()) < 400:
        name = _COMMANDS[match.group(1).upper()]
        return name, _text_args(name, match.group(2))
    match = _JSON_CALL.search(text)
    if match and match.group(1) in {s["function"]["name"] for s in TOOL_SCHEMAS}:
        try:
            call = json.loads(match.group(0))
            args = call.get("arguments") or call.get("parameters") or {}
            return call["name"], json.loads(args) if isinstance(args, str) else args
        except (json.JSONDecodeError, KeyError, AttributeError):
            pass
    return None


def parse_tool_calls(text: str, limit: int = 3) -> list[tuple[str, dict]]:
    """All tool calls in a reply (one per command line, or JSON function calls), at most `limit`."""
    calls = [(_COMMANDS[m.group(1).upper()], _text_args(_COMMANDS[m.group(1).upper()], m.group(2)))
             for m in _TEXT_CALL.finditer(text)]
    if not calls:
        single = parse_tool_call(text)
        calls = [single] if single else []
    return calls[:limit]


_INTERNAL_TO_COMMAND = {v: k for k, v in _COMMANDS.items()}


def as_command_line(name: str, args: dict) -> str:
    """A tool call written in the protocol's own syntax (e.g. SEARCH: ...), never internal names."""
    cmd = _INTERNAL_TO_COMMAND.get(name, "SEARCH")
    if name == "grep_all":
        return f"{cmd}: {' && '.join(args.get('patterns', []))}"
    if name == "read":
        return f"{cmd}: {args.get('doc_id', '')} {args.get('start_line', 1)} {args.get('num_lines', 30)}"
    if name == "search_tag":
        return f"{cmd}: {args.get('tag', '')} | {args.get('query', '')}"
    if name == "search_in":
        return f"{cmd}: {', '.join(args.get('tags', []))} | {args.get('query', '')}"
    if name == "list_tags":
        return f"{cmd}:"
    return f"{cmd}: {next((v for v in args.values() if isinstance(v, str)), '')}"


def strip_tool_calls(text: str) -> str:
    return _TEXT_CALL.sub("", text).strip()


def format_hits(hits: list[dict], max_chars: int = 900, label=None) -> str:
    """Passages as text for the model; `label(hit)` gives the citable document id (e.g. "D12")."""
    if not hits:
        return "No matching results."
    parts = []
    for h in hits:
        doc = label(h) if label else None
        head = f"[{doc}] {h['title']}" if doc else f"[{h['title']}]"
        parts.append(f"{head}\n{h['text'] if h['kind'] == 'figure' else h['text'][:max_chars]}")
    return "\n\n".join(parts)


def _cap(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + "\n... (output truncated: use a more specific pattern, or READ fewer lines)"


def _stitch(chunks: list[str]) -> str:
    """Rebuild a document from its overlapping chunks (each chunk repeats the tail of the previous one)."""
    text = ""
    for chunk in chunks:
        overlap = next((k for k in range(min(len(text), len(chunk), 400), 20, -1) if text.endswith(chunk[:k])), 0)
        text += chunk[overlap:] if overlap else (" " + chunk if text else chunk)
    return text


def _split_lines(text: str) -> list[str]:
    """Sentence-aware wrapping into short numbered lines (the chunk text has no newlines)."""
    lines, current = [], ""
    for sentence in re.split(r"(?<=[.!?;:])\s+", text):
        if current and len(current) + len(sentence) + 1 > LINE_CHARS:
            lines.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
        while len(current) > LINE_CHARS * 2:
            lines.append(current[:LINE_CHARS])
            current = current[LINE_CHARS:]
    if current:
        lines.append(current)
    return lines


class Toolbox:
    """All tools over one or more PaperDBs (e.g. the challenge corpus_dir and the bundled knowledge base)."""

    def __init__(self, dbs):
        self.dbs = list(dbs)
        self.fuzzy_acronyms = False
        self._acronym_terms = None
        self._docs = None  # doc_id -> (title, lines); built on first DCI call
        self._doc_tags: dict[str, list[str]] = {}
        self._doc_of: dict[tuple[int, int], str] = {}  # (id(db), paper_id) -> doc_id
        self._doc_by_source: dict[str, str] = {}       # paper source -> doc_id
        self._doc_meta: dict[str, tuple[object, int, str, list[str], str]] = {}
        self._doc_lines_cache: dict[str, list[str]] = {}
        self._rl = None

    def _unique_transposed_acronym(self, token: str) -> str | None:
        """Resolve one adjacent-letter acronym transposition only if the corpus has a unique match."""
        core = token[:-1] if token.endswith("s") and token[-1].islower() else token
        key = core.lower()
        if not re.fullmatch(r"[a-z]{3,8}", key):
            return None
        if self._acronym_terms is None:
            terms = set()
            for db in self.dbs:
                try:
                    terms.update(row[0] for row in db.conn.execute(
                        "SELECT DISTINCT term FROM terms WHERE relation = 'acronym'"))
                except Exception:
                    continue
            self._acronym_terms = tuple(sorted(t for t in terms if re.fullmatch(r"[a-z]{3,8}", t or "")))

        matches = []
        for candidate in self._acronym_terms:
            if len(candidate) != len(key) or candidate == key:
                continue
            diff = [i for i, (a, b) in enumerate(zip(key, candidate)) if a != b]
            if (len(diff) == 2 and diff[1] == diff[0] + 1
                    and key[diff[0]] == candidate[diff[1]]
                    and key[diff[1]] == candidate[diff[0]]):
                matches.append(candidate)
                if len(matches) > 1:
                    return None
        return matches[0] if matches else None

    def _ensure_doc_index(self) -> None:
        """Index paper metadata only; passage text stays compressed until a tool needs it."""
        if self._doc_meta:
            return
        for db in self.dbs:
            for paper_id, title, tags, source in db.conn.execute(
                    "SELECT p.id, p.title, p.tags, p.source FROM papers p "
                    "WHERE EXISTS (SELECT 1 FROM chunks c WHERE c.paper_id = p.id AND c.kind = 'text') "
                    "ORDER BY p.id"):
                doc_id = f"D{len(self._doc_meta) + 1}"
                tag_list = [t for t in (tags or "").split(",") if t]
                self._doc_meta[doc_id] = (db, int(paper_id), title or "untitled", tag_list, source or "")
                self._doc_tags[doc_id] = tag_list
                self._doc_of[(id(db), int(paper_id))] = doc_id
                self._doc_by_source[source or ""] = doc_id

    def _load_doc_lines(self, doc_id: str) -> list[str]:
        self._ensure_doc_index()
        if doc_id not in self._doc_lines_cache:
            meta = self._doc_meta.get(doc_id)
            if not meta:
                return []
            db, paper_id, _title, _tags, _source = meta
            rows = db.conn.execute(
                "SELECT text_z FROM chunks WHERE paper_id = ? AND kind = 'text' ORDER BY position",
                (paper_id,)).fetchall()
            text = _stitch([zlib.decompress(r[0]).decode('utf-8', errors='replace') for r in rows])
            self._doc_lines_cache[doc_id] = _split_lines(text) if text else []
        return self._doc_lines_cache[doc_id]

    @property
    def docs(self) -> dict:
        """Explicit compatibility view; ordinary tool paths use lazy per-document reads."""
        if self._docs is None:
            self._docs = {}
            self._ensure_doc_index()
            for doc_id, meta in self._doc_meta.items():
                lines = self._load_doc_lines(doc_id)
                if lines:
                    self._docs[doc_id] = (meta[2], lines)
        return self._docs

    def label(self, hit: dict) -> str | None:
        """Citable document id (e.g. "D12") of a search hit."""
        self._ensure_doc_index()
        return self._doc_by_source.get(hit.get("source"))

    def title_of(self, doc_id: str) -> str | None:
        self._ensure_doc_index()
        meta = self._doc_meta.get(doc_id)
        return meta[2] if meta else None

    # ---- individual tools ---------------------------------------------------------------

    expand_acronyms = True  # SEARCH adds dictionary expansions of acronyms in the query (decided by measurement)

    def _sense_fit(self, db, papers: list[int], context_words: set[str]) -> int:
        """How many of the question's other words occur in the documents that define this sense."""
        score = 0
        for pid in papers[:6]:
            doc_id = self._doc_of.get((id(db), pid))
            if doc_id:
                cache = self.__dict__.setdefault("_sense_text_cache", {})
                text = cache.get(doc_id)
                if text is None:
                    text = cache[doc_id] = " ".join(self._load_doc_lines(doc_id)).lower()
                    self._doc_lines_cache.pop(doc_id, None)
                score += sum(1 for w in context_words if w in text)
        return score

    def expand_query(self, query: str) -> str:
        """Append the long form of each acronym in the query, choosing the sense that fits the question:
        e.g. "ICS branch of the Li loop" -> Impurity Control System, not ionization chambers."""
        self._ensure_doc_index()
        context_words = {w for w in re.findall(r"[a-z]{4,}", query.lower()) if w not in {"what", "which", "does", "with", "from", "that", "this", "context"}}
        extra = []
        for token in set(re.findall(r"\b[A-Za-z][A-Za-z0-9\-]*[A-Z][A-Za-z0-9\-]*\b", query)):
            if sum(c.isupper() for c in token) < 2:
                continue
            lookup_terms = [token]
            if token.endswith("s") and token[-1].islower() and sum(c.isupper() for c in token[:-1]) >= 2:
                lookup_terms.append(token[:-1])  # plural acronym, e.g. "ARSGs" -> "ARSG"
            matches = []
            for lookup_term in lookup_terms:
                for db in self.dbs:
                    matches.extend((db, target, count, papers)
                                   for target, count, papers in _terms.lookup(db, lookup_term).get("acronym", [])[:5])
            if not matches and self.fuzzy_acronyms:
                corrected = self._unique_transposed_acronym(lookup_terms[-1])
                if corrected:
                    for db in self.dbs:
                        matches.extend((db, target, count, papers)
                                       for target, count, papers in _terms.lookup(db, corrected).get("acronym", [])[:5])
            best, best_score = None, (-1, -1)
            for db, target, _count, papers in matches:
                score = (self._sense_fit(db, papers, context_words), len(papers))
                if score > best_score:
                    best, best_score = target, score
            if best and best.lower() not in query.lower():
                extra.append(best)
        return f"{query} ({'; '.join(extra)})" if extra else query

    def define(self, term: str = "", **_) -> str:
        term = term.strip()
        if not term:
            return "Please provide a term."
        self._ensure_doc_index()
        lines = []
        for db in self.dbs:
            for relation, items in _terms.lookup(db, term).items():
                for target, count, papers in items[:4]:
                    ids = [self._doc_of.get((id(db), p)) for p in papers]
                    ids = ", ".join(sorted({d for d in ids if d}, key=lambda d: int(d[1:]))[:5])
                    label = {"acronym": "stands for", "alias": "also called", "isa": "is a"}[relation]
                    lines.append(f"{term} {label} \"{target}\" ({len(papers)} documents: {ids})")
        if not lines:
            return f"'{term}' is not in the mined dictionary. Try GREP or SEARCH."
        return _cap("\n".join(lines))

    def related(self, term: str = "", **_) -> str:
        key = term.strip().lower()
        if not key:
            return "Please provide a term."
        counts: dict[str, int] = {}
        for db in self.dbs:
            for _pid, tags in db.conn.execute("SELECT id, tags FROM papers WHERE tags IS NOT NULL"):
                tag_list = [t for t in tags.split(",") if t]
                if any(key in t.lower() for t in tag_list):
                    for t in tag_list:
                        if key not in t.lower():
                            counts[t] = counts.get(t, 0) + 1
        if not counts:
            return f"No co-occurring terms found for '{term}'."
        top = sorted(counts, key=lambda t: -counts[t])[:15]
        return f"Terms co-occurring with '{term}': " + ", ".join(f"{t} ({counts[t]})" for t in top)

    def search_papers(self, query: str = "", **_) -> str:
        if self.expand_acronyms:
            query = self.expand_query(query)
        boost = qtype_boost(query)
        hits = [h for db in self.dbs for h in db.search(query, k=3, kind="text", boost_any=boost)]
        return format_hits(sorted(hits, key=lambda h: h["score"], reverse=True)[:3], label=self.label)

    def search_figures(self, query: str = "", **_) -> str:
        hits = [h for db in self.dbs for h in db.search(query, k=2, kind="figure")]
        return format_hits(sorted(hits, key=lambda h: h["score"], reverse=True)[:2], label=self.label)

    @staticmethod
    def _compile(pattern: str):
        try:
            return re.compile(pattern, re.IGNORECASE)
        except re.error:
            return re.compile(re.escape(pattern), re.IGNORECASE)

    def grep(self, pattern: str = "", max_matches: int = 20, per_doc: int = 4, **_) -> str:
        if not pattern:
            return "Please provide a pattern."
        regex = self._compile(pattern)
        out, total, docs_hit = [], 0, 0
        self._ensure_doc_index()
        for doc_id, meta in self._doc_meta.items():
            title = meta[2]
            lines = self._load_doc_lines(doc_id)
            shown = 0
            for n, line in enumerate(lines, 1):
                if regex.search(line):
                    total += 1
                    if shown == 0:
                        docs_hit += 1
                    if shown < per_doc and len(out) < max_matches:
                        out.append(f"{doc_id} L{n} [{title[:60]}]: {line}")
                        shown += 1
            self._doc_lines_cache.pop(doc_id, None)
        if not total:
            return f"No lines match /{pattern}/. Try a shorter pattern, a synonym, or SEARCH."
        return _cap(f"{total} matching lines in {docs_hit} documents (showing {len(out)}):\n" + "\n".join(out))

    def grep_all(self, patterns=None, **_) -> str:
        patterns = [p for p in (patterns or []) if p][:5]
        if len(patterns) < 2:
            return self.grep(patterns[0]) if patterns else "Please provide two or more patterns."
        regexes = [self._compile(p) for p in patterns]
        found = []
        self._ensure_doc_index()
        for doc_id, meta in self._doc_meta.items():
            title = meta[2]
            lines = self._load_doc_lines(doc_id)
            counts = [sum(1 for line in lines if r.search(line)) for r in regexes]
            if all(counts):
                rarest = regexes[counts.index(min(counts))]
                n, line = next((n, line) for n, line in enumerate(lines, 1) if rarest.search(line))
                found.append((sum(counts), f"{doc_id} [{title[:70]}] counts={'/'.join(map(str, counts))} "
                                           f"| L{n}: {line[:160]}"))
            self._doc_lines_cache.pop(doc_id, None)
        if not found:
            return "No document matches all patterns. Drop the weakest clue or use synonyms."
        found.sort(reverse=True)
        return _cap(f"{len(found)} documents match all {len(patterns)} patterns:\n" + "\n".join(f for _, f in found[:12]))

    def read(self, doc_id: str = "", start_line: int = 1, num_lines: int = 30, **_) -> str:
        doc_id = str(doc_id).strip().upper()
        if not doc_id.startswith("D"):
            doc_id = "D" + doc_id
        self._ensure_doc_index()
        if doc_id not in self._doc_meta:
            return f"Unknown document '{doc_id}'. Use the ids shown by GREP / GREP_ALL / FIND."
        title = self._doc_meta[doc_id][2]
        lines = self._load_doc_lines(doc_id)
        start = max(1, int(start_line or 1))
        end = min(len(lines), start + max(1, min(int(num_lines or 30), 60)) - 1)
        body = "\n".join(f"L{n}: {lines[n - 1]}" for n in range(start, end + 1))
        return _cap(f"{doc_id} [{title}] lines {start}-{end} of {len(lines)}:\n{body}")

    def find_docs(self, name: str = "", **_) -> str:
        words = [w for w in re.findall(r"[\w\-]+", name.lower()) if len(w) > 2]
        hits = []
        self._ensure_doc_index()
        for doc_id, meta in self._doc_meta.items():
            title, tags = meta[2], meta[3]
            haystack = f"{title} {' '.join(tags)}".lower()
            if words and all(w in haystack for w in words):
                n_lines = len(self._load_doc_lines(doc_id))
                self._doc_lines_cache.pop(doc_id, None)
                hits.append(f"{doc_id} [{title}] ({n_lines} lines) tags: {', '.join(tags[:6])}")
        if not hits:
            return "No titles contain all of those words; try fewer words or GREP."
        return _cap(f"{len(hits)} documents:\n" + "\n".join(hits[:25]))

    def deep_search(self, question: str = "", query: str = "", **_) -> str:
        question = question or query
        if not question:
            return "Please provide the question."
        self.prepare_deep_search()
        hits, trace = self._rl.search(question)
        return _cap(f"(search steps: {' -> '.join(trace) or 'none'})\n\n" + format_hits(hits, label=self.label))

    def prepare_deep_search(self) -> None:
        """Build the RL retrieval state before generation when the caller can afford the peak RAM."""
        if self._rl is None:
            try:
                from rl_search import RLSearcher
            except ImportError:
                from submission.rl_search import RLSearcher
            self._rl = RLSearcher(self.dbs)

    _PARA_SECTIONS = {"abstract", "introduction", "background", "method", "experiment", "results", "discussion",
                      "conclusion", "appendix", "references", "acknowledgments", "body"}
    _PARA_FEATURES = {"numbers", "equation", "table", "definition", "list", "citation"}
    _PARA_QTYPES = {"factual", "comparative", "causal", "procedural", "predictive"}

    def _para_tag(self, word: str) -> str | None:
        w = word.strip().lower().rstrip("s") if word.strip().lower() not in ("results", "numbers") else word.strip().lower()
        for full in (word.strip().lower(), w):
            if ":" in full:
                return full
            if full in self._PARA_SECTIONS:
                return f"section:{full}"
            if full in self._PARA_FEATURES:
                return f"has:{full}"
            if full in self._PARA_QTYPES:
                return f"q:{full}"
        aliases = {"methods": "section:method", "methodology": "section:method", "experiments": "section:experiment",
                   "result": "section:results", "conclusions": "section:conclusion", "tables": "has:table",
                   "equations": "has:equation", "formula": "has:equation", "values": "has:numbers",
                   "number": "has:numbers", "definitions": "has:definition"}
        return aliases.get(word.strip().lower())

    def search_in(self, tags=None, query: str = "", **_) -> str:
        if isinstance(tags, str):
            tags = [t for t in re.split(r"[,;]", tags) if t.strip()]
        wanted = [t for t in (self._para_tag(w) for w in (tags or [])) if t]
        if not wanted:
            return ("Unknown paragraph tags. Use sections (introduction, method, results, ...), content "
                    "(numbers, equation, table, definition) or question types (causal, comparative, ...).")
        if not query:
            return "Please provide a query after '|'."
        hits = [h for db in self.dbs for h in db.search(query, k=3, kind="text", all_of=tuple(wanted))]
        if not hits:
            return f"No paragraphs tagged {', '.join(wanted)} match; try fewer tags or SEARCH."
        return format_hits(sorted(hits, key=lambda h: h["score"], reverse=True)[:3], label=self.label)

    def list_tags(self, **_) -> str:
        counts: dict[str, int] = {}
        for db in self.dbs:
            for tag, papers in db.tag_map().items():
                counts[tag] = counts.get(tag, 0) + len(papers)
        topics = [f"{t} ({counts[t]})" for t in TAXONOMY if counts.get(t)]
        common = sorted((t for t in counts if t not in TAXONOMY and counts[t] > 1), key=lambda t: -counts[t])[:25]
        return _cap("Topic tags: " + ", ".join(topics) + "\nFrequent keyphrases: "
                    + ", ".join(f"{t} ({counts[t]})" for t in common))

    def search_tag(self, tag: str = "", query: str = "", **_) -> str:
        tag = tag.strip().lower()
        hits = []
        for db in self.dbs:
            tag_map = db.tag_map()
            papers = tag_map.get(tag) or set().union(*[p for t, p in tag_map.items() if tag and tag in t] or [set()])
            if papers:
                hits += db.search(query or tag, k=3, kind="text", paper_ids=papers)
        if not hits:
            return f"No documents tagged '{tag}'. Use TAGS to see the available tags."
        return format_hits(sorted(hits, key=lambda h: h["score"], reverse=True)[:3], label=self.label)

    # ---- dispatch -----------------------------------------------------------------------

    def call(self, name: str, args) -> str:
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"query": args, "pattern": args, "name": args}
        args = args if isinstance(args, dict) else {}
        if name == "grep_all" and isinstance(args.get("patterns"), str):
            args["patterns"] = [p.strip() for p in re.split(r"\s*&&\s*|\s*,\s*", args["patterns"]) if p.strip()]
        tool = getattr(self, name, None) if name in {s["function"]["name"] for s in TOOL_SCHEMAS} else None
        if tool is None:
            return f"Unknown tool '{name}'."
        try:
            return tool(**args)
        except Exception as e:  # a malformed call should never crash the run
            return f"Tool error: {e}"


# ---- shared agent loop: forced research step + forced citations ------------------------------
# Used identically by the prompt optimiser (Ollama) and the submission (transformers), so an evolved
# base prompt is always evaluated exactly as it will run.

CITATION_RULE = """

Citations (required): every passage you receive starts with a document id such as [D12]. When your
answer uses information from a document, cite it right after the claim, e.g. "... 40 MeV [D12]".
End the answer with a line "Sources:" listing each cited id and its title. If you used no document,
end with "Sources: none (own knowledge)"."""

RESEARCH_INSTRUCTION = """

Before answering, look up what you need. Base your searches on the key terms of the QUESTION (the
context above may be incomplete or off-topic). Reply ONLY with one to three tool command lines (one per
line, e.g. SEARCH: ..., GREP: ..., DEEP_SEARCH: ...). Do not answer yet."""

CONTINUE_INSTRUCTION = """
You may run more tool commands (one to three lines, nothing else), or write the final answer now.
Remember to cite documents as [D<id>] and end with a "Sources:" line."""

CITE_REVISION = """Your answer does not cite its sources. Rewrite the complete answer, adding [D<id>] citations
right after each claim that comes from a document, and end with a "Sources:" line listing the cited ids
and titles (or "Sources: none (own knowledge)" if no document was used). Output only the answer."""

_CITE = re.compile(r"\[(D\d+)\]")
_CITE_GROUP = re.compile(r"\[((?:D\d+)(?:\s*[,;]\s*D\d+)+)\]")  # [D12; D40] or [D12, D40]


_CITE_PAREN = re.compile(r"\(\s*(D\d+(?:\s*[,;]\s*D\d+)*)\s*\)")  # (D2149) or (D12, D40)
_CITE_BARE = re.compile(r"(?<![\[\w\-])(D\d{3,5})(?![\w\]\-])")  # D2149 written bare; 3+ digits so "D2" (deuterium) is safe


def _split_groups(text: str) -> str:
    """Normalise every citation form models write to [D12]: [D12; D40], (D12), (D12, D40), bare D2149."""
    text = _CITE_PAREN.sub(lambda m: "".join(f"[{d}]" for d in re.findall(r"D\d+", m.group(1))), text)
    text = _CITE_GROUP.sub(lambda m: "".join(f"[{d}]" for d in re.findall(r"D\d+", m.group(1))), text)
    return _CITE_BARE.sub(r"[\1]", text)
_SOURCES_LINE = re.compile(r"\n*\**\s*Sources?\s*:?\**\s*:?.*\Z", re.IGNORECASE | re.DOTALL)


def strip_citations(answer: str) -> str:
    """The answer without [D12] markers or the Sources line (used for scoring against references)."""
    return re.sub(r"\s*\[D\d+(?:,\s*D\d+)*\]", "", _SOURCES_LINE.sub("", answer)).strip()


def finalize_citations(answer: str, toolbox: "Toolbox") -> tuple[str, list[str]]:
    """Keep only citations of documents that exist, and rebuild the Sources line from real titles."""
    body = _split_groups(_SOURCES_LINE.sub("", answer)).rstrip()
    cited = []
    for doc_id in _CITE.findall(body):
        if doc_id not in cited:
            cited.append(doc_id)
    valid = [d for d in cited if toolbox.title_of(d)]
    for bad in set(cited) - set(valid):  # hallucinated ids are removed, never shown as sources
        body = body.replace(f"[{bad}]", "")
    body = re.sub(r"[ 	]+([.,;:])", r"\1", body)
    if valid:
        sources = "\n".join(f"[{d}] {toolbox.title_of(d)}" for d in valid)
        return f"{body}\n\nSources:\n{sources}", valid
    return body, []  # nothing verifiable cited: no Sources line rather than a misleading "none"


FINAL_INSTRUCTION = "Now write the final answer."
TURN_KEYS = ("research", "continue", "final")  # per-turn instructions that can be optimised with the prompt


def run_agent(generate, toolbox: "Toolbox", base_prompt: str, question: str, context: str,
              answer_tokens: int = 1024, command_tokens: int = 128, max_rounds: int = 2,
              cite: bool = True, revise: bool = True, instructions: dict | None = None,
              question_sandwich: bool = False) -> dict:
    """Answer `question` with a forced research step, optional tool rounds and forced citations.

    `generate(messages, max_tokens) -> str` wraps the model (Ollama chat or transformers generate).
    `instructions` optionally replaces the per-turn texts: {"research", "continue", "final"}.
    Returns {"answer", "trace", "cited"}; `answer` includes citations when `cite` is on.
    """
    turn = {"research": RESEARCH_INSTRUCTION, "continue": CONTINUE_INSTRUCTION, "final": FINAL_INSTRUCTION}
    turn.update({k: v for k, v in (instructions or {}).items() if k in turn and v and v.strip()})
    if not turn["research"].startswith("\n"):
        turn["research"] = "\n\n" + turn["research"]
    system = base_prompt + TEXT_PROTOCOL + playbook_text() + (CITATION_RULE if cite else "")
    # Repeating the query on both sides of a long evidence block helps preserve the task signal
    # when the useful passage falls in the middle of a large retrieved context.
    if question_sandwich:
        user_content = f"Question: {question}\n\nContext:\n{context}\n\nQuestion (answer this): {question}{turn['research']}"
    else:
        user_content = f"Context:\n{context}\n\nQuestion: {question}{turn['research']}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
    trace = []

    # 1. forced research step: the model must issue tool commands before it may answer
    reply = generate(messages, command_tokens)
    calls = parse_tool_calls(reply)
    self_directed = bool(calls)
    if not calls:  # it ignored the instruction: run the measured best strategy for this question type
        calls = route_calls(question)
    for round_ in range(max_rounds + 1):
        results = []
        for name, args in calls:
            trace.append(f"{name}({json.dumps(args)})")
            results.append(f"> {name} {json.dumps(args)}\n{toolbox.call(name, args)}")
        messages.append({"role": "assistant", "content": reply if parse_tool_calls(reply) else
                         "\n".join(as_command_line(n, a) for n, a in calls)})
        last = round_ == max_rounds
        messages.append({"role": "user", "content": "Results:\n" + "\n\n".join(results)
                         + "\n" + (turn["final"] if last else turn["continue"].lstrip("\n"))})
        reply = generate(messages, answer_tokens)
        calls = [] if last else parse_tool_calls(reply)
        if not calls:
            break
    answer = strip_tool_calls(reply)
    if not answer.strip():  # the last reply was only commands: ask once more for the answer itself
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "No more tools. Write the final answer to the question now, in prose."}]
        answer = strip_tool_calls(generate(messages, answer_tokens))

    # 2. forced citations: one revision if nothing is cited, then validate ids against real documents
    cited = []
    if cite:
        answer = _split_groups(answer)
        if revise and not _CITE.search(answer):
            messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": CITE_REVISION}]
            revised = strip_tool_calls(generate(messages, answer_tokens))
            if revised:
                answer = revised
                trace.append("cite_revision")
        answer, cited = finalize_citations(answer, toolbox)
    return {"answer": answer, "trace": trace, "cited": cited, "self_directed": self_directed}


# ---- evidence-based routing (from optimizer/strategy_study.py -> routing.json) -----------------

import json as _json
from pathlib import Path as _Path

_ROUTING_PATH = _Path(__file__).resolve().parent / "routing.json"
_STEP_TO_COMMAND = {"DEEP_SEARCH": "deep_search", "SEARCH": "search_papers", "SEARCH-noexpand": "search_papers",
                    "GREP": "grep", "GREP_ALL": "grep_all", "SEARCH_TAG": "search_tag"}


def _load_routing() -> dict:
    try:
        return _json.loads(_ROUTING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


ROUTING = _load_routing()


def qtype_boost(question: str) -> tuple:
    """Paragraph tag to favour for this question's type, if the benchmark enabled the boost."""
    try:
        from paperdb import RETRIEVAL_CONFIG
    except ImportError:
        from submission.paperdb import RETRIEVAL_CONFIG
    return (f"q:{classify_question(question)}",) if RETRIEVAL_CONFIG.get("qtype_boost") else ()


def classify_question(question: str) -> str:
    q = question.lower()
    for qtype, pattern in ROUTING.get("classifier", []):
        if re.search(pattern, q):
            return qtype
    return "factual"


def _key_terms(question: str, n: int = 3) -> list[str]:
    """Distinctive terms of a question: acronyms / names / numbers first, then the longest words."""
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*[A-Za-z0-9]|\d+(?:\.\d+)?", question)
             if len(w) > 2 and w.lower() not in {"what", "which", "when", "where", "does", "with", "from", "that",
                                                  "this", "context", "paper", "the", "and", "for", "are", "how", "why"}]
    words = list(dict.fromkeys(words))
    return sorted(words, key=lambda w: (-(sum(c.isupper() for c in w) >= 2 or any(c.isdigit() for c in w)), -len(w)))[:n]


def route_calls(question: str) -> list[tuple[str, dict]]:
    """Tool calls of the measured best strategy for this question's type (fallback when the model
    does not issue its own commands). The pre-retrieved CONTEXT step is already in the prompt."""
    best = ROUTING.get("best", {})
    plan = (best.get(classify_question(question)) or best.get("ALL") or {}).get("strategy", ["SEARCH"])
    calls = []
    for step in plan:
        name = _STEP_TO_COMMAND.get(step)
        if name == "grep":
            terms = _key_terms(question, 1)
            calls.append((name, {"pattern": re.escape(terms[0]) if terms else question}))
        elif name == "grep_all":
            calls.append((name, {"patterns": [re.escape(t) for t in _key_terms(question, 3)]}))
        elif name == "search_tag":
            calls.append(("deep_search", {"question": question}))  # tag choice needs the corpus; use DEEP_SEARCH
        elif name == "deep_search":
            calls.append((name, {"question": question}))
        elif name:
            calls.append((name, {"query": question}))
    return calls or [("search_papers", {"query": question})]


def playbook_text() -> str:
    """Skill playbook generated from the measured routing table (empty if no study has been run)."""
    best = ROUTING.get("best", {})
    if not best:
        return ""
    lines = ["", "", "PLAYBOOK (measured on this document collection: which look-ups found the evidence most often):"]
    for qtype in ("factual", "comparative", "procedural", "causal", "predictive", "false-premise"):
        if qtype in best and best[qtype].get("n", 0) >= 4:
            plan = [s for s in best[qtype]["strategy"] if s != "CONTEXT(4)"] or ["the given context"]
            pretty = " then ".join("SEARCH" if s.startswith("SEARCH-") else s for s in plan)
            lines.append(f"  {qtype} questions: {pretty} (found the evidence document "
                         f"{best[qtype]['doc_hit']:.0%} of the time)")
    lines.append("  Questions may contain a false premise: if the documents contradict it, say so and correct it.")
    return "\n".join(lines)
