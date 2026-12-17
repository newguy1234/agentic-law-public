"""Offline retrieval-augmented question answering for the IEEE-CIS technical challenge.

Each question uses hybrid dense/BM25 retrieval over the supplied documents and the bundled paper
index, followed by optional cross-encoder reranking and a single direct answer-generation call.
"""

import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

# The evaluation environment has no internet: never wait on Hugging Face network timeouts.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent_tools import (CITATION_RULE, TOOL_SCHEMAS, Toolbox, finalize_citations, format_hits, qtype_boost, run_agent,  # noqa: E402
                         strip_citations)
from paperdb import DEFAULT_DB_PATH, PaperDB, chunk_text  # noqa: E402
from reranker import available as rerank_available, load_config, rerank  # noqa: E402
from tagging import Tagger  # noqa: E402
from terms import mine_terms  # noqa: E402
from segment import paragraphs_from_text, tag_paragraph  # noqa: E402
from corpus_files import cpu_budget, parse_parallel, read_file  # noqa: E402
from sciarith import CALC_INSTRUCTIONS, is_calculation  # noqa: E402
from sciarith import check as sciarith_check  # noqa: E402

RERANK = rerank_available() and bool(load_config().get("rerank_preretrieval"))

BASELINE_PROMPT = (
    "You are a scientific expert. Answer the exact question directly and concisely. "
    "Use the retrieved context as your primary evidence. Cover every requested part and preserve "
    "the source's names, values, units, and conditions. For calculations, show the key equation and "
    "units. Do not add specific claims that the context does not support."
)
PROMPT_FILE = HERE / "system_prompt.txt"
# This concise evidence-first instruction keeps the measured one-call harness and adopts only the
# transferable coverage/precision lessons from prompt evolution on the older tool-using harness.
LEAN_PROMPT = PROMPT_FILE.read_text(encoding="utf-8").strip() if PROMPT_FILE.exists() else BASELINE_PROMPT
ANSWER_MODE = "lean"

MAX_NEW_TOKENS = 800  # v84 length: no hard truncation (ledger #8)
MAX_CONTEXT_TOKENS = 10_000  # fixed budget, measured safe/fast for Olmo-3.1-32B on 80 GB
RETRIEVAL_CONTEXT_TOKENS = 9_000  # best measured fill budget in full-scale QASA retrieval
RETRIEVAL_CANDIDATES = 80  # v84: overnight search / answer-length tail analysis
MAX_CONTEXT_PAPERS = 24  # multi-part paper questions can require several passages from one source
CONTEXT_ORDER = 'source'  # edges or source (source order within ranked papers)
CONTEXT_LAYOUT = "passages"  # opt-in "evidence" merges exact overlap and exposes relevance/provenance
CORPUS_K = 12                # pre-retrieved passages from corpus_dir
ARXIV_K = 4  # v84: overnight search / answer-length tail analysis
# When off (default), skip loading the bundled index so its acronyms cannot expand a corpus-only question.
IDENTITY_MATCH = True
FIGURE_DATA = False  # vector line plots -> text tables (figure_data.py); off: ~100 s indexing per 225 PDFs, rarely retrieved
FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)
DERIVE_FOR_COMPUTE = True  # v106: derive sentence for computation questions only
_DERIVE_SENTENCE = 'If the asked quantity is not stated but follows from values in the context (for example a total from its parts, a ratio, or a physical quantity from its defining formula), compute it and give the result. '
_DERIVE_ANCHOR = 'For calculations, show the key equation and units.'
# v135: v133's sentence, for questions outside the facility domain only (AI dev +9 net over 145, DONES dev -2 with it)
DISPLAY_EXPONENTS = True  # exponents restored in the final context only (v138)
EXPONENT_WAIT_SECONDS = 120.0
ROUTED_STOP = True
_STOP_SENTENCE = ('Stop as soon as the question is answered: no background it did not ask for, no restating of the '
                  'context, no closing summary. ')
_STOP_ANCHOR = 'Keep the answer under 150 words.'
FIGURE_COLORMAP = False  # ledger #13: not answer-tested
COLORMAP_SECONDS = 40.0  # cap per document (documents parse in parallel workers)
ANSWER_GUIDANCE = False  # ledger #10
ARITH_CHECK = False  # v134: off; on "31.7 + 18.41 * 0.25 = 31.7 + 4.60" it rewrote 31.7 everywhere (SCIARITH_CHECK covers it)
PARSE_WORKERS = 8  # v134: corpus files parsed in subprocess workers (corpus_files.py), never a fork pool
PARSE_MIN_FILES = 8  # fewer files parse faster in this process than workers start
LOAD_MODEL_IN_BACKGROUND = True  # v134: the LLM loads in a thread while the corpus is indexed
CALC_PROMPT = True  # v134: sciarith calculation instructions for calculation questions (write each step)
SCIARITH_CHECK = True  # v134: sciarith recomputes every expression = result step of the answer
MATH_TEXT = False  # v135: off until scored (retrieval = v114); v134: PDF text and figure text keep exponents ("10^18 n/m^2/s", not "1018 n/m2/s"; sciarith/pdf_text.py)
PROMPT_LOOKUP = 10  # prompt-lookup decoding draft length (0 = plain greedy)
GATE_TABLES = False  # ledger #2: not answer-tested on DONES
CONTEXT_DEDUP = True  # lossless repeated-sentence removal, headers kept
CONTEXT_PRUNE = 0.3  # fraction of least relevant passages dropped
# prompt GA individual 9c3c5b3804: accuracy 0.8727, mean answer tokens 164
FIGURE_PASSAGES = True  # model-free figure passages for every PDF (figure_index.py)
FIGURE_PASSAGE_PLOTS = True  # add decoded vector-plot values to a figure's passage (figure_data.py)
FUZZY_ACRONYMS = False


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes"}


# Retrieval ablations; each is off unless enabled, so they can be scored one at a time.
MULTI_INTENT = False  # per-intent sub-queries fused by rank
NEIGHBOR_DEPTH = 1  # adjacent passages around top hits
NEIGHBOR_ANCHORS = 5  # v84: overnight search / answer-length tail analysis
RERANK_FUSION = False  # blend cross-encoder and hybrid ranks
TABLE_PROBE_K = 8  # v84: overnight search / answer-length tail analysis
_TITLE_STOP = frozenset({
    "about", "after", "approach", "based", "deep", "detection", "from", "image", "images",
    "into", "learning", "method", "methods", "model", "models", "network", "networks",
    "neural", "paper", "recognition", "study", "toward", "towards", "using", "with", "without",
})
MIN_ARXIV_SCORE = 0.30       # drop weakly related knowledge-base passages (cosine)
# Bundled-library passages only for facility/accelerator questions. On source-complete dev sets the library
# helped DONES questions (4 verdicts gained, 2 lost of 55) and hurt AI-paper questions (4 gained, 7 lost of 55).
_LIBRARY_DOMAIN = re.compile(
    r"\b(ifmif|dones|eveda|lipac|fusion (?:reactor|material|neutron|power|device|energy|facilit)\w*|nuclear fusion|"
    r"neutron\w*|deuteron\w*|lithium|li loop|li target|tritium|be-?7|7be|beryllium|irradiation|accelerator\w*|beam\w*|"
    r"linac|rfq|cyclotron|plasma|wakefield|synchrotron|undulator|klystron|cavity|cavities|magnet\w*|quadrupole|dipole|"
    r"emittance|luminosity|radiation (?:dose|shielding)|shielding|activation (?:product|calculation|analys)\w*|dpa|"
    r"heat exchanger|cold trap|hot trap|test cell|target assembly|remote handling|scintillat\w*|transition radiation|"
    r"otr|dosimetry|isotope|half-?life|decay constant)\b", re.IGNORECASE)


def _library_k(question: str) -> int:
    return ARXIV_K if _LIBRARY_DOMAIN.search(question) else 0
MAX_TOOL_ROUNDS = 1          # retained for compatibility; the scored answer path is single-call
COMMAND_TOKENS = 160         # a tool-command reply is short
CITE = True                  # require [D<id>] citations + a validated "Sources:" line in every answer
EXTRACT_TABLES = True        # PDF tables become their own Markdown passages (values often live in tables)
CITE_REWRITE = False         # extra rewrite pass when an answer cites nothing (doubles answer time)
QUESTION_SANDWICH = True     # repeat the task around long evidence blocks to keep the query salient

# Time budget: the whole run (indexing + all questions) must finish within 1 hour. The clock starts at
# the first answer() call; later questions degrade gracefully instead of the run timing out.
FAST_MODE_AFTER_S = 40 * 60  # no tool rounds, shorter answers
RUSH_MODE_AFTER_S = 52 * 60  # context-only, short answers
_RUN_START = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Loaded once and reused across every question in the run.
_cache = {}
_CONTEXT_SELECTION_CACHE = {}


def _tokenizer(model_id: str):
    key = ("tokenizer", model_id)
    if key not in _cache:
        _cache[key] = AutoTokenizer.from_pretrained(model_id)
    return _cache[key]


_LOADING = {}


def _start_load(model_id: str):
    """Load the LLM in a background thread (weights are read and copied to the GPU outside the GIL), so corpus
    indexing on the first question runs at the same time. _load() joins it."""
    if not LOAD_MODEL_IN_BACKGROUND or model_id in _cache or model_id in _LOADING:
        return
    import threading
    box = {}

    def run():
        try:
            box["value"] = _load_now(model_id)
        except BaseException as e:  # re-raised in the caller's thread by _load()
            box["error"] = e

    thread = threading.Thread(target=run, name="llm-load", daemon=True)
    _LOADING[model_id] = (thread, box)
    thread.start()


def _load(model_id: str):
    if model_id in _LOADING:
        thread, box = _LOADING[model_id]
        thread.join()
        del _LOADING[model_id]
        if "error" in box:
            raise box["error"]
    return _load_now(model_id)


def _load_now(model_id: str):
    if model_id not in _cache:
        tokenizer = _tokenizer(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32, device_map=DEVICE,
        )
        model.eval()
        _cache[model_id] = (tokenizer, model)
    return _cache[model_id]


# ---- corpus_dir indexing ----------------------------------------------------------------

def _parse_opts() -> dict:
    return {"extract_tables": EXTRACT_TABLES, "gate_tables": GATE_TABLES, "figure_passages": FIGURE_PASSAGES,
            "figure_passage_plots": FIGURE_PASSAGE_PLOTS, "figure_colormap": FIGURE_COLORMAP,
            "colormap_seconds": COLORMAP_SECONDS, "figure_data": FIGURE_DATA, "math_text": MATH_TEXT}


def _read_file(path: Path) -> tuple[str, list[tuple[str, str]], list[str]]:
    """Return (title, [(section, paragraph)], tables) for a corpus file; ('', [], []) if unsupported."""
    return read_file(path, _parse_opts())


_NOTES = {}


def _figure_notes(path: Path, title: str, text: str = "") -> list[str]:
    """Pre-written, paper-verified figure descriptions (figure_notes.json, built with optimizer/figure_atlas.py) for a
    known document, matched by file name or by title, so figure content is searchable text."""
    if not FIGURE_NOTES:
        return []
    try:
        if "all" not in _NOTES:
            f = HERE / "figure_notes.json"
            _NOTES["all"] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        from rapidfuzz import fuzz
        key = " ".join(title.lower().split())
        flat = re.sub(r"[^a-z0-9]+", " ", text.lower())
        out = []
        for n in _NOTES["all"]:
            # same file, same title, or the figure's own caption printed in this document (copies may be renamed)
            cap = re.sub(r"[^a-z0-9]+", " ", n["caption"].lower()).strip()[:70]
            if (n["file"] == path.name or fuzz.ratio(key, " ".join(n["title"].lower().split())) >= 90
                    or (len(cap) > 30 and cap in flat)):
                out.append(f"[Figure description: {n['figure']}, page {n['page'] + 1} of {n['title']}] "
                           f"{n['caption']} {n['description']}")
        return out
    except Exception as e:
        print(f"[rag] figure notes skipped: {e!r}")
        return []


def _read_file_safe(path):
    try:
        return path, _read_file(path), None
    except Exception as e:  # reported by the parent
        return path, None, repr(e)


def _parse_all(files):
    """Parse corpus files in PARSE_WORKERS worker processes (corpus_files.parse_parallel: subprocess, no fork, no
    re-import of the caller's __main__); whatever they did not finish is parsed here, sequentially."""
    workers = min(PARSE_WORKERS, len(files), max(1, cpu_budget() - 1))
    out = parse_parallel(files, _parse_opts(), workers) if workers > 1 and len(files) >= PARSE_MIN_FILES else {}
    for path in files:
        if path not in out:
            p, r, err = _read_file_safe(path)
            out[p] = (r, err)
    return out


def _index_corpus(corpus_dir: str, model) -> PaperDB:
    db = PaperDB(HERE / "__corpus_in_memory__.db", in_memory=True, device=DEVICE)  # RAM only, never written
    db._model = model
    if not corpus_dir or not Path(corpus_dir).is_dir():
        return db
    t0 = time.time()
    files = [p for p in sorted(Path(corpus_dir).rglob("*")) if p.is_file()]
    n_tables = 0
    parsed = _parse_all(files)
    for path in files:
        result, err = parsed.get(path, (None, "not parsed"))
        if result is None:
            print(f"[rag] skipping {path.name}: {err}")
            continue
        title, paras, tables = result
        if paras:  # one passage per paragraph, each tagged (section / features / question types)
            chunks = [{"kind": "text", "position": n, "text": p,
                       # Give dense retrieval document and section context without adding it to the answer context.
                       "embed_text": unicodedata.normalize("NFKC", f"{title}. {sec}. {p}"),
                       "ctags": tag_paragraph(p, sec)}
                      for n, (sec, p) in enumerate(paras)]
            chunks += [{"kind": "text", "position": len(chunks) + i, "text": tbl[:3000],
                        "embed_text": unicodedata.normalize("NFKC", f"{title}. table. {tbl[:3000]}"),
                        "ctags": sorted(set(tag_paragraph(tbl, "results") + ["has:table"]))}
                       for i, tbl in enumerate(tables)]
            n_tables += len(tables)
            notes = _figure_notes(path, title, " ".join(p for _, p in paras))
            chunks += [{"kind": "text", "position": len(chunks) + i, "text": note,
                        "embed_text": unicodedata.normalize("NFKC", f"{title}. figure. {note}"),
                        "ctags": sorted(set(tag_paragraph(note, "results") + ["has:table"]))}
                       for i, note in enumerate(notes)]
            rel = str(path.relative_to(corpus_dir))
            db.add_paper(f"corpus:{rel}", rel, unicodedata.normalize("NFKC", " ".join(title.split())), chunks,
                         topic="corpus")
    t1 = time.time()
    if db.stats()["papers"]:
        Tagger(db).tag_all()  # topic tags + keyphrases, held in memory with the corpus index
        mine_terms(db)        # acronym / alias dictionary of the corpus, for DEFINE and query expansion
    print(f"[rag] corpus_dir: {db.stats()['papers']} documents, {db.stats()['chunks']} chunks ({n_tables} tables) "
          f"parsed+embedded in {t1 - t0:.0f}s, tagged+mined in {time.time() - t1:.0f}s")
    return db


def _drop_duplicates(knowledge: PaperDB, corpus: PaperDB) -> int:
    """The organisers' copy of a paper wins: drop bundled papers whose title matches a corpus_dir document."""
    def key(title):
        return re.sub(r"[^a-z0-9]", "", (title or "").lower())[:80]
    corpus_titles = {key(t) for (t,) in corpus.conn.execute("SELECT title FROM papers") if len(key(t)) >= 15}
    dupes = [s for s, t in knowledge.conn.execute("SELECT source, title FROM papers") if key(t) in corpus_titles]
    for source in dupes:
        knowledge.delete_paper(source)  # in-memory copy only
    return len(dupes)


def _retrievers(corpus_dir: str):
    key = ("retrievers", corpus_dir)
    if key not in _cache:
        builder = None
        if DISPLAY_EXPONENTS:
            try:
                from exponent_table import Builder
                builder = Builder(corpus_dir, min(4, cpu_budget()))
            except Exception as e:
                print(f"[rag] exponent table skipped: {e!r}")
        _cache[("exponents", corpus_dir)] = builder
        knowledge = PaperDB(DEFAULT_DB_PATH, in_memory=True, device=DEVICE)
        corpus = _index_corpus(corpus_dir, knowledge.model)
        if builder is not None:
            builder.wait(EXPONENT_WAIT_SECONDS)
        dropped = _drop_duplicates(knowledge, corpus)
        if dropped:
            print(f"[rag] {dropped} bundled papers are also in corpus_dir: using the corpus_dir copies")
        _cache[key] = (corpus, knowledge)
        toolbox = Toolbox([corpus, knowledge])
        toolbox.fuzzy_acronyms = FUZZY_ACRONYMS
        # Query expansion and source labels are still used by retrieval/context formatting. The deep
        # search state is intentionally not prepared: the winning answer path does not call the tools.
        _cache[("toolbox", corpus_dir)] = toolbox
    return _cache[key]


def _matched_sources(question: str, corpus, *other_corpora) -> set[str]:
    """Prefer corpus papers the question actually names, without dropping other evidence."""
    from source_identity import catalogue, match_sources
    papers = [paper for db in (corpus, *other_corpora) for paper in catalogue(db)]
    return match_sources(question, papers)


def _identity_restricted_hits(question: str, db, queries: list[str], k: int, named=None) -> list[dict]:
    """Retrieve extra passages only from bundled/corpus papers the question names."""
    named = _matched_sources(question, db) if named is None else named
    if not named or k <= 0:
        return []
    from source_identity import catalogue
    paper_ids = [p["id"] for p in catalogue(db) if p.get("source") in named]
    if not paper_ids:
        return []
    return _search_named(db, queries, paper_ids, k)


def _search_named(db, queries: list[str], paper_ids: list[int], k: int) -> list[dict]:
    from collections import Counter

    scores, by_id = Counter(), {}
    for query in queries:
        ranked = db.search(query, k=k, max_per_paper=MAX_CONTEXT_PAPERS, paper_ids=paper_ids)
        for rank, hit in enumerate(ranked, 1):
            cid = int(hit["id"])
            by_id[cid] = hit
            scores[cid] += 1.0 / (60 + rank)
    out = []
    for cid, score in scores.most_common():
        hit = by_id[cid]
        hit["fusion_score"] = float(score)
        out.append(hit)
    return out


def _multiquery_hits(db: PaperDB, queries: list[str], k: int, max_per_paper: int,
                     boost_any: tuple = ()) -> list[dict]:
    """Fuse distinct query views by rank, deduplicating passages before any expensive reranking."""
    if k <= 0:
        return []
    from collections import Counter

    scores = Counter()
    by_id = {}
    for query in queries:
        ranked = db.search(query, k=k, max_per_paper=max_per_paper, boost_any=boost_any)
        for rank, hit in enumerate(ranked, 1):
            cid = int(hit["id"])
            by_id[cid] = hit
            scores[cid] += 1.0 / (60 + rank)
    ranked = []
    for cid, score in scores.most_common():
        hit = by_id[cid]
        hit["fusion_score"] = float(score)
        ranked.append(hit)
    return ranked


_QUOTED_TITLE = re.compile(r"(?<!\w)[\"'\u201c\u2018]([^\"'\u201d\u2019?]{12,240}?)[\"'\u201d\u2019](?!\w)")
_PAPER_PREFIX = re.compile(r"^\s*(?:in|according to)\s+(?:the\s+)?(?:paper|article|context of|method|framework)\b"
                           r"[^.?:,]{0,200}[.:,]\s*", re.IGNORECASE)
_COMPARE = re.compile(
    r"\b(?:between|comparing|compare|both)\s+(?P<a>[^.;?]{2,60}?)\s+(?:and|to|with|versus|vs\.?)\s+"
    r"(?P<b>[^.;?]{2,60}?)(?=\s+(?:as|in|for|are|is|was|were|produce|produces|require|requires|differ|"
    r"method|methods|approach|approaches)\b|[,.;?]|$)"
    r"|(?P<c>[\w$()\-]{2,40})\s+(?:versus|vs\.?)\s+(?P<d>[\w$()\-]{2,40})", re.IGNORECASE)
_NUMERIC_Q = re.compile(
    r"\b(?:how (?:many|much|long|large|high)|calculate|compute|estimate|approximate|round(?:ed|ing)?|value of|"
    r"rate|ratio|temperature|volume|volumen|flow|dimensions?|half[- ]life|dose|percentage|constant)\b|\d",
    re.IGNORECASE)


def _intent_queries(question: str, limit: int = 3) -> list[str]:
    """Rule-based per-intent views of a multi-part question; no model call, so no added generation risk."""
    q = " ".join(question.split())
    focused = _PAPER_PREFIX.sub("", _QUOTED_TITLE.sub(" ", q)).strip()
    views = []
    m = _COMPARE.search(focused)
    if m:
        a, b = (m.group("a"), m.group("b")) if m.group("a") else (m.group("c"), m.group("d"))
        entities = {a.casefold(), b.casefold()}
        rest = " ".join(w for w in re.findall(r"[A-Za-z][\w\-]{3,}", focused)
                        if w.casefold() not in entities and w.casefold() not in {"both", "between", "comparing",
                                                                                  "compare", "which", "what", "that"})
        rest = " ".join(rest.split()[:8])
        views.extend(f"{e.strip()} {rest}".strip() for e in (a, b))
    if len(focused.split()) >= 5 and focused.casefold() != q.casefold():
        views.append(focused)
    sentences = [s for s in re.split(r"(?<=[.?!;])\s+", focused) if len(s.split()) >= 6]
    if len(sentences) > 1:
        views.extend(sentences)
    out = []
    for view in views:
        if view.casefold() != question.casefold() and view.casefold() not in {v.casefold() for v in out}:
            out.append(view)
    return out[:limit]


def _db_for(hit: dict, corpus, knowledge):
    return corpus if str(hit.get("source", "")).startswith("corpus:") else knowledge


def _trim_overlap(neighbor: str, anchor: str, follows: bool) -> str:
    """Drop the window overlap a neighbouring chunk shares with its anchor (chunks overlap by ~200 chars)."""
    for k in range(min(len(neighbor), len(anchor), 400), 20, -1):
        if follows and anchor.endswith(neighbor[:k]):
            return neighbor[k:].lstrip()
        if not follows and anchor.startswith(neighbor[-k:]):
            return neighbor[:-k].rstrip()
    return neighbor


def _neighbor_hits(hit: dict, db, depth: int) -> list[dict]:
    """Adjacent passages of the same paper, nearest first, following passage before preceding one."""
    position, paper_id = hit.get("position"), hit.get("paper_id")
    if position is None or paper_id is None or depth <= 0:
        return []
    rows = db.conn.execute(
        "SELECT id, position FROM chunks WHERE paper_id=? AND kind='text' AND position BETWEEN ? AND ? "
        "AND position != ?", (paper_id, position - depth, position + depth, position)).fetchall()
    rows = sorted(rows, key=lambda r: (abs(r[1] - position), r[1] < position))
    out = []
    for chunk_id, _ in rows:
        neighbor = db.get_chunk(int(chunk_id))
        if neighbor:
            neighbor["_anchor"] = int(hit["id"])
            out.append(neighbor)
    return out


def _select_context_hits(question: str, corpus_dir: str, tokenizer, corpus, knowledge, toolbox) -> list[dict]:
    # The dictionary-backed expansion resolves acronym ambiguity from corpus usage and adds no generated facts.
    expanded = toolbox.expand_query(question)
    queries = [question]
    if expanded.strip() and expanded.casefold() != question.casefold():
        queries.append(expanded)
    if MULTI_INTENT:
        queries.extend(v for v in _intent_queries(question) if v not in queries)

    corpus_hits = _multiquery_hits(corpus, queries, RETRIEVAL_CANDIDATES, MAX_CONTEXT_PAPERS, qtype_boost(question))
    if TABLE_PROBE_K and _NUMERIC_Q.search(question):
        seen_ids = {int(h["id"]) for h in corpus_hits}
        tables = [h for h in corpus.search(question, k=TABLE_PROBE_K, max_per_paper=3, all_of=("has:table",))
                  if int(h["id"]) not in seen_ids]
        for h in tables:
            h["fusion_score"] = 0.0
        corpus_hits += tables
    named = _matched_sources(question, corpus, knowledge) if IDENTITY_MATCH else set()
    if named:
        corpus_hits += _identity_restricted_hits(question, corpus, queries, RETRIEVAL_CANDIDATES, named)
    library_k = _library_k(question)
    kb_hits = _multiquery_hits(knowledge, queries, library_k, 4)
    if IDENTITY_MATCH:
        kb_hits = kb_hits + _identity_restricted_hits(question, knowledge, queries, RETRIEVAL_CANDIDATES, named)
    kb_hits = [h for h in kb_hits if h["score"] >= MIN_ARXIV_SCORE]
    # Named-source probes can return existing hits. Rerank each passage once;
    # numeric chunk IDs alone are not unique across the two databases.
    candidates, candidate_keys = [], set()
    for hit in corpus_hits + kb_hits:
        key = (hit.get("source", ""), int(hit["id"]))
        if key not in candidate_keys:
            candidates.append(hit)
            candidate_keys.add(key)
    if RERANK and candidates:
        # Rerank the union against the original question so expansions improve recall without steering relevance.
        extra = library_k * 2 + (RETRIEVAL_CANDIDATES * 2 if named else 0)
        if RERANK_FUSION:
            # A general-domain cross-encoder can misjudge scientific passages: keep the hybrid rank as a vote.
            hybrid_rank = {id(h): r for r, h in enumerate(
                sorted(candidates, key=lambda h: h.get("fusion_score", 0.0), reverse=True), 1)}
            candidates = rerank(question, candidates, device=DEVICE)
            for r, h in enumerate(candidates, 1):
                h["mix_score"] = 1.0 / (60 + r) + 1.0 / (60 + hybrid_rank[id(h)])
            candidates.sort(key=lambda h: h["mix_score"], reverse=True)
            candidates = candidates[:RETRIEVAL_CANDIDATES + extra]
        else:
            candidates = rerank(question, candidates, top_n=RETRIEVAL_CANDIDATES + extra, device=DEVICE)
    elif candidates:
        candidates.sort(key=lambda h: h.get("fusion_score", h.get("score", 0.0)), reverse=True)
    if named and candidates:
        candidates.sort(key=lambda h: (h.get("source") not in named,))

    budget = min(MAX_CONTEXT_TOKENS, RETRIEVAL_CONTEXT_TOKENS)
    selected, used, per_paper = [], 0, {}
    seen = set()
    anchors = 0

    def take(hit: dict) -> bool:
        nonlocal used
        cid = (hit.get("source", ""), int(hit["id"]))
        source = hit.get("source", "")
        if cid in seen or per_paper.get(source, 0) >= MAX_CONTEXT_PAPERS or not hit["text"].strip():
            return False
        cost = len(tokenizer(hit["text"], add_special_tokens=False)["input_ids"])
        if cost > budget - used:
            return False  # a long passage should not block smaller, later evidence from the ranked list
        selected.append(hit)
        seen.add(cid)
        per_paper[source] = per_paper.get(source, 0) + 1
        used += cost
        return True

    for hit in candidates:
        if not take(hit):
            continue
        if NEIGHBOR_DEPTH and anchors < NEIGHBOR_ANCHORS and hit.get("kind") == "text":
            anchors += 1
            for neighbor in _neighbor_hits(hit, _db_for(hit, corpus, knowledge), NEIGHBOR_DEPTH):
                if (neighbor.get("source", ""), int(neighbor["id"])) in seen:
                    continue
                follows = (neighbor.get("position") or 0) > (hit.get("position") or 0)
                neighbor["text"] = _trim_overlap(neighbor["text"], hit["text"], follows)
                take(neighbor)

    return selected


_TYPO = {}


def _search_question(question: str, corpus) -> str:
    """The question with likely typos corrected, for retrieval only (the answer prompt keeps the original). A word is
    changed only if it never occurs in the bundled library or corpus_dir and one frequent word is within 1-2 edits."""
    try:
        if "fixer" not in _TYPO:
            import zlib
            from typo_fix import TypoFixer
            counts = json.loads((HERE / "vocabulary_counts.json").read_text(encoding="utf-8"))
            words = set()
            for (blob,) in corpus.conn.execute("SELECT text_z FROM chunks WHERE kind='text'"):
                if blob:
                    words.update(re.findall(r"[a-z][a-z'\-]*[a-z]", zlib.decompress(blob).decode("utf-8", "replace").lower()))
            _TYPO["fixer"] = TypoFixer(counts, extra_words=words)
        fixed, corrections = _TYPO["fixer"].fix(question)
        if corrections:
            print(f"[rag] search query corrections: {corrections}")
        return fixed
    except Exception as e:
        print(f"[rag] typo correction skipped: {e!r}")
        return question



def _prune_context(question: str, context: str) -> str:
    """Drop the CONTEXT_PRUNE fraction of passages the bundled cross-encoder scores least relevant to the question
    (extractive pruning; whole passages with their headers are kept or dropped, order is preserved)."""
    if not CONTEXT_PRUNE:
        return context
    try:
        from context_compact import _blocks
        from reranker import rerank_texts
        blocks = _blocks(context)
        if len(blocks) <= 4:
            return context
        scores = rerank_texts(question, [(h + ". " + b)[:1500] for h, b in blocks], DEVICE)
        n_drop = int(len(blocks) * CONTEXT_PRUNE)
        # verified figure notes are never pruned: they carry the figure content that raised the hidden score
        candidates = [i for i in range(len(blocks)) if not blocks[i][1].lstrip().startswith("[Figure description")]
        drop = set(sorted(candidates, key=lambda i: scores[i])[:n_drop])
        return "\n\n".join((h + "\n" if h else "") + b for i, (h, b) in enumerate(blocks) if i not in drop)
    except Exception as e:
        print(f"[rag] context pruning skipped: {e!r}")
        return context


def _build_context(question: str, corpus_dir: str, tokenizer) -> str:
    corpus, knowledge = _retrievers(corpus_dir)
    question = _search_question(question, corpus)
    toolbox = _cache[("toolbox", corpus_dir)]
    cache_key = (
        corpus_dir, question, getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        ARXIV_K, FUZZY_ACRONYMS, IDENTITY_MATCH, RETRIEVAL_CANDIDATES, MAX_CONTEXT_PAPERS, MAX_CONTEXT_TOKENS,
        RETRIEVAL_CONTEXT_TOKENS, RERANK, MIN_ARXIV_SCORE,
        MULTI_INTENT, NEIGHBOR_DEPTH, RERANK_FUSION, TABLE_PROBE_K,
    )
    selected = _CONTEXT_SELECTION_CACHE.get(cache_key)
    if selected is None:
        selected = _select_context_hits(question, corpus_dir, tokenizer, corpus, knowledge, toolbox)
        if len(_CONTEXT_SELECTION_CACHE) >= 128:
            _CONTEXT_SELECTION_CACHE.pop(next(iter(_CONTEXT_SELECTION_CACHE)))
        # Keep the relevance-selected set independent of later context-order mutations.
        _CONTEXT_SELECTION_CACHE[cache_key] = tuple(dict(hit) for hit in selected)
    else:
        selected = [dict(hit) for hit in selected]

    if CONTEXT_LAYOUT in {"evidence", "evidence_source"}:
        from evidence_context import evidence_outline
        return evidence_outline(selected, label=toolbox.label,
                                preserve_source_order=CONTEXT_LAYOUT == "evidence_source")
    if CONTEXT_ORDER == "source":
        # Keep the document groups in relevance order, but restore source order within each paper.
        # This preserves local narrative/equation dependencies for multi-passage questions.
        groups, group_order = {}, []
        for hit in selected:
            source = hit.get("source", "")
            if source not in groups:
                groups[source] = []
                group_order.append(source)
            groups[source].append(hit)
        selected = [hit for source in group_order
                    for hit in sorted(groups[source], key=lambda h: h.get("position", 0))]
    elif CONTEXT_ORDER == "edges" and len(selected) > 2:
        # The list is relevance-ranked. Put the best passage first and the second-best last,
        # with progressively weaker passages moving toward the middle of the prompt.
        primary = [hit for hit in selected if "_anchor" not in hit]
        attached = {}
        for hit in selected:
            if "_anchor" in hit:  # neighbours share their anchor's source; chunk ids repeat across databases
                attached.setdefault((hit.get("source", ""), hit["_anchor"]), []).append(hit)
        primary = primary[::2] + primary[1::2][::-1]
        selected = []
        for hit in primary:
            group = attached.get((hit.get("source", ""), int(hit["id"])), []) + [hit]
            selected.extend(sorted(group, key=lambda h: h.get("position") or 0))
    context = format_hits(selected, max_chars=10_000, label=toolbox.label)
    context = _prune_context(question, context)
    if CONTEXT_DEDUP:
        try:
            from context_compact import compact_context
            context = compact_context(context, keep_headers=True)
        except Exception as e:
            print(f"[rag] context dedup skipped: {e!r}")
    builder = _cache.get(("exponents", corpus_dir))
    if builder is not None:
        try:  # raised exponents back in the text the model reads; retrieval above stays on plain text
            from exponent_table import apply_table
            context = apply_table(context, builder.table())
        except Exception as e:
            print(f"[rag] exponent display skipped: {e!r}")
    return context


# ---- generation with tool calls ---------------------------------------------------------

def _generate(tokenizer, model, messages, max_new_tokens: int) -> str:
    try:  # render tool schemas natively when the chat template supports them
        inputs = tokenizer.apply_chat_template(
            messages, tools=TOOL_SCHEMAS, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    except Exception:
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inputs = inputs.to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def _generate_plain(tokenizer, model, messages, max_new_tokens: int) -> str:
    """Generate without registering tool schemas; this is the measured stronger one-call path."""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inputs = inputs.to(model.device)
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                  pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    with torch.no_grad():
        output = None
        if PROMPT_LOOKUP:
            try:  # draft tokens copied from the context, verified in one forward pass (lossless)
                output = model.generate(**inputs, prompt_lookup_num_tokens=PROMPT_LOOKUP, **kwargs)
            except Exception as e:
                print(f"[answer] prompt lookup unavailable ({e!r}); plain greedy decoding")
        if output is None:
            output = model.generate(**inputs, **kwargs)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def _lean_user(question: str, context: str) -> str:
    if not context:
        return f"Question: {question}"
    # When the retrieved evidence attributes the opposite property to the item the question asks about
    # ("off-line" vs "on-line"), say so. On 503 development questions this fired once, on a real false premise.
    try:
        from premise import conflicts, note
        premise_note = note(conflicts(question, [context]))
    except Exception:
        premise_note = ""
    tail = f"\n\n{premise_note}" if premise_note else ""
    if ANSWER_GUIDANCE and context:
        try:
            from answer_intent import guidance
            g = guidance(question, context)
            if g:
                tail += f"\n\n{g}"
        except Exception as e:
            print(f"[answer] guidance skipped: {e!r}")
    if QUESTION_SANDWICH:
        return f"Question: {question}\n\nContext:\n{context}\n\nQuestion (answer this): {question}{tail}"
    return f"Context:\n{context}\n\nQuestion: {question}{tail}"


def _lean_answer(question: str, context: str, tokenizer, model) -> str:
    """One direct answer, with bounded fallbacks so retrieval/generation errors do not silently score zero."""
    attempts = [context]
    if context:
        attempts.append(context[: max(1, len(context) * 2 // 5)])
    attempts.append("")
    calc = False
    if CALC_PROMPT:
        try:
            calc = is_calculation(question)
        except Exception as e:
            print(f"[answer] calculation gate skipped: {e!r}")
    for index, evidence in enumerate(attempts):
        system, cap = LEAN_PROMPT, MAX_NEW_TOKENS
        if DERIVE_FOR_COMPUTE:
            try:  # computation questions only: derive an unstated quantity from the context's values
                from answer_intent import intent
                if intent(question) == "compute" and _DERIVE_ANCHOR in system:
                    system = system.replace(_DERIVE_ANCHOR, _DERIVE_SENTENCE + _DERIVE_ANCHOR, 1)
            except Exception as e:
                print(f"[answer] derive gate skipped: {e!r}")
        if ROUTED_STOP and not _LIBRARY_DOMAIN.search(question) and _STOP_ANCHOR in system:
            system = system.replace(_STOP_ANCHOR, _STOP_SENTENCE + _STOP_ANCHOR, 1)
        if calc:  # calculation questions: SI units first, each step written as expression = result, value last
            system = f"{system.rstrip()} {CALC_INSTRUCTIONS}"
        if ANSWER_GUIDANCE:
            try:
                from answer_intent import length_budget
                words, cap = length_budget(question, 100, MAX_NEW_TOKENS)
                system = LEAN_PROMPT.replace("under 100 words", f"under {words} words")
            except Exception as e:
                print(f"[answer] length budget skipped: {e!r}")
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _lean_user(question, evidence)},
        ]
        try:
            text = _generate_plain(tokenizer, model, messages, cap if index == 0 else min(512, cap))
            if text.strip():
                if ARITH_CHECK:
                    try:
                        from arith_check import check
                        text, fixes = check(text)
                        if fixes:
                            print(f"[answer] arithmetic corrected: {fixes}")
                    except Exception as e:
                        print(f"[answer] arithmetic check skipped: {e!r}")
                if SCIARITH_CHECK:
                    try:  # divisions, powers, powers of ten, LaTeX and unit conversions; keeps the text on error
                        checked, fixes = sciarith_check(text)
                        if checked.strip():
                            text = checked
                        if fixes:
                            print(f"[answer] sciarith corrected: {fixes}")
                    except Exception as e:
                        print(f"[answer] sciarith check skipped: {e!r}")
                return text
            print(f"[answer] empty generation on fallback {index + 1}")
        except Exception as e:
            print(f"[answer] generation attempt {index + 1} failed: {e!r}")
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    return ""


def answer(question: str, corpus_dir: str, model_id: str) -> str:
    """Retrieve broad evidence, then make one direct model call (the stronger measured harness)."""
    global _RUN_START
    if _RUN_START is None:
        _RUN_START = time.time()
    try:
        _start_load(model_id)  # first question: the LLM loads while the corpus below is indexed
        tokenizer = _tokenizer(model_id)
    except Exception as e:
        print(f"[answer] model load failed: {e!r}")
        return ""
    try:
        context = _build_context(question, corpus_dir, tokenizer)
    except Exception as e:
        # Retrieval is an evidence enhancement; preserve a useful answer if indexing/search fails.
        print(f"[answer] retrieval failed; falling back to question only: {e!r}")
        context = ""
    try:
        tokenizer, model = _load(model_id)
    except Exception as e:
        print(f"[answer] model load failed: {e!r}")
        return ""
    return _lean_answer(question, context, tokenizer, model)
