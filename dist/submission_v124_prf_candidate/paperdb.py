"""Compressed SQLite vector database for paper text chunks and figure Mermaid diagrams.

Storage is kept small so the whole index can ship with a submission:
  * embeddings are L2-normalised then quantised to int8 (384 bytes per chunk instead of 1536)
  * chunk text, abstracts and Mermaid are zlib-compressed
The original documents are not kept; only the compressed chunks are needed for retrieval.
"""

import re
import sqlite3
import unicodedata
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = HERE / "embed_model"  # bundled copy, used offline at evaluation time
EMBEDDING_MODEL = str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else "sentence-transformers/all-MiniLM-L6-v2"
# Some embedders (e.g. BGE) expect an instruction before search queries; shipped next to the model.
_PREFIX_FILE = LOCAL_MODEL_DIR / "query_prefix.txt"
QUERY_PREFIX = _PREFIX_FILE.read_text(encoding="utf-8") if _PREFIX_FILE.exists() else ""
try:  # measured retrieval settings (optimizer/retrieval_benchmark.py -> scraper/reindex.py)
    import json as _json
    RETRIEVAL_CONFIG = _json.loads((HERE / "retrieval_config.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    RETRIEVAL_CONFIG = {}
DEFAULT_DB_PATH = HERE / "papers.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id         INTEGER PRIMARY KEY,
    source     TEXT UNIQUE NOT NULL,
    url        TEXT,
    title      TEXT,
    authors    TEXT,
    published  TEXT,
    topic      TEXT,
    abstract_z BLOB,
    added_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    paper_id  INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    kind      TEXT NOT NULL CHECK (kind IN ('text', 'figure')),
    position  INTEGER,
    page      INTEGER,
    caption   TEXT,
    mermaid_z BLOB,
    text_z    BLOB NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);
"""


def _safe_text(text: str | None) -> str:
    """Make extracted document text safe for SQLite, UTF-8 storage, and Rust tokenizers.

    A small number of PDFs contain unpaired surrogate code points or embedded NULs. Python can
    hold these in a string, but tokenizers reject them with a misleading input-type error.
    """
    if text is None:
        return ""
    return str(text).encode("utf-8", errors="replace").decode("utf-8").replace("\x00", " ")


def _z(text: str | None) -> bytes | None:
    text = _safe_text(text)
    return zlib.compress(text.encode("utf-8"), 9) if text else None


def _unz(blob: bytes | None) -> str:
    return zlib.decompress(blob).decode("utf-8") if blob else ""


def quantise(vectors: np.ndarray) -> np.ndarray:
    return np.clip(np.round(vectors * 127), -127, 127).astype(np.int8)


def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping character windows, breaking on whitespace where possible."""
    text = " ".join(unicodedata.normalize("NFKC", text).split())  # NFKC also expands PDF ligatures (ﬂ -> fl)
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            end = space if space != -1 else end
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks



PRF_DOCS, PRF_TERMS, PRF_WEIGHT = 10, 10, 0.5  # RM3-style pseudo-relevance feedback (0 = off)
_INV = {}


def _prf_scores(bm25, query):
    toks = _query_tokens(query)
    s = bm25.get_scores(toks)
    if not (PRF_DOCS and PRF_TERMS):
        return s
    key = id(bm25)
    if key not in _INV:
        inv = [None] * len(bm25.vocab)
        for t, i in bm25.vocab.items():
            inv[i] = t
        _INV[key] = (inv, bm25.weights.tocsr())
    inv, csr = _INV[key]
    top = np.argsort(-s)[:PRF_DOCS]
    summed = np.asarray(csr[top].sum(axis=0)).ravel()
    have = set(toks)
    extra = []
    for i in np.argsort(-summed):
        t = inv[i]
        if summed[i] <= 0 or len(extra) >= PRF_TERMS:
            break
        if t in have or t in _QUERY_STOPWORDS or len(t) < 3 or t.isdigit():
            continue
        extra.append(t)
    return s + PRF_WEIGHT * bm25.get_scores(extra) if extra else s


def _bm25_query_scores(bm25, query):
    try:
        return _prf_scores(bm25, query)
    except Exception as e:
        print(f"[rag] PRF failed, plain BM25: {e!r}")
        return bm25.get_scores(_query_tokens(query))


class SparseBM25:
    """Okapi BM25 (k1=1.5, b=0.75, same scoring as rank_bm25's BM25Okapi) on a sparse term-document
    matrix. rank_bm25 keeps one Python dict per document and loops over them for every query, which runs
    out of memory and takes ~1 s per query at ~200k passages; this needs a fraction of the memory and
    scores a query in milliseconds."""

    def __init__(self, corpus, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        from collections import Counter

        from scipy.sparse import csc_matrix
        vocab: dict[str, int] = {}
        rows, cols, vals, lengths = [], [], [], []
        for d, tokens in enumerate(corpus):
            counts = Counter(tokens)
            lengths.append(len(tokens))
            for term, tf in counts.items():
                rows.append(d)
                cols.append(vocab.setdefault(term, len(vocab)))
                vals.append(tf)
        n_docs = len(lengths)
        tf = csc_matrix((np.asarray(vals, dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
                        shape=(n_docs, max(1, len(vocab))))
        doc_len = np.asarray(lengths, dtype=np.float32)
        avgdl = float(doc_len.mean()) if n_docs else 1.0
        df = np.diff(tf.indptr).astype(np.float32)
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        idf = np.where(idf < 0, epsilon * float(idf.mean()), idf).astype(np.float32)
        # pre-compute each non-zero's full BM25 term weight: idf * tf*(k1+1) / (tf + k1*(1-b+b*dl/avgdl))
        norm = k1 * (1 - b + b * doc_len / avgdl)
        data = tf.data.copy()
        doc_of_nz = tf.indices
        term_of_nz = np.repeat(np.arange(tf.shape[1]), np.diff(tf.indptr))
        tf.data = idf[term_of_nz] * data * (k1 + 1) / (data + norm[doc_of_nz])
        self.weights, self.vocab, self.n_docs = tf, vocab, n_docs

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        cols = [self.vocab[t] for t in query_tokens if t in self.vocab]
        if not cols:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.weights[:, cols].sum(axis=1)).ravel()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())


# v114 (RaulGhisa BM25 v2): English stopwords are dropped from QUERY tokens, and repeated query tokens count once, so
# long questions do not pile up floor-weighted common words. The index, IDF and scorer are unchanged.
_QUERY_STOPWORDS = frozenset("""a about above after again against all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out over own s same she should so some such t than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves""".split())


def _query_tokens(query: str) -> list[str]:
    toks = _tokens(query)
    kept = [t for t in dict.fromkeys(toks) if t not in _QUERY_STOPWORDS]
    return kept or toks


class PaperDB:
    def __init__(self, path: str | Path = DEFAULT_DB_PATH, in_memory: bool = False, device: str | None = None):
        """Open the DB. With `in_memory=True` the file is copied into RAM and never written to,
        so extra documents (e.g. the challenge's corpus_dir) can be added without touching disk."""
        self.path = Path(path)
        self.device = device
        if in_memory:
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
            if self.path.exists():
                with sqlite3.connect(self.path) as source:
                    source.backup(self.conn)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=60)  # wait out concurrent writers
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        columns = {r[1] for r in self.conn.execute("PRAGMA table_info(papers)")}
        chunk_columns = {r[1] for r in self.conn.execute("PRAGMA table_info(chunks)")}
        if "ctags" not in chunk_columns:  # per-paragraph tags (section / features / question types)
            self.conn.execute("ALTER TABLE chunks ADD COLUMN ctags TEXT")
            self.conn.commit()
        if "tags" not in columns:  # migrate DBs created before tagging existed
            self.conn.execute("ALTER TABLE papers ADD COLUMN tags TEXT")
            self.conn.commit()
        self._model = None
        self.query_prefix = QUERY_PREFIX
        self._index = None  # (chunk ids, kinds, paper ids, float16 matrix), rebuilt after writes
        self._docs = None   # (paper ids, normalised mean chunk vectors) for coarse-to-fine search
        self._ctag_masks = None  # paragraph tag -> boolean mask over the index rows (fast tag filtering)
        self._bm25 = None  # keyword index over the same chunks, rebuilt after writes

    @property
    def model(self):
        if self._model is None:  # loaded lazily: it takes a few seconds
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(EMBEDDING_MODEL, device=self.device)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        safe_texts = [_safe_text(text) for text in texts]
        return self.model.encode(safe_texts, normalize_embeddings=True, batch_size=64).astype(np.float32)

    # ---- writes -------------------------------------------------------------------------

    def has_paper(self, source: str) -> bool:
        return self.conn.execute("SELECT 1 FROM papers WHERE source = ?", (source,)).fetchone() is not None

    def add_paper(self, source: str, url: str, title: str, chunks: list[dict], **meta) -> int:
        """Insert a paper and its chunks.

        Each chunk needs "kind" and "text"; "position", "page", "caption", "mermaid" are optional.
        `meta` may hold authors, published, topic and abstract.
        """
        # Repair malformed Unicode at ingestion, before both tokenization and compressed storage.
        safe_chunks = []
        for chunk in chunks:
            safe = dict(chunk)
            for field in ("text", "embed_text", "caption", "mermaid"):
                if safe.get(field) is not None:
                    safe[field] = _safe_text(safe[field])
            safe_chunks.append(safe)
        chunks = safe_chunks
        source, url, title = _safe_text(source), _safe_text(url), _safe_text(title)
        for field in ("authors", "published", "topic", "abstract"):
            if meta.get(field) is not None:
                meta[field] = _safe_text(meta[field])
        # Callers may add retrieval-only title/section context without changing the stored passage shown to the LLM.
        vectors = quantise(self.embed([c.get("embed_text") or c["text"] for c in chunks])) if chunks else []
        with self.conn:
            paper_id = self.conn.execute(
                "INSERT INTO papers (source, url, title, authors, published, topic, abstract_z)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source, url, title, meta.get("authors"), meta.get("published"), meta.get("topic"),
                 _z(meta.get("abstract"))),
            ).lastrowid
            self.conn.executemany(
                "INSERT INTO chunks (paper_id, kind, position, page, caption, mermaid_z, text_z, embedding, ctags)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (paper_id, c["kind"], c.get("position"), c.get("page"), c.get("caption"),
                     _z(c.get("mermaid")), _z(c["text"]), vec.tobytes(), ",".join(c.get("ctags") or []) or None)
                    for c, vec in zip(chunks, vectors)
                ],
            )
        self._index = self._bm25 = self._docs = self._ctag_masks = None
        return paper_id

    def delete_paper(self, source: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM papers WHERE source = ?", (source,))
        self._index = self._bm25 = self._docs = self._ctag_masks = None

    def paper_vector(self, paper_id: int) -> np.ndarray | None:
        """Normalised mean of one paper's text-chunk vectors (no full index rebuild needed)."""
        rows = self.conn.execute(
            "SELECT embedding FROM chunks WHERE paper_id = ? AND kind = 'text'", (paper_id,)).fetchall()
        if not rows:
            return None
        vec = np.frombuffer(b"".join(r[0] for r in rows), dtype=np.int8).reshape(len(rows), -1).astype(np.float32).mean(0)
        return vec / (np.linalg.norm(vec) + 1e-9)

    def set_tags(self, paper_id: int, tags: list[str]) -> None:
        with self.conn:
            self.conn.execute("UPDATE papers SET tags = ? WHERE id = ?", (",".join(tags), paper_id))

    def vacuum(self) -> None:
        self.conn.execute("VACUUM")

    # ---- reads --------------------------------------------------------------------------

    def _load_index(self):
        if self._index is None:
            rows = self.conn.execute("SELECT id, kind, paper_id, embedding FROM chunks").fetchall()
            ids = np.array([r["id"] for r in rows], dtype=np.int64)
            kinds = np.array([r["kind"] for r in rows])
            paper_ids = np.array([r["paper_id"] for r in rows], dtype=np.int64)
            dim = self.model.get_embedding_dimension()
            if rows:
                # Keep the dense index in float16. A float32 conversion of the full ~190k x 384
                # corpus peaks above 700 MB because join(), astype(), and division each allocate.
                # This matters on CPU-only local runs and leaves more room for the answer model.
                packed = np.frombuffer(b"".join(r["embedding"] for r in rows), dtype=np.int8).reshape(-1, dim)
                matrix = np.empty(packed.shape, dtype=np.float16)
                np.multiply(packed, np.float16(1 / 127), out=matrix, casting="unsafe")
                del packed
            else:
                matrix = np.zeros((0, dim), dtype=np.float16)
            self._index = (ids, kinds, paper_ids, matrix)
        return self._index

    def doc_vectors(self):
        """(paper ids, normalised mean of each paper's chunk vectors): the top level of a coarse-to-fine
        (RAPTOR-lite) hierarchy, built without any LLM summaries."""
        if self._docs is None:
            _, kinds, paper_ids, matrix = self._load_index()
            text = kinds == "text"
            text_rows = np.flatnonzero(text)
            uniq = np.unique(paper_ids[text_rows])
            vecs = np.zeros((len(uniq), matrix.shape[1]), dtype=np.float32)
            # Boolean indexing the full corpus makes another ~145 MB float16 copy. Aggregate in
            # bounded batches so coarse search stays usable beside a local answer model.
            for start in range(0, len(text_rows), 16_384):
                rows = text_rows[start:start + 16_384]
                paper_rows = np.searchsorted(uniq, paper_ids[rows])
                vectors = matrix[rows].astype(np.float32)
                np.add.at(vecs, paper_rows, vectors)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
            self._docs = (uniq, vecs)
        return self._docs

    def bm25_scores(self, query: str) -> np.ndarray:
        bm25 = self._load_bm25()
        n = len(self._load_index()[0])
        return bm25.get_scores(_query_tokens(query)) if bm25 else np.zeros(n)

    def tag_map(self) -> dict[str, set[int]]:
        """tag -> set of paper ids."""
        out: dict[str, set[int]] = {}
        for pid, tags in self.conn.execute("SELECT id, tags FROM papers WHERE tags IS NOT NULL AND tags != ''"):
            for tag in tags.split(","):
                out.setdefault(tag, set()).add(pid)
        return out

    def _load_bm25(self):
        if self._bm25 is None:
            ids = self._load_index()[0]
            rows = self.conn.execute(
                "SELECT c.id, c.text_z, p.title FROM chunks c JOIN papers p ON p.id = c.paper_id"
            ).fetchall()
            texts = {int(cid): (title or "", _unz(text_z)) for cid, text_z, title in rows}
            # Repeating the title per passage lets exact paper/method names participate in lexical retrieval.
            corpus = (_tokens(f"{texts[int(i)][0]} {texts[int(i)][1]}") for i in ids)
            self._bm25 = SparseBM25(corpus) if len(ids) else False
        return self._bm25

    def ctag_masks(self) -> dict[str, np.ndarray]:
        """Paragraph tag -> boolean mask over the index rows, built once: combining tags (AND/OR/NOT) is
        then a vectorised boolean operation (~1 ms over 200k paragraphs)."""
        if self._ctag_masks is None:
            ids = self._load_index()[0]
            row_of = {int(i): r for r, i in enumerate(ids)}
            masks: dict[str, np.ndarray] = {}
            for cid, ctags in self.conn.execute("SELECT id, ctags FROM chunks WHERE ctags IS NOT NULL"):
                r = row_of.get(cid)
                if r is None:
                    continue
                for tag in ctags.split(","):
                    if tag not in masks:
                        masks[tag] = np.zeros(len(ids), dtype=bool)
                    masks[tag][r] = True
            self._ctag_masks = masks
        return self._ctag_masks

    def tag_filter(self, all_of=(), any_of=(), none_of=()) -> np.ndarray | None:
        """Boolean row mask for paragraphs having all of `all_of`, at least one of `any_of`, none of `none_of`."""
        masks = self.ctag_masks()
        if not (all_of or any_of or none_of):
            return None
        n = len(self._load_index()[0])
        if not masks:  # nothing tagged: a positive filter matches nothing, an exclusion excludes nothing
            return np.zeros(n, dtype=bool) if (all_of or any_of) else None
        keep = np.ones(n, dtype=bool)
        for tag in all_of:
            keep &= masks.get(tag, np.zeros(n, dtype=bool))
        if any_of:
            keep &= np.any([masks.get(t, np.zeros(n, dtype=bool)) for t in any_of], axis=0)
        for tag in none_of:
            if tag in masks:
                keep &= ~masks[tag]
        return keep

    # bibliography lines match keywords, not answers (switched off only if the benchmark says it hurts)
    DEFAULT_EXCLUDE = (("section:references", "section:acknowledgments")
                       if RETRIEVAL_CONFIG.get("exclude_references", True) else ())

    def search(self, query: str, k: int = 5, kind: str | None = None, max_per_paper: int = 2,
               hybrid: bool = True, paper_ids=None, all_of=(), any_of=(), none_of=DEFAULT_EXCLUDE,
               boost_any=(), boost: float = 0.004) -> list[dict]:
        """Hybrid search: dense cosine similarity fused with BM25 keyword ranking (reciprocal rank fusion).

        BM25 catches exact terms (acronyms, symbols, part names) that small embedding models miss.
        `kind` limits results to "text" or "figure"; `paper_ids` restricts the search to those papers
        (e.g. one tag, or the top papers of a coarse search); `max_per_paper` keeps one paper from
        filling every slot so the LLM sees a broader set of sources.
        Paragraph tags: `all_of` / `any_of` / `none_of` filter (references are excluded by default);
        `boost_any` adds a small bonus for paragraphs carrying any of those tags (e.g. "q:procedural").
        """
        ids, kinds, chunk_papers, matrix = self._load_index()
        if not len(ids):
            return []
        keep = self.tag_filter(all_of, any_of, none_of)
        query_vector = self.embed([self.query_prefix + query])[0].astype(matrix.dtype, copy=False)
        dense = (matrix @ query_vector).astype(np.float32, copy=False)
        scores = dense
        bm25 = self._load_bm25() if hybrid else False
        if bm25:
            rrf = np.zeros(len(ids))
            rrf[np.argsort(-dense)] += 1 / (60 + np.arange(1, len(ids) + 1))
            rrf[np.argsort(-_bm25_query_scores(bm25, query))] += 1 / (60 + np.arange(1, len(ids) + 1))
            scores = rrf
        if kind:
            scores = np.where(kinds == kind, scores, -np.inf)
        if paper_ids is not None:
            scores = np.where(np.isin(chunk_papers, np.fromiter(paper_ids, dtype=np.int64)), scores, -np.inf)
        if keep is not None:
            scores = np.where(keep, scores, -np.inf)
        if boost_any:
            bonus = self.tag_filter(any_of=boost_any)
            if bonus is not None:
                scores = scores + boost * bonus  # fused scores top out near 2/61 = 0.033, so 0.004 moves a few ranks
        results, per_paper = [], {}
        for i in np.argsort(-scores)[: k * 10]:
            if not np.isfinite(scores[i]):
                break
            row = self.get_chunk(int(ids[i]))
            if per_paper.get(row["source"], 0) >= max_per_paper:
                continue
            per_paper[row["source"]] = per_paper.get(row["source"], 0) + 1
            row["score"] = float(dense[i])
            results.append(row)
            if len(results) == k:
                break
        return results

    def get_chunk(self, chunk_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT c.id, c.kind, c.position, c.page, c.caption, c.mermaid_z, c.text_z,"
            " p.title, p.url, p.source, p.topic, p.tags, c.paper_id"
            " FROM chunks c JOIN papers p ON p.id = c.paper_id WHERE c.id = ?",
            (chunk_id,),
        ).fetchone()
        if not row:
            return None
        row = dict(row)
        row["text"] = _unz(row.pop("text_z"))
        row["mermaid"] = _unz(row.pop("mermaid_z"))
        return row

    def list_papers(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT p.id, p.title, p.url, p.source, p.topic, p.tags,"
            " SUM(c.kind = 'text') AS text_chunks, SUM(c.kind = 'figure') AS figures"
            " FROM papers p LEFT JOIN chunks c ON c.paper_id = p.id GROUP BY p.id ORDER BY p.id"
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        papers, chunks = self.conn.execute(
            "SELECT (SELECT COUNT(*) FROM papers), (SELECT COUNT(*) FROM chunks)"
        ).fetchone()
        size = self.path.stat().st_size if self.path.exists() else 0
        return {"papers": papers, "chunks": chunks, "size_mb": round(size / 1e6, 2)}
