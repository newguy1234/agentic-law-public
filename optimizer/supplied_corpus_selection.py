"""Packed-context comparison: supplied documents alone versus the supplemental library.

The breadth probes only ranked the bundled database. This runs the working submission's
own selector (hybrid search, cross-encoder rerank, token budget, per-paper cap) and
records what is actually packed. Gold paper ids are not passed into search.

QASA evidence hit is a retrieval proxy on the same 40-question development draw used
overnight (seed 83, one question per paper). It is not answer accuracy and not a
competition score.

    python optimizer/supplied_corpus_selection.py
"""
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/supplied_corpus_selection_20261012"
QASA = ROOT / "data/benchmarks/qasa"
EMPTY = OUT / "empty_corpus"
SUPPLIED = QASA / "pdfs"
DB = ROOT / "submission/papers.db"

# Same topic queries as the completed cosine probes, plus the later DONES-team questions.
# Imported question text is a query, not a retrieval constraint.
TOPIC_QUERIES = [
    ("beam_control", "reinforcement learning particle accelerator beam steering control sample efficiency"),
    ("rf_control", "neural network radio frequency cavity resonance control thermal detuning"),
    ("virtual_diagnostics", "virtual beam diagnostics uncertainty quantification longitudinal phase space"),
    ("anomaly_detection", "CERN kicker magnet anomaly detection isolation forest equipment faults"),
    ("optimization", "Bayesian optimization accelerator beam tuning noisy measurements constraints"),
    ("surrogates", "differentiable accelerator simulation neural surrogate space charge beam dynamics"),
    ("lithium_target", "IFMIF DONES liquid lithium target thermal hydraulics heat removal"),
    ("neutronics", "DONES neutron irradiation shielding activation dose material damage"),
    ("ion_sources", "deuteron ion source low energy beam transport RFQ injection"),
    ("remote_handling", "DONES remote handling maintenance hot cell activated components"),
    ("synchrotron_optics", "Synchrotron Radiation Workshop SRW wave optics propagation simulation"),
    ("ai_robustness", "federated learning Byzantine robust aggregation malicious clients"),
]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shingles(text, n=6):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def qasa_questions(n=40):
    raw = json.loads((QASA / "testset_answerable_1554_v1.1.json").read_text(encoding="utf-8"))
    have = {p.stem for p in SUPPLIED.glob("*.pdf")}
    pool = [q for q in raw.values()
            if q.get("arxiv_id", "").strip().replace("/", "_") in have
            and (q.get("composition") or "").strip()
            and any(len(e.get("context", "").split()) >= 15 for e in q.get("evidential_info", []))]
    random.Random(83).shuffle(pool)
    chosen, seen = [], set()
    for q in pool:
        if q["arxiv_id"] in seen:
            continue
        seen.add(q["arxiv_id"])
        chosen.append(q)
        if len(chosen) == n:
            break
    return chosen


def prior_first_title(name):
    path = ROOT / "results/corpus_breadth_20261012/retrieval_probes" / f"{name}.json"
    if not path.exists():
        return None
    hits = json.loads(path.read_text(encoding="utf-8")).get("hits") or []
    return hits[0].get("title") if hits else None


def packed(hits):
    rows = []
    for hit in hits:
        source = hit.get("source") or ""
        rows.append({
            "title": hit.get("title"),
            "source": source,
            "origin": "supplied" if source.startswith("corpus:") else "library",
            "score": hit.get("score"),
            "rerank_score": hit.get("rerank_score"),
            "text": (hit.get("text") or "")[:400],
        })
    return rows


def select(submission, question, corpus_dir, tokenizer):
    corpus, _knowledge = submission._retrievers(corpus_dir)
    toolbox = submission._cache[("toolbox", corpus_dir)]
    hits = submission._select_context_hits(
        question, corpus_dir, tokenizer, corpus, _knowledge, toolbox)
    cache_key = (
        corpus_dir, question, getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        submission.ARXIV_K, submission.FUZZY_ACRONYMS, submission.IDENTITY_MATCH,
        submission.RETRIEVAL_CANDIDATES, submission.MAX_CONTEXT_PAPERS, submission.MAX_CONTEXT_TOKENS,
        submission.RETRIEVAL_CONTEXT_TOKENS, submission.RERANK, submission.MIN_ARXIV_SCORE,
        submission.MULTI_INTENT, submission.NEIGHBOR_DEPTH, submission.RERANK_FUSION, submission.TABLE_PROBE_K,
    )
    submission._CONTEXT_SELECTION_CACHE[cache_key] = tuple(dict(hit) for hit in hits)
    context = submission._build_context(question, corpus_dir, tokenizer)
    return hits, context


def evidence(question, context):
    gold = [shingles(e.get("context", "")) for e in question.get("evidential_info", [])
            if len(e.get("context", "").split()) >= 15]
    gold = [g for g in gold if g]
    found = [len(g & shingles(context)) / len(g) >= 0.5 for g in gold]
    return {
        "gold_evidence_hit": any(found),
        "evidence_coverage": (sum(found) / len(found)) if found else 0.0,
        "gold_passages": len(found),
    }


def summarize_qasa(rows):
    if not rows:
        return {}
    out = {}
    for name in rows[0]["variants"]:
        hits = [r["variants"][name]["gold_evidence_hit"] for r in rows]
        cover = [r["variants"][name]["evidence_coverage"] for r in rows]
        library = [r["variants"][name]["library_passages"] for r in rows]
        supplied = [r["variants"][name]["supplied_passages"] for r in rows]
        out[name] = {
            "n": len(rows),
            "gold_evidence_hit": sum(hits) / len(hits),
            "evidence_coverage": sum(cover) / len(cover),
            "mean_library_passages": sum(library) / len(library),
            "mean_supplied_passages": sum(supplied) / len(supplied),
        }
    return out


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    missing = [name for name in ("papers.db", "embed_model", "rerank_model")
               if not (ROOT / "submission" / name).exists()]
    if missing:
        raise SystemExit(
            "This checkout has no supplemental library or local models (" + ", ".join(missing) + "). "
            "Copy submission/papers.db, submission/embed_model and submission/rerank_model "
            "from the other machine before running this comparison. Those files are gitignored.")
    if not SUPPLIED.is_dir() or not any(SUPPLIED.glob("*.pdf")):
        raise SystemExit(f"No supplied PDFs in {SUPPLIED}")
    EMPTY.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "submission"))
    import main as submission
    from dones_ai_questions import QUESTIONS
    from transformers import AutoTokenizer

    submission.DEVICE = "cpu"
    # Title-word identity matching can promote a paper the question names. Keep it off
    # so this run does not inject a source identity.
    submission.IDENTITY_MATCH = False
    submission.FUZZY_ACRONYMS = False
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct", local_files_only=True)
    queries = list(TOPIC_QUERIES) + list(QUESTIONS)
    questions = qasa_questions()
    manifest = {
        "database_sha256": file_sha256(DB),
        "supplied_corpus": str(SUPPLIED),
        "supplied_pdfs": len(list(SUPPLIED.glob("*.pdf"))),
        "qasa_ids": [f"{q['paper_id']}#{q['question_id']}" for q in questions],
        "topics": [name for name, _query in queries],
        "identity_match": False,
        "reranker_loaded": bool(submission.RERANK),
        "neighbor_depth": submission.NEIGHBOR_DEPTH,
        "arxiv_k_variants": [0, 8],
        "note": (
            "Final packed selection. Gold paper ids are not search constraints. "
            "QASA hit/coverage is evidence overlap, not answer accuracy. "
            "Topic queries use the QASA PDFs only as a competing supplied corpus."
        ),
    }
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise SystemExit("Manifest differs from the saved run. Keep that directory and choose a new output.")
    save(path, manifest)
    save(OUT / "status.json", {"phase": "starting", "reranker_loaded": bool(submission.RERANK)})

    variants = {
        "supplied_only": (str(SUPPLIED), 0),
        "supplied_and_library": (str(SUPPLIED), 8),
    }
    for index, question in enumerate(questions, 1):
        qid = f"{question['paper_id']}_{question['question_id']}"
        target = OUT / "qasa" / f"{qid}.json"
        if target.exists():
            continue
        record = {"id": qid, "question": question["question"], "variants": {}}
        for name, (corpus_dir, kb_k) in variants.items():
            submission.ARXIV_K = kb_k
            submission._CONTEXT_SELECTION_CACHE.clear()
            started = time.time()
            hits, context = select(submission, question["question"], corpus_dir, tokenizer)
            rows = packed(hits)
            record["variants"][name] = {
                **evidence(question, context),
                "seconds": time.time() - started,
                "library_passages": sum(r["origin"] == "library" for r in rows),
                "supplied_passages": sum(r["origin"] == "supplied" for r in rows),
                "titles": [r["title"] for r in rows],
            }
        save(target, record)
        save(OUT / "status.json", {"phase": "qasa", "completed": index, "total": len(questions)})
        print(f"qasa {index}/{len(questions)} {qid}", flush=True)

    qasa_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "qasa").glob("*.json"))]
    probe_variants = {
        "library_packed": (str(EMPTY), 8),
        "supplied_and_library": (str(SUPPLIED), 8),
        "supplied_only": (str(SUPPLIED), 0),
    }
    for index, (name, query) in enumerate(queries, 1):
        target = OUT / "probes" / f"{name}.json"
        if target.exists():
            continue
        record = {"name": name, "query": query, "cosine_probe_first_title": prior_first_title(name), "variants": {}}
        for variant, (corpus_dir, kb_k) in probe_variants.items():
            submission.ARXIV_K = kb_k
            submission._CONTEXT_SELECTION_CACHE.clear()
            started = time.time()
            hits, _context = select(submission, query, corpus_dir, tokenizer)
            rows = packed(hits)
            first = next((r["title"] for r in rows if r["origin"] == "library"), None)
            record["variants"][variant] = {
                "seconds": time.time() - started,
                "library_passages": sum(r["origin"] == "library" for r in rows),
                "supplied_passages": sum(r["origin"] == "supplied" for r in rows),
                "first_library_title": first,
                "cosine_first_still_packed": bool(record["cosine_probe_first_title"]) and any(
                    r["title"] == record["cosine_probe_first_title"] and r["origin"] == "library" for r in rows),
                "passages": rows,
            }
        save(target, record)
        save(OUT / "status.json", {"phase": "probes", "completed": index, "total": len(queries)})
        print(f"probe {index}/{len(queries)} {name}", flush=True)

    probe_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "probes").glob("*.json"))]
    summary = {
        "qasa": summarize_qasa(qasa_rows),
        "probes": [
            {
                "name": row["name"],
                "cosine_probe_first_title": row["cosine_probe_first_title"],
                "library_packed_first": row["variants"]["library_packed"]["first_library_title"],
                "survives_with_supplied_corpus": (
                    row["variants"]["supplied_and_library"]["cosine_first_still_packed"]
                    if row["cosine_probe_first_title"] else None
                ),
                "library_passages_with_supplied": row["variants"]["supplied_and_library"]["library_passages"],
            }
            for row in probe_rows
        ],
        "limitations": (
            "Evidence overlap and packed titles are not answer accuracy. "
            "The QASA PDFs are a competing supplied corpus for the topic queries, not the papers those queries are about. "
            "No submission package is produced."
        ),
    }
    save(OUT / "summary.json", summary)
    save(OUT / "status.json", {"phase": "complete", "qasa": summary["qasa"]})
    print(json.dumps(summary["qasa"], indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        save(OUT / "status.json", {"phase": "failed", "error": repr(exc)})
        raise
