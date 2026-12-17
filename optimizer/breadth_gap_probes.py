"""Retrieval probes for the breadth gaps filled after the first twelve-topic run.

This checks whether newly indexed primary sources are reachable. It does not
score answer correctness or the supplied-document reranker.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/corpus_breadth_20261012/gap_probes"
QUERIES = [
    ("digital_twin", "digital twin particle accelerator orbit calibration virtual diagnostics"),
    ("srf_faults", "superconducting RF cavity fault classification machine learning CEBAF"),
    ("llrf", "machine learning low-level RF LLRF resonance control cavity detuning"),
    ("rf_drift", "time drift RF optimization linac energy phase machine learning"),
    ("beam_control", "reinforcement learning particle accelerator beam steering control sample efficiency"),
    ("surrogates", "neural network surrogate model RFQ beam dynamics accelerator simulation"),
    ("anomaly_detection", "CERN kicker magnet anomaly detection isolation forest equipment faults"),
    ("remote_handling", "DONES remote handling maintenance hot cell activated components"),
]


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "submission"))
    from paperdb import PaperDB

    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "submission/papers.db"
    manifest = dict(
        database_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        queries=QUERIES,
        note="Gap probes after primary-source additions. No reference answers. Bundled search only.",
    )
    if (OUT / "manifest.json").exists():
        old = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        if old != json.loads(json.dumps(manifest)):
            raise RuntimeError("Corpus or queries changed; choose a new output directory.")
    save(OUT / "manifest.json", manifest)
    db = PaperDB(path, device="cpu")
    titles = dict(db.conn.execute("SELECT id, title FROM papers"))
    for i, (name, query) in enumerate(QUERIES):
        target = OUT / (name + ".json")
        if target.exists():
            continue
        save(OUT / "status.json", dict(phase="searching", completed=i, total=len(QUERIES), topic=name))
        started = time.time()
        hits = db.search(query, k=5, max_per_paper=2)
        save(target, dict(
            query=query,
            seconds=time.time() - started,
            hits=[dict(paper_id=h["paper_id"], title=titles.get(h["paper_id"]),
                       text=h["text"][:500], source=h.get("source"), score=float(h["score"]))
                  for h in hits],
        ))
        print(name, round(float(hits[0]["score"]), 3) if hits else None,
              titles.get(hits[0]["paper_id"]) if hits else None, flush=True)
    save(OUT / "status.json", dict(phase="complete_unreviewed", completed=len(QUERIES), total=len(QUERIES)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        save(OUT / "status.json", dict(phase="failed", error=repr(exc)))
        raise
