"""Questions a DONES team would ask that need facility evidence and AI evidence together."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/corpus_breadth_20261012/dones_ai_questions"
FACILITY = re.compile(r"\b(?:ifmif[-\s]?dones|\bdones\b|lipac|muvacas|lithium|hftm|test cell)\b", re.I)
AI = re.compile(
        r"neural operator|fourier neural|deep reinforcement|reinforcement learning|surrogate|"
        r"machine learning|deep learning|artificial intelligence|fault classif|graph convolutional|digital twin",
    re.I,
)
QUESTIONS = [
    (
        "hebt_footprint",
        "We need to set the quadrupoles in the first section of the IFMIF-DONES high energy beam "
        "transport line so the deuteron beam hits the lithium target with the required footprint. "
        "What can a differentiable Fourier neural operator surrogate predict instead of a particle "
        "tracker, what accuracy and speedup has it shown, and what lithium-target heat-removal "
        "and beam-footprint limits must that optimization respect?",
    ),
    (
        "hftm_irradiation",
        "A differentiable deep-learning surrogate uses a neural operator to predict neutron irradiation "
        "in the IFMIF-DONES high flux test module after the deuteron beam strikes the lithium curtain. "
        "Which irradiation quantities does that surrogate output, and which neutron flux, spectrum, and "
        "specimen conditions from the HFTM neutronics design must those outputs be checked against?",
    ),
    (
        "fault_diagnostics",
        "The IFMIF-DONES diagnostics and control design expects machine learning to classify "
        "equipment faults and to use LIPAc operating history. Which demonstrated superconducting "
        "cavity fault classifier should that plan be compared against, what waveforms did it use, "
        "and which DONES diagnostic or central-control signals would have to supply the equivalent data?",
    ),
    (
        "vacuum_agent",
        "MuVacAS trains a reinforcement-learning pressure controller on argon injection as a "
        "prototype of the end of the IFMIF-DONES beamline. What pressure behavior did that agent "
        "achieve, and which accelerator section, beam energy, and current of DONES is the prototype "
        "meant to represent?",
    ),
    (
        "maintenance_schedule",
        "A graph reinforcement-learning schedule exists for short beam stop maintenance at "
        "IFMIF-DONES. What makespan did the learned sequence reach, and which remote-handling "
        "areas and activation constraints in the test cell, lithium systems, and accelerator make "
        "hands-on maintenance impossible?",
    ),
    (
        "safety_elements",
        "Deep reinforcement learning has been used to design safety elements for IFMIF-DONES. "
        "Which plant subsystem did that work model, and which confinement, ventilation, or dose "
        "requirement of the facility makes an automated safety response necessary?",
    ),
]


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def role(title, text):
    blob = f"{title}\n{text}"
    facility, ai = bool(FACILITY.search(blob)), bool(AI.search(blob))
    if facility and ai:
        return "joint"
    if facility:
        return "facility"
    if ai:
        return "ai"
    return "other"


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "submission"))
    from paperdb import PaperDB

    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "submission/papers.db"
    db = PaperDB(path, device="cpu")
    titles = dict(db.conn.execute("SELECT id, title FROM papers"))
    summary = []
    for name, question in QUESTIONS:
        started = time.time()
        hits = db.search(question, k=8, max_per_paper=1)
        rows = []
        for hit in hits:
            title = titles.get(hit["paper_id"]) or ""
            rows.append(dict(
                paper_id=hit["paper_id"], title=title, source=hit.get("source"),
                score=float(hit["score"]), role=role(title, hit["text"]),
                text=hit["text"][:420],
            ))
        roles = {row["role"] for row in rows}
        record = dict(
            question=question, seconds=time.time() - started, hits=rows,
            has_facility=any(r in roles for r in ("facility", "joint")),
            has_ai=any(r in roles for r in ("ai", "joint")),
            has_separate_sides=("facility" in roles and "ai" in roles) or (
                "joint" in roles and ("facility" in roles or "ai" in roles)),
        )
        save(OUT / f"{name}.json", record)
        summary.append({k: record[k] for k in ("has_facility", "has_ai", "has_separate_sides")} | dict(
            name=name, first=rows[0]["title"] if rows else None, first_role=rows[0]["role"] if rows else None,
            first_score=rows[0]["score"] if rows else None,
        ))
        print(name, summary[-1], flush=True)
    manifest = dict(
        database_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        note="DONES-team questions written to require facility constraints and AI methods together. "
             "Role labels are lexical, not graded answers. No reference answers were indexed.",
        questions=summary,
    )
    save(OUT / "summary.json", manifest)


if __name__ == "__main__":
    main()
