"""Package v108 = v107 robustness + Martín-Chávez / Seville IMUS XAI corpus.

Leaves dist/SUBMIT_THIS_v106* untouched.

    python optimizer/make_v108.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dist" / "submission_v107_robust_candidate"
DST = ROOT / "dist" / "submission_v108_martin_chavez_candidate"
DB = ROOT / "data" / "candidates" / "martin_chavez" / "papers_martin_chavez.db"


def main():
    if not SRC.exists():
        raise SystemExit(f"missing v107 package: {SRC}")
    if not DB.exists():
        raise SystemExit(f"missing indexed DB: {DB} — run optimizer/index_martin_chavez.py first")
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(
        SRC,
        DST,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "papers.db"),
    )
    shutil.copy2(DB, DST / "papers.db")
    readme = DST / "README.md"
    body = readme.read_text(encoding="utf-8-sig") if readme.exists() else ""
    note = (
        "\n\nv108 corpus (relative to v107): adds public Seville IMUS XAI material from "
        "Javier Martín-Chávez's DiCEx project (github.com/javiermartinch/dicex, MIT docs) "
        "plus OpenAlex OA PDFs from the Carrizosa/Molero coauthor circle "
        "(counterfactuals, interpretable trees, fairness). "
        "Martín-Chávez is not on the official IEEE CIS QA committee; this is leaderboard/"
        "public-research corpus enrichment only. Unverified competition gain.\n"
    )
    if "v108 corpus" not in body:
        readme.write_text(body.rstrip() + note, encoding="utf-8")
    subprocess.run(
        [sys.executable, str(ROOT / "optimizer" / "finalize_package.py"), str(DST)],
        check=True,
    )
    print("Packaged", DST.with_suffix(".zip"))


if __name__ == "__main__":
    main()
