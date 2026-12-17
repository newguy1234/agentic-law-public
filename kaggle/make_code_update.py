"""Small code-only update for Kaggle (the big kaggle_bundle dataset keeps the corpus and models).

    .venv\\Scripts\\python.exe kaggle\\make_code_update.py   ->  dist/kaggle_code_update.zip

Upload it as a new Kaggle dataset and add it as a second input next to kaggle-dist.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "kaggle_code_update.zip"
INCLUDE = ["optimizer/*.py", "submission/*.py", "submission/routing.json", "submission/retrieval_config.json",
           "submission/system_prompt.txt", "prompts/*", "kaggle/judge_run.py"]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files = sorted({f for p in INCLUDE for f in ROOT.glob(p) if f.is_file() and "__pycache__" not in f.parts})
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.relative_to(ROOT).as_posix())
    print(f"{len(files)} files -> {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
