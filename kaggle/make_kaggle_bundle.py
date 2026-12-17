"""Bundle what the GEPA run needs into dist/kaggle_bundle.zip (upload it as a Kaggle Dataset).

    .venv\\Scripts\\python.exe kaggle\\make_kaggle_bundle.py
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "kaggle_bundle.zip"

INCLUDE = [
    "optimizer/*.py",
    "submission/*.py",
    "submission/papers.db",
    "submission/embed_model/**/*",
    "submission/rerank_model/**/*",
    "submission/routing.json",
    "submission/retrieval_config.json",
    "submission/system_prompt.txt",
    "data/qa/*.jsonl",
    "data/qa/challenge_samples.json",
    "prompts/*",
    "kaggle/gepa_kaggle.ipynb",
]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files = sorted({f for pattern in INCLUDE for f in ROOT.glob(pattern) if f.is_file() and "__pycache__" not in f.parts})
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.relative_to(ROOT).as_posix())
    total = sum(f.stat().st_size for f in files)
    print(f"{len(files)} files, {total / 1e6:.0f} MB unzipped -> {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
