"""Layer a search-only step (paperdb.py + helpers from a donor package) onto a base package, then finalize.
The donor's main.py is NOT copied, so the base keeps its own prompt/answer logic.

    python optimizer/layer_search.py <base_pkg_dir> <donor_pkg_dir> <out_pkg_dir>
e.g. layer v119's search (stopwords + isotopes + compounds) onto v121:
    python optimizer/layer_search.py dist/submission_v121_intents_candidate dist/submission_v119_compound_candidate dist/submission_v123_candidate
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEARCH_FILES = ('paperdb.py', 'isotope_tokens.py')


def main():
    base, donor, out = (Path(a) if Path(a).is_absolute() else ROOT / a for a in sys.argv[1:4])
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(base, out, ignore=shutil.ignore_patterns('__pycache__'))
    for f in SEARCH_FILES:
        if (donor / f).exists():
            shutil.copy2(donor / f, out / f)
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(out)], check=True)


if __name__ == '__main__':
    main()
