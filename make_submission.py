"""Package the submission for CodaBench: inference code + auxiliary files only (no optimiser code).

    .venv\\Scripts\\python.exe make_submission.py                       # best prompt of the latest run
    .venv\\Scripts\\python.exe make_submission.py --prompt-file my.txt  # a specific prompt

Produces dist/submission/ and dist/submission.zip (main.py at the zip root) and checks the 1 GB limit.
"""

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# --src submission_v51 builds the restored 51.43 line into dist/submission_v51.zip
_src = sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else "submission"
_name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else _src
SRC = ROOT / _src
OUT = ROOT / "dist" / _name
ZIP = ROOT / "dist" / f"{_name}.zip"
LIMIT_BYTES = 1_000_000_000

CODE = ["main.py", "agent_tools.py", "paperdb.py", "tagging.py", "terms.py", "reranker.py", "rl_search.py", "segment.py", "evidence_context.py", "source_identity.py"]
DATA = ["papers.db", "retrieval_config.json", "routing.json", "rl_search_policy.npz"]  # optional ones skipped if absent
MODELS = ["embed_model", "rerank_model"]  # embed_model may include query_prefix.txt
FORBIDDEN_IMPORTS = re.compile(r"^\s*(from|import)\s+(optimizer|scraper|build_corpus|openai|anthropic|mcp|requests)\b", re.M)


def best_prompt() -> tuple[str, str]:
    """The curated submission/system_prompt.txt (set by GEPA adoption or by hand).

    With --from-evolution: the best prompt of the latest local GA run instead (the old behaviour)."""
    if "--from-evolution" not in sys.argv:
        return (SRC / "system_prompt.txt").read_text(encoding="utf-8").strip(), "submission/system_prompt.txt"
    runs = sorted((ROOT / "results").glob("olmo-3_7b-instruct*/log.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    for log in runs:
        lines = [line for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            last = json.loads(lines[-1])
            best = max(last["population"], key=lambda p: p["fitness"])
            return best["prompt"], f"{log.parent.name}, generation {last['gen']}, dev fitness {best['fitness']:.4f}"
    return (SRC / "system_prompt.txt").read_text(encoding="utf-8").strip(), "submission/system_prompt.txt"


def size_of(path: Path) -> int:
    return path.stat().st_size if path.is_file() else sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", help="use this prompt instead of the latest run's best")
    parser.add_argument("--src", default="submission", help="source folder (e.g. submission_v51)")
    parser.add_argument("--from-evolution", action="store_true")
    parser.add_argument("--name", help="output name (dist/<name>.zip); default = the source folder name")
    parser.add_argument("--set", action="append", default=[], metavar="CONST=VALUE",
                        help="override a top-level constant in the packaged main.py, e.g. --set LEAN=True")
    parser.add_argument("--db", help="ship this knowledge base as papers.db instead of the source folder's")
    args = parser.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for name in CODE:
        if not (SRC / name).exists():  # e.g. segment.py only exists in the newer line
            continue
        text = (SRC / name).read_text(encoding="utf-8")
        bad = FORBIDDEN_IMPORTS.findall(text)
        if bad:
            sys.exit(f"{name} imports non-shippable modules: {bad}")
        shutil.copy2(SRC / name, OUT / name)
    for spec in args.set:  # variant switches, edited in the packaged copy only
        key, value = spec.split("=", 1)
        lines = (OUT / "main.py").read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines):
            if line.startswith(f"{key} = "):  # keep the trailing comment, replace only the value
                comment = line[line.index("#"):] if "#" in line else ""
                lines[i] = f"{key} = {value}" + (f"  {comment}" if comment else "")
                break
        else:
            sys.exit(f"--set: constant {key} not found in main.py")
        (OUT / "main.py").write_text("\n".join(lines), encoding="utf-8")
        print(f"main.py: {key} = {value}")
    for name in DATA:
        if (SRC / name).exists():
            shutil.copy2(SRC / name, OUT / name)
    if args.db:
        shutil.copy2(args.db, OUT / "papers.db")
    for name in MODELS:
        shutil.copytree(SRC / name, OUT / name)

    if args.prompt_file:
        prompt, origin = Path(args.prompt_file).read_text(encoding="utf-8").strip(), args.prompt_file
    else:
        prompt, origin = best_prompt()
    (OUT / "system_prompt.txt").write_text(prompt, encoding="utf-8", newline=chr(10))  # LF, byte-identical to the source

    packaged_main = (OUT / "main.py").read_text(encoding="utf-8")
    answer_mode = re.search(r"^ANSWER_MODE\s*=\s*['\"]([^'\"]+)['\"]", packaged_main, re.M)
    lean_mode = (answer_mode.group(1) == "lean") if answer_mode else bool(
        re.search(r"^LEAN\s*=\s*True\b", packaged_main, re.M))
    layout = re.search(r"^CONTEXT_LAYOUT\s*=\s*['\"]([^'\"]+)['\"]", packaged_main, re.M)
    unused = []
    if lean_mode:  # the one-call answer path never runs the tool-driven search
        unused += ["rl_search.py", "rl_search_policy.npz"]
    if layout and layout.group(1) == "passages":
        unused.append("evidence_context.py")
    for name in unused:
        if (OUT / name).exists():
            (OUT / name).unlink()
    (OUT / "README.md").write_text(
        "Entry point: `main.py` -> `answer(question, corpus_dir, model_id) -> str`. Runs offline.\n",
        encoding="utf-8")

    total = size_of(OUT)
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(OUT).as_posix())
    print(f"prompt from: {origin}")
    print(f"{'file':38s} {'MB':>8s}")
    for item in sorted(OUT.iterdir()):
        print(f"{item.name:38s} {size_of(item) / 1e6:8.1f}")
    print(f"{'TOTAL (unzipped)':38s} {total / 1e6:8.1f}   limit {LIMIT_BYTES / 1e6:.0f} MB -> "
          f"{'OK' if total < LIMIT_BYTES else 'TOO LARGE'}")
    print(f"zip: {ZIP} ({ZIP.stat().st_size / 1e6:.1f} MB)")
    if total >= LIMIT_BYTES:
        sys.exit(1)


if __name__ == "__main__":
    main()
