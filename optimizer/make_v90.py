"""v90 = v88 + question-aware answer guidance (answer_intent.py: target document + one intent line, after the premise
note), the model-free arithmetic check on the answer (arith_check.py), and titles for .md/.txt corpus files taken from
their first heading.

    python optimizer/make_v90.py [--src dist/submission_v88_fast_w100_candidate] [--name v90_intent]
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='dist/submission_v88_fast_w100_candidate')
    ap.add_argument('--name', default='v90_intent')
    args = ap.parse_args()
    src, dst = ROOT / args.src, ROOT / f'dist/submission_{args.name}_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('answer_intent.py', 'arith_check.py'):
        shutil.copy(ROOT / 'optimizer' / f, dst / f)
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nANSWER_GUIDANCE = True  # rule-chosen intent line + target document (answer_intent.py)'
                  '\nARITH_CHECK = True  # recompute "a x b = c" products in the answer (arith_check.py)')
    old = '    tail = f"\\n\\n{premise_note}" if premise_note else ""\n'
    new = old + ('    if ANSWER_GUIDANCE and context:\n'
                 '        try:\n'
                 '            from answer_intent import guidance\n'
                 '            g = guidance(question, context)\n'
                 '            if g:\n'
                 '                tail += f"\\n\\n{g}"\n'
                 '        except Exception as e:\n'
                 '            print(f"[answer] guidance skipped: {e!r}")\n')
    assert s.count(old) == 1, 'lean_user'
    s = s.replace(old, new)
    # per-question length budget: multi-part and list questions get "under 180 words" and a 300-token cap
    old = ('        messages = [\n'
           '            {"role": "system", "content": LEAN_PROMPT},\n'
           '            {"role": "user", "content": _lean_user(question, evidence)},\n'
           '        ]\n'
           '        try:\n'
           '            text = _generate_plain(tokenizer, model, messages, MAX_NEW_TOKENS if index == 0 else min(512, MAX_NEW_TOKENS))\n')
    new = ('        system, cap = LEAN_PROMPT, MAX_NEW_TOKENS\n'
           '        if ANSWER_GUIDANCE:\n'
           '            try:\n'
           '                from answer_intent import length_budget\n'
           '                words, cap = length_budget(question, 100, MAX_NEW_TOKENS)\n'
           '                system = LEAN_PROMPT.replace("under 100 words", f"under {words} words")\n'
           '            except Exception as e:\n'
           '                print(f"[answer] length budget skipped: {e!r}")\n'
           '        messages = [\n'
           '            {"role": "system", "content": system},\n'
           '            {"role": "user", "content": _lean_user(question, evidence)},\n'
           '        ]\n'
           '        try:\n'
           '            text = _generate_plain(tokenizer, model, messages, cap if index == 0 else min(512, cap))\n')
    assert s.count(old) == 1, 'lean_answer messages'
    s = s.replace(old, new)
    old = '            if text.strip():\n                return text\n'
    new = ('            if text.strip():\n'
           '                if ARITH_CHECK:\n'
           '                    try:\n'
           '                        from arith_check import check\n'
           '                        text, fixes = check(text)\n'
           '                        if fixes:\n'
           '                            print(f"[answer] arithmetic corrected: {fixes}")\n'
           '                    except Exception as e:\n'
           '                        print(f"[answer] arithmetic check skipped: {e!r}")\n'
           '                return text\n')
    assert s.count(old) == 1, 'lean_answer'
    s = s.replace(old, new)
    old = ('    if suffix in {".txt", ".md", ".rst", ".tex", ".csv", ".json", ".jsonl"}:\n'
           '        return path.stem, paragraphs_from_text(path.read_text(encoding="utf-8", errors="replace")), []\n')
    new = ('    if suffix in {".txt", ".md", ".rst", ".tex", ".csv", ".json", ".jsonl"}:\n'
           '        raw = path.read_text(encoding="utf-8", errors="replace")\n'
           '        head = re.match(r"\\s*(?:#+\\s*|\\\\title\\{)([^\\n{}]{8,300})", raw)  # "# Title" or \\title{...}\n'
           '        return (head.group(1).strip() if head else path.stem), paragraphs_from_text(raw), []\n')
    assert s.count(old) == 1, 'read_file text'
    s = s.replace(old, new)
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
