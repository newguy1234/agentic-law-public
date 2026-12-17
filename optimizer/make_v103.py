"""v103 = v93_base + QASA-style two-stage answering (Lee et al., ICML 2023: evidential rationale-generation, then
systematic composition; their ablation: ROUGE-L 24.5 with rationales vs 19.3 answering directly from paragraphs).

Stage 1 (rationale): the model lists, from the context, the facts that bear on the question (values with units, names,
mechanisms, in the source's words). Stage 2 (compose): the normal answer call, with those notes added after the
context (RATIONALE_MODE 'notes+ctx') or replacing it ('notes'). Any failure falls back to the normal one-call answer.

    python optimizer/make_v103.py            # builds both variants
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RATIONALE_PROMPT = (
    "You read scientific sources for an expert. From the context, write short notes of every fact that bears on the "
    "question: values with units, names, conditions, definitions, and the reasons or mechanisms the source gives, in "
    "the source's own words, each followed by its passage tag (e.g. [D3]). Include facts needed for a calculation and "
    "facts that answer only part of the question. If the context contradicts an assumption of the question, note it. "
    "Do not answer the question and do not add knowledge that is not in the context. At most 12 notes, one per line."
)

HELPER = '''

RATIONALE_PROMPT = {prompt!r}


def _rationale_notes(question, context, tokenizer, model):
    """QASA stage 2: evidential notes extracted from the context for the question ('' on failure)."""
    try:
        messages = [{{"role": "system", "content": RATIONALE_PROMPT}},
                    {{"role": "user", "content": f"Context:\\n{{context}}\\n\\nQuestion: {{question}}"}}]
        notes = _generate_plain(tokenizer, model, messages, RATIONALE_TOKENS).strip()
        return notes if len(notes.split()) >= 5 else ""
    except Exception as e:
        print(f"[answer] rationale stage skipped: {{e!r}}")
        return ""
'''

OLD_MSG = '''        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _lean_user(question, evidence)},
        ]
'''
NEW_MSG = '''        user = _lean_user(question, evidence)
        if RATIONALE_MODE and index == 0 and evidence:
            notes = _rationale_notes(question, evidence, tokenizer, model)
            if notes:
                if RATIONALE_MODE == "notes":
                    user = _lean_user(question, "Evidence notes extracted from the sources:\\n" + notes)
                else:
                    block = f"\\n\\nEvidence notes extracted from the context above:\\n{notes}"
                    for anchor in (f"\\n\\nQuestion (answer this): {question}", f"\\n\\nQuestion: {question}"):
                        cut = user.rfind(anchor)
                        if cut >= 0:
                            user = user[:cut] + block + user[cut:]
                            break
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
'''


def build(name, mode):
    src, dst = ROOT / 'dist/submission_v93_base_candidate', ROOT / f'dist/submission_v103_{name}_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    assert s.count(OLD_MSG) == 1, 'message block'
    s = s.replace(OLD_MSG, NEW_MSG)
    s = s.replace('\n\ndef _lean_answer(', HELPER.format(prompt=RATIONALE_PROMPT) + '\n\ndef _lean_answer(', 1)
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    assert anchor in s
    s = s.replace(anchor, anchor + f'\nRATIONALE_MODE = {mode!r}  # QASA two-stage answering: "notes+ctx", "notes" or ""'
                  '\nRATIONALE_TOKENS = 320  # cap of the notes call')
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    build('notesctx', 'notes+ctx')
    build('notesonly', 'notes')
