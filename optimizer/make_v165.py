"""v165 = v156 with one meaning-preserving rewording of the AI-only stop sentence (the neutral-change test).

Five builds scored exactly 137/210 live (v106, v121, v159, v161, v164); the last three were each one AI-answer change
from v156 (146/210) and each lost about three AI questions. v165 asks whether ANY perturbation of the AI answers
does that: the stop sentence is added only for non-facility (AI) questions, so DONES prompts stay byte-identical and
only the AI answers can move. 65.24 again -> v156's AI score is a lucky draw and AI-answer changes cannot be selected
on the visible half; 69.52 -> the earlier changes really hurt.

    python optimizer/make_v165.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
DST = ROOT / 'dist/submission_v165_neutral_candidate'

OLD = ("_STOP_SENTENCE = ('Stop as soon as the question is answered: no background it did not ask for, no restating of the '\n"
       "                  'context, no closing summary. ')\n")
NEW = ("_STOP_SENTENCE = ('Stop once the question has been answered: no background it did not ask for, no restating of the '\n"
       "                  'context, no closing summary. ')  # v165: neutral rewording (AI questions only)\n")
CHANGELOG = '''# v165 change log

v165 = {src} with the AI-only stop sentence reworded without changing its meaning ("Stop as soon as the question is
answered" -> "Stop once the question has been answered"). Neutral-change test: DONES prompts are byte-identical;
only AI answers can move. `main.py` and this file are the only differences from {src}.

'''


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    p = DST / 'main.py'
    text = p.read_text(encoding='utf-8-sig')
    assert text.count(OLD) == 1, 'stop sentence not found'
    out = text.replace(OLD, NEW)
    compile(out, 'main.py', 'exec')
    p.write_text(out, encoding='utf-8')
    c = DST / 'CHANGELOG.md'
    c.write_text(CHANGELOG.format(src=SRC.name) + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print(f'built {DST.name} from {SRC.name}')


if __name__ == '__main__':
    main()
