"""v166 = v156 with the AI-question system prompt replaced by the prompt search's winner (optimizer/lora/prompt_ga.py).

The search scored prompts by activations (teacher-forced log p(correct) - log p(wrong) on dev questions where answers
disagree) and kept the best one only if it also beat v156's prompt on held-out pairs (results/lora/prompt_ga/result.json,
best_beats_base). Facility (DONES) questions keep system_prompt.txt byte-identical; non-facility questions get the
searched prompt in place of system_prompt.txt + the routed stop sentence, exactly as the dev answers were generated
(prompt_ga.with_prompt keeps everything after the 150-word anchor, i.e. the calculation instructions). The derive
sentence still applies when the searched prompt keeps its anchor (2 of 149 AI dev prompts are affected either way).

    python optimizer/make_v166.py            # refuses unless best_beats_base is true
    python optimizer/make_v166.py --force    # build anyway (inspection only)
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
DST = ROOT / 'dist/submission_v166_ga_prompt_candidate'
RESULT = ROOT / 'results/lora/prompt_ga/result.json'
ANCHOR = 'Keep the answer under 150 words.'

OLD_STOP = ("        if ROUTED_STOP and not _facility(question) and _STOP_ANCHOR in system:\n"
            "            system = system.replace(_STOP_ANCHOR, _STOP_SENTENCE + _STOP_ANCHOR, 1)\n")
NEW_STOP = ("        if ROUTED_STOP and not _facility(question) and _STOP_ANCHOR in system and not _ga:\n"
            "            system = system.replace(_STOP_ANCHOR, _STOP_SENTENCE + _STOP_ANCHOR, 1)\n")
OLD_START = "        system, cap = LEAN_PROMPT, MAX_NEW_TOKENS\n"
NEW_START = ("        system, cap = LEAN_PROMPT, MAX_NEW_TOKENS\n"
             "        _ga = False\n"
             "        try:  # v166: searched prompt for non-facility questions (facility prompts unchanged)\n"
             "            if AI_PROMPT and not _facility(question):\n"
             "                system, _ga = AI_PROMPT, True\n"
             "        except Exception as e:\n"
             "            print(f\"[answer] AI prompt skipped: {e!r}\")\n")
OLD_DEF = "ROUTED_STOP = True\n"
CHANGELOG = '''# {ver} change log

{ver} = {src} with the system prompt for non-facility (AI-paper) questions replaced by the activation-scored prompt
search's winner (optimizer/lora/prompt_ga.py, results/lora/prompt_ga/result.json). Facility prompts are byte-identical.
Held-out margin: base {hb:+.4f}, searched {hc:+.4f}. Prompt:

{prompt}

`main.py` and this file are the only differences from {src}.

'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--result', default=str(RESULT))
    ap.add_argument('--dst', default=str(DST))
    ap.add_argument('--version', default='v166', help='label in CHANGELOG.md and main.py (v168 = round-2 prompt)')
    a = ap.parse_args()
    res = json.load(open(a.result, encoding='utf-8'))
    dst = Path(a.dst)
    if not res.get('best_beats_base') and not a.force:
        raise SystemExit('the searched prompt did not beat the base on held-out pairs; nothing built')
    best = res['best']
    prompt = ' '.join(best['s']).strip()
    if not prompt.endswith(ANCHOR):
        prompt = f'{prompt} {ANCHOR}'
    assert prompt.count(ANCHOR) == 1, 'anchor must occur once'
    base_held = res['base']['margin']

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    text = p.read_text(encoding='utf-8-sig')
    for old in (OLD_STOP, OLD_START, OLD_DEF):
        assert text.count(old) == 1, f'patch point not found once: {old[:50]!r}'
    out = text.replace(OLD_STOP, NEW_STOP).replace(OLD_START, NEW_START)
    out = out.replace(OLD_DEF, OLD_DEF + f'AI_PROMPT = {prompt!r}  # v166: prompt search winner (AI questions only)\n')
    compile(out, 'main.py', 'exec')
    p.write_text(out, encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG.format(ver=a.version, src=SRC.name, hb=base_held, hc=best['margin'], prompt=prompt)
                 + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print(f'built {dst.name} from {SRC.name}\nAI prompt: {prompt}')


if __name__ == '__main__':
    main()
