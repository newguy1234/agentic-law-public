"""v167 = the AI-prompt build the GCAD vectors were made from, plus GCAD gated attention steering on AI answers.

Base: v166 (searched AI prompt) when the prompt search won on held-out pairs and dist/submission_v166_ga_prompt_candidate
exists, else v156. The GCAD vectors were extracted with that same prompt (gcad.py: GA winner if it won, else v156's),
so base and vectors always match. Steering (optimizer/gcad_steer.py) runs only inside _generate_plain, only for
non-facility questions, only on answer positions, with the c that won on held-out pairs (results/lora/gcad/result.json).
Facility answers are unsteered and their prompts unchanged. Any steering error leaves the model unsteered.

    python optimizer/make_v167.py            # refuses unless gcad result.json says wins
    python optimizer/make_v167.py --force --c 2 --vectors X.pt --dst DIR   # inspection / tests
"""
import argparse
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
V156 = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
V166 = ROOT / 'dist/submission_v166_ga_prompt_candidate'
GA = ROOT / 'results/lora/prompt_ga/result.json'
GC = ROOT / 'results/lora/gcad'
DST = ROOT / 'dist/submission_v167_gcad_candidate'

PATCHES = [
    ("ROUTED_STOP = True\n",
     "ROUTED_STOP = True\n"
     "GCAD_C = {c!r}  # v167: GCAD gated attention steering strength on AI answers (0 = off)\n"
     "_GCAD_BOX = {{}}  # 'steer': GcadSteer once the model is loaded; 'on': steer the next _generate_plain call\n"),
    ("        model.eval()\n",
     "        model.eval()\n"
     "        if GCAD_C:\n"
     "            try:  # v167: hooks stay inactive except inside _generate_plain for AI questions\n"
     "                from gcad_steer import GcadSteer\n"
     "                _GCAD_BOX['steer'] = GcadSteer(model, HERE / 'gcad_vectors.pt', GCAD_C)\n"
     "            except Exception as e:\n"
     "                print(f\"[answer] GCAD steering off: {e!r}\")\n"),
    ('        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)\n'
     "    inputs = inputs.to(model.device)\n    kwargs = dict(",
     '        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)\n'
     "    inputs = inputs.to(model.device)\n"
     "    _steer, _on = _GCAD_BOX.get('steer'), bool(_GCAD_BOX.pop('on', False))\n"
     "    if _steer is not None:\n"
     "        _steer.active, _steer.prompt_len = _on, int(inputs['input_ids'].shape[-1])\n"
     "    kwargs = dict("),
    ("            output = model.generate(**inputs, **kwargs)\n"
     "    return tokenizer.decode(output[0][inputs[\"input_ids\"].shape[-1]:], skip_special_tokens=True).strip()\n",
     "            output = model.generate(**inputs, **kwargs)\n"
     "    if _steer is not None:\n"
     "        _steer.active = False\n"
     "    return tokenizer.decode(output[0][inputs[\"input_ids\"].shape[-1]:], skip_special_tokens=True).strip()\n"),
    ("        messages = [\n            {\"role\": \"system\", \"content\": system},\n",
     "        try:  # v167: steer AI answers only\n"
     "            _GCAD_BOX['on'] = bool(GCAD_C) and not _facility(question)\n"
     "        except Exception:\n"
     "            _GCAD_BOX['on'] = False\n"
     "        messages = [\n            {\"role\": \"system\", \"content\": system},\n"),
]
CHANGELOG = '''# v167 change log

v167 = {src} plus GCAD gated attention steering (optimizer/gcad_steer.py, vectors from optimizer/lora/gcad.py) on
non-facility answers, c = {c:g}. Facility answers are unsteered and all prompts equal {src}. Held-out margin: c=0
{h0:+.4f}, c={c:g} {hc:+.4f}. Files differing from {src}: main.py, gcad_steer.py, gcad_vectors.pt, CHANGELOG.md.

'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--c', type=float)
    ap.add_argument('--vectors', default=str(GC / 'gcad_vectors.pt'))
    ap.add_argument('--dst', default=str(DST))
    a = ap.parse_args()
    res = json.load(open(GC / 'result.json', encoding='utf-8')) if (GC / 'result.json').exists() else {}
    if not res.get('wins') and not a.force:
        raise SystemExit('GCAD did not beat c=0 on held-out pairs; nothing built')
    c = a.c if a.c is not None else float(res['best_c'])
    held = {float(k): v for k, v in res.get('held', {}).items()}
    ga_won = GA.exists() and json.load(open(GA, encoding='utf-8')).get('best_beats_base')
    src = V166 if ga_won else V156
    if ga_won and not V166.exists():
        raise SystemExit('the prompt search won but v166 is not built: run optimizer/make_v166.py first')
    v = torch.load(a.vectors, map_location='cpu')
    vec = dict(layers=list(v['layers']), delta=[t.float().contiguous() for t in v['delta']],
               mu=[float(x) for x in v['mu']], sd=[float(x) for x in v['sd']])

    dst = Path(a.dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'optimizer/gcad_steer.py', dst / 'gcad_steer.py')
    torch.save(vec, dst / 'gcad_vectors.pt')
    p = dst / 'main.py'
    text = p.read_text(encoding='utf-8-sig')
    for old, new in PATCHES:
        assert text.count(old) == 1, f'patch point not found once: {old[:60]!r}'
        text = text.replace(old, new.format(c=c) if '{c' in new else new.replace('{{}}', '{}'))
    compile(text, 'main.py', 'exec')
    p.write_text(text, encoding='utf-8')
    cl = dst / 'CHANGELOG.md'
    cl.write_text(CHANGELOG.format(src=src.name, c=c, h0=held.get(0.0, float('nan')), hc=held.get(c, float('nan')))
                  + cl.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print(f'built {dst.name} from {src.name}, c={c:g}')


if __name__ == '__main__':
    main()
