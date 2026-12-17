"""v159 = v156 (or v158 with --src) + activation steering of the reader for AI-paper questions.

The direction comes from the STaR pairs (optimizer/lora/steer_vector.py: correct rewrite minus wrong base answer,
GER-steer layer selection). At load time forward hooks are put on the chosen decoder layers; they add
strength x (CAA norm) x direction to the residual stream, only while an AI-paper question is being answered.
Facility questions, and any failure to load the file, leave the model exactly as in the source package.

    python optimizer/make_v159.py results/lora/steer_star.pt 0.5 [--src dist/submission_v158_v156_star_adapter_candidate]
    python optimizer/make_v159.py --check
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
DST = ROOT / 'dist/submission_v159_steer_candidate'

LOAD_OLD = '''        _cache[model_id] = (tokenizer, model)
'''
LOAD_NEW = '''        _attach_steer(model)
        _cache[model_id] = (tokenizer, model)
'''
DEF_ANCHOR = 'def _load_now(model_id: str):\n'
DEF_NEW = '''READER_STEER = HERE / "reader_steer.pt"  # v159: steering vectors for the reader, AI-paper questions only
_STEER = {"on": False}


def _attach_steer(model):
    """Forward hooks that add the stored vectors to chosen decoder layers while _STEER["on"]; any failure leaves the
    model untouched."""
    if not READER_STEER.exists():
        return
    try:
        d = torch.load(READER_STEER, map_location="cpu")
        layers = None
        for name, mod in model.named_modules():
            if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList) and len(mod) > max(d["layers"]):
                layers = mod
                break
        if layers is None:
            print("[answer] steering skipped: no decoder layers found")
            return

        only = bool(d.get("answer_only"))
        gate = d.get("gate")  # probe on the last prompt position: steer only requests it flags (v169)
        if gate is not None:
            gw, gb, gt = gate["w"].float(), float(gate["b"]), float(gate["thr"])
            gcache = {}

            def gate_hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if _STEER["on"] and h.shape[1] > 32:  # the prompt pass: decide for this answer
                    w = gcache.get(h.device)
                    if w is None:
                        w = gcache[h.device] = gw.to(h.device)
                    _STEER["fire"] = float(h[0, -1].float() @ w) + gb > gt
                    print(f"[answer] steering gate {'on' if _STEER['fire'] else 'off'}")
                return None
            layers[int(gate["layer"])].register_forward_hook(gate_hook)

        adapt = d.get("adapt")  # per-token strength sigmoid((mid - h.u) / scale) (v169, after AIMES)
        reg = d.get("regions")  # one direction per topic region, picked by the prompt state (v170)
        if reg is not None:
            rc = reg["centroids"].float()
            rc = rc / rc.norm(dim=-1, keepdim=True)
            rcache = {}

            def region_hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if _STEER["on"] and h.shape[1] > 32:
                    c = rcache.get(h.device)
                    if c is None:
                        c = rcache[h.device] = rc.to(h.device)
                    x = h[0, -1].float()
                    _STEER["region"] = int((c @ (x / x.norm())).argmax())
                return None
            layers[int(reg["layer"])].register_forward_hook(region_hook)

        def hook(add, ad=None):
            cache = {}

            def f(_m, _inp, out):
                if not _STEER["on"] or (gate is not None and not _STEER.get("fire")):
                    return None
                h = out[0] if isinstance(out, tuple) else out
                if only and h.shape[1] > 32:  # answer-only steering: skip the prompt pass, steer decode steps
                    return None
                a = cache.get(h.device)
                if a is None:
                    a = cache[h.device] = add.to(device=h.device, dtype=h.dtype)
                k = _STEER.get("region", 0) if reg is not None else None
                if k is not None:
                    a = a[k]
                if ad is not None:
                    u = cache.get(("u", h.device))
                    if u is None:
                        u = cache[("u", h.device)] = ad[0].to(device=h.device, dtype=torch.float32)
                    mid, sc = (float(ad[1][k]), float(ad[2][k])) if k is not None else (ad[1], ad[2])
                    c = torch.sigmoid((mid - h.float() @ (u[k] if k is not None else u)) / sc)
                    a = (c[..., None] * a.float()).to(h.dtype)
                return (h + a,) + tuple(out[1:]) if isinstance(out, tuple) else h + a
            return f
        for i, (l, add) in enumerate(zip(d["layers"], d["add"])):
            if reg is not None:
                ad = (adapt["u"][i].float(), adapt["mid"][i].float(), adapt["scale"][i].float()) if adapt else None
            else:
                ad = (adapt["u"][i].float(), float(adapt["mid"][i]), float(adapt["scale"][i])) if adapt else None
            layers[l].register_forward_hook(hook(add, ad))
        print(f"[answer] reader steering on {len(d['layers'])} layers")
    except Exception as e:
        print(f"[answer] steering skipped: {e!r}")


def _steered(question, call):
    """Steering on for AI-paper questions only; facility questions (or a failed check) run unchanged."""
    try:
        _STEER["on"] = READER_STEER.exists() and not _facility(question)
        _STEER["fire"] = False
        _STEER["region"] = 0
    except Exception:
        _STEER["on"] = False
    try:
        return call()
    finally:
        _STEER["on"] = False


'''
CALLS = ['            text = _generate_plain(tokenizer, model, messages, cap if index == 0 else min(512, cap))\n',
         '            text = _reader_generate(question, tokenizer, model, messages, cap if index == 0 else min(512, cap))\n']
CHANGELOG = '''# v159 change log

v159 = {src} + activation steering of the reader for AI-paper questions (`reader_steer.pt`, strength {m:g},
{n} layers; direction from STaR pairs, GER-steer layer selection). Facility questions run without it. `main.py` and
the new file are the only differences from {src}.

'''


def patch(text):
    for old in (LOAD_OLD, DEF_ANCHOR):
        assert text.count(old) == 1, old
    call = [c for c in CALLS if text.count(c) == 1]
    assert len(call) == 1, 'generation call not found'
    c = call[0]
    text = text.replace(c, c.replace('text = ', 'text = _steered(question, lambda: ').rstrip('\n') + ')\n')
    text = text.replace(LOAD_OLD, LOAD_NEW)
    return text.replace(DEF_ANCHOR, DEF_NEW + DEF_ANCHOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('steer', nargs='?')
    ap.add_argument('strength', nargs='?', type=float)
    ap.add_argument('--src', default=str(SRC))
    ap.add_argument('--dst', default=str(DST), help='output package folder')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--gate', default='', help='gate_probe.py gate.pt: steer only requests the probe flags')
    a = ap.parse_args()
    dst = Path(a.dst).resolve()
    src = Path(a.src).resolve()
    if a.check:
        out = patch((src / 'main.py').read_text(encoding='utf-8-sig'))
        compile(out, 'main.py', 'exec')
        print(f'patch applies to {src.name} and compiles; {out.count("_steered(")} references to _steered')
        return
    import torch
    d = torch.load(a.steer)
    reg = d.get('regions')
    if reg is None:
        add = [(a.strength * float(n) * v.float()).to(torch.bfloat16) for v, n in zip(d['vectors'], d['norms'])]
        adapt = dict(u=[v.float() for v in d['vectors']], mid=d['mid'].float(), scale=d['scale'].float()) if 'mid' in d else None
    else:  # vectors regions x layers x hidden: per layer a regions x hidden table
        V, N = d['vectors'].float(), d['norms'].float()
        add = [(a.strength * N[:, i, None] * V[:, i]).to(torch.bfloat16) for i in range(V.shape[1])]
        adapt = dict(u=[V[:, i] for i in range(V.shape[1])], mid=[d['mid'][:, i].float() for i in range(V.shape[1])],
                     scale=[d['scale'][:, i].float() for i in range(V.shape[1])]) if 'mid' in d else None
        reg = dict(layer=int(reg['layer']), centroids=reg['centroids'].float())
    gate = None
    if a.gate:
        g = torch.load(a.gate)
        gate = dict(layer=int(g['layer']), w=g['w'].float(), b=float(g['b']), thr=float(g['thr']))
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    p.write_text(patch(p.read_text(encoding='utf-8-sig')), encoding='utf-8')
    torch.save(dict(layers=[int(l) for l in d['layers']], add=add, answer_only=bool(d.get('answer_only')), gate=gate,
                    adapt=adapt, regions=reg),
               dst / 'reader_steer.pt')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG.format(src=src.name, m=a.strength, n=len(add)) + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print(f'built {dst.name} from {src.name}, strength {a.strength:g}')


if __name__ == '__main__':
    main()
