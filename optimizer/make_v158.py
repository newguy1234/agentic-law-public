"""v158 = v156 (v153 + table skip) + a reader adapter (LoRA) trained on the model's own correct answers plus STaR-corrected answers, used for AI-paper questions only.

New capability: the frozen reader gets low-rank weight updates trained on public paper-QA data with the package's
own retrieved contexts (optimizer/lora/). The adapter is attached without merging; facility questions run with the
adapter switched off, so their requests and weights are exactly v156's. If the adapter folder is missing or fails
to load, the package answers with the base model (= v156).

    python optimizer/make_v158.py <adapter_folder>        # e.g. results/lora/reader_adapter_star
    python optimizer/make_v158.py --check                 # apply the code patch only, to a scratch copy of main.py
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
DST = ROOT / 'dist/submission_v158_v156_star_adapter_candidate'

LOAD_OLD = '''        model.eval()
        _cache[model_id] = (tokenizer, model)
'''
LOAD_NEW = '''        model.eval()
        model = _attach_adapter(model)
        _cache[model_id] = (tokenizer, model)
'''
DEF_ANCHOR = 'def _load_now(model_id: str):\n'
DEF_NEW = '''READER_ADAPTER = HERE / "reader_adapter"  # v149: LoRA weights for the reader, AI-paper questions only


def _attach_adapter(model):
    """Attach the trained adapter without merging; any failure leaves the base model untouched."""
    if not (READER_ADAPTER / "adapter_config.json").exists():
        return model
    try:
        from peft import PeftModel
        tuned = PeftModel.from_pretrained(model, str(READER_ADAPTER))
        tuned.eval()
        print("[answer] reader adapter attached")
        return tuned
    except Exception as e:
        print(f"[answer] reader adapter skipped: {e!r}")
        try:  # a partly attached adapter must not stay in the model
            base = getattr(model, "base_model", None)
            if base is not None and hasattr(base, "unload"):
                return base.unload()
        except Exception as e2:
            print(f"[answer] adapter unload failed: {e2!r}")
        return model


def _reader_generate(question, tokenizer, model, messages, max_new_tokens: int) -> str:
    """Facility questions run with the adapter off (exactly the base model); all others with it on."""
    if hasattr(model, "disable_adapter"):
        try:
            off = bool(_facility(question))
        except Exception:
            off = True
        if off:
            with model.disable_adapter():
                return _generate_plain(tokenizer, model, messages, max_new_tokens)
    return _generate_plain(tokenizer, model, messages, max_new_tokens)


'''
CALL_OLD = '            text = _generate_plain(tokenizer, model, messages, cap if index == 0 else min(512, cap))\n'
CALL_NEW = '            text = _reader_generate(question, tokenizer, model, messages, cap if index == 0 else min(512, cap))\n'
CHANGELOG = '''# v158 change log

v158 = v156 + reader adapter (own correct answers + STaR corrections) (`reader_adapter/`, LoRA) for AI-paper questions; facility questions run with
the adapter off. `main.py` and the new folder are the only differences from v156.

'''


def patch(text):
    for old in (LOAD_OLD, DEF_ANCHOR, CALL_OLD):
        assert text.count(old) == 1, old
    text = text.replace(LOAD_OLD, LOAD_NEW).replace(CALL_OLD, CALL_NEW)
    return text.replace(DEF_ANCHOR, DEF_NEW + DEF_ANCHOR)


def main():
    if sys.argv[1:] == ['--check']:
        out = patch((SRC / 'main.py').read_text(encoding='utf-8-sig'))
        compile(out, 'main.py', 'exec')
        print('patch applies and compiles;', out.count('_reader_generate'), 'references to _reader_generate')
        return
    adapter = Path(sys.argv[1]).resolve()
    assert (adapter / 'adapter_config.json').exists() and (adapter / 'adapter_model.safetensors').exists(), adapter
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    p = DST / 'main.py'
    p.write_text(patch(p.read_text(encoding='utf-8-sig')), encoding='utf-8')
    (DST / 'reader_adapter').mkdir()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        shutil.copy2(adapter / name, DST / 'reader_adapter' / name)
    c = DST / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    size = sum(f.stat().st_size for f in DST.rglob('*') if f.is_file()) / 1e6
    print(f'built {DST.name}: {size:.0f} MB uncompressed (limit 1,000 MB)')


if __name__ == '__main__':
    main()
