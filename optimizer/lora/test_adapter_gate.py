"""CPU test of v149's adapter code on a tiny random model: attached adapter changes the output, the facility
gate restores the base output exactly, and a broken adapter folder falls back to the base model.

    python optimizer/lora/test_adapter_gate.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))
import make_v149  # noqa: E402


def tiny():
    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=32, n_embd=16, n_layer=2, n_head=2))
    m.eval()
    return m


def main():
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    base_logits = tiny()(ids).logits
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / 'good' / 'reader_adapter'
        tuned = get_peft_model(tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=['c_attn'], task_type='CAUSAL_LM'))
        with torch.no_grad():
            for n, p in tuned.named_parameters():
                if 'lora_B' in n:
                    p.add_(0.5)  # a trained adapter has non-zero B
        tuned.save_pretrained(str(good))
        calls = []

        def space(here, facility):
            ns = dict(HERE=here, _facility=lambda q: facility, torch=torch,
                      _generate_plain=lambda tok, model, messages, cap: calls.append(model(ids).logits) or 'text')
            exec(make_v149.DEF_NEW, ns)
            return ns
        # 1. adapter attached, AI question: output differs from the base
        ns = space(good.parent, False)
        model = ns['_attach_adapter'](tiny())
        assert hasattr(model, 'disable_adapter')
        ns['_reader_generate']('q', None, model, [], 10)
        assert not torch.allclose(calls[-1], base_logits), 'adapter had no effect'
        # 2. same model, facility question: exactly the base output
        ns['_facility'] = lambda q: True
        ns['_reader_generate']('q', None, model, [], 10)
        assert torch.equal(calls[-1], base_logits), 'facility output differs from the base model'
        # 3. and the adapter is back on afterwards
        ns['_facility'] = lambda q: False
        ns['_reader_generate']('q', None, model, [], 10)
        assert not torch.allclose(calls[-1], base_logits)
        # 4. gate error counts as facility (adapter off)
        def boom(q):
            raise RuntimeError('gate')
        ns['_facility'] = boom
        ns['_reader_generate']('q', None, model, [], 10)
        assert torch.equal(calls[-1], base_logits)
        # 5. no adapter folder: base model returned unchanged
        ns = space(Path(tmp) / 'none', False)
        m = tiny()
        assert ns['_attach_adapter'](m) is m
        # 6. broken adapter (config present, weights for another shape): base behaviour kept
        bad = Path(tmp) / 'bad' / 'reader_adapter'
        other = get_peft_model(GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=32, n_embd=32, n_layer=2, n_head=2)),
                               LoraConfig(r=4, target_modules=['c_attn'], task_type='CAUSAL_LM'))
        other.save_pretrained(str(bad))
        ns = space(bad.parent, False)
        m = ns['_attach_adapter'](tiny())
        ns['_reader_generate']('q', None, m, [], 10)
        assert torch.equal(calls[-1], base_logits), 'broken adapter changed the output'
        # 7. corrupt config: base behaviour kept
        (bad / 'adapter_config.json').write_text('{not json', encoding='utf-8')
        m = ns['_attach_adapter'](tiny())
        ns['_reader_generate']('q', None, m, [], 10)
        assert torch.equal(calls[-1], base_logits)
    print('ALL 7 CHECKS PASSED')


if __name__ == '__main__':
    main()
