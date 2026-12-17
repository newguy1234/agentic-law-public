"""Generate-and-judge test of hand-written AI prompt variants (no margin scoring).

Two margin-scored searches (prompt GA round 1, GCAD) won on teacher-forced margins and lost on generated answers, so
variants here are judged only on generated dev answers. Variants target v156's own failures: 7 of its 36 wrong dev
answers say the paper "does not state/discuss" while the reference gives an answer.

    python prompt_try.py            # generates results/lora/ptry/dev_answers_<name>.jsonl for every variant
"""
import json
import sys
from pathlib import Path

import prompt_ga as g

OUT = g.L / 'ptry'
NOSUPPORT = 'Do not add specific claims that the context does not support. '
VARIANTS = {
    # replace the no-unsupported-claims sentence by an instruction not to refuse
    'answer_best': ('If the context does not state the answer word for word, give the answer that the paper\'s evidence '
                    'best supports instead of saying it is not stated. '),
    # drop the sentence
    'no_nosupport': '',
}


def variant_prompt(base, repl):
    assert NOSUPPORT in base, base
    return base.replace(NOSUPPORT, repl)


def main():
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from gen_dev import MODEL, run
    names = sys.argv[1:] or list(VARIANTS)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {json.loads(l)['id']: json.loads(l) for l in open(g.L / 'dev_prompts.jsonl', encoding='utf-8')}
    base_ans = {json.loads(l)['id']: l for l in open(g.L / 'dev_answers_base.jsonl', encoding='utf-8')}
    ai_ids = [k for k in base_ans if g.STOP_MARK in rows[k]['messages'][0]['content']
              and g.ANCHOR in rows[k]['messages'][0]['content']]
    base_prompt = rows[ai_ids[0]]['messages'][0]['content'].split(g.ANCHOR, 1)[0] + g.ANCHOR
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    for name in names:
        prompt = variant_prompt(base_prompt, VARIANTS[name])
        print(f'variant {name}: {prompt}', flush=True)
        path = OUT / f'dev_answers_{name}.jsonl'
        done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
        with open(path, 'a', encoding='utf-8') as f:
            for k in base_ans:
                if k not in ai_ids and k not in done:
                    f.write(base_ans[k].rstrip('\n') + '\n')
        ai_rows = [dict(rows[k], messages=g.with_prompt(rows[k], prompt)) for k in ai_ids]
        run(model, tok, ai_rows, str(path))
        print(f'GEN_DONE {name}', flush=True)
    print('PTRY_GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
