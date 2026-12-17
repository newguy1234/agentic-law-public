"""Train a LoRA adapter for the reader on results/lora/train_raw.jsonl (run on a rented GPU with 48 GB or more,
never on the development laptop).

The base model is loaded in 4-bit (QLoRA, Dettmers et al. 2023); the adapter is later applied to the bf16 model on
the competition server. The loss covers the answer tokens only; the prompt is exactly the package's request.

    pip install "torch==2.8.0" "transformers==5.17.0" "peft==0.21.0" "bitsandbytes==0.50.2" "accelerate==1.15.0"
    python train_lora.py --data train_raw.jsonl --out reader_adapter [--epochs 2] [--rank 16] [--min-support 0.6]

Writes <out>/adapter_model.safetensors + adapter_config.json (ship this folder inside the package) and
<out>/train_log.jsonl. Restartable from the last saved epoch with --resume.
"""
import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch

MODEL = 'allenai/Olmo-3.1-32B-Instruct'


WORD = re.compile(r'[a-z0-9]{4,}')


def shrink(user, answer, budget, tok, rng):
    """Cut the context of a request to about `budget` tokens for small-memory training: keep the passages that
    share most content words with the reference answer, fill the rest with randomly chosen other passages
    (the distractors), and keep the original passage order."""
    i, j = user.index('Context:\n') + len('Context:\n'), user.rindex('\n\nQuestion (answer this)')
    blocks = re.split(r'\n(?=\[[A-Z]\d+\] )', user[i:j])
    size = [len(tok(b, add_special_tokens=False).input_ids) + 1 for b in blocks]
    if sum(size) <= budget:
        order = list(range(len(blocks)))
        rng.shuffle(order)  # IN2-style: the answer passages land at any position, not only where retrieval put them
        return user[:i] + '\n'.join(blocks[k] for k in order) + user[j:]
    words = set(WORD.findall(answer.lower()))
    score = [len(words & set(WORD.findall(b.lower()))) for b in blocks]
    best = sorted(range(len(blocks)), key=lambda k: -score[k])[:3]
    rest = [k for k in range(len(blocks)) if k not in best]
    rng.shuffle(rest)
    keep, used = [], 0
    for k in best + rest:
        if used + size[k] <= budget:
            keep.append(k)
            used += size[k]
    if not keep:  # one very long passage: cut it
        keep = [best[0]]
        blocks[best[0]] = tok.decode(tok(blocks[best[0]], add_special_tokens=False).input_ids[:budget])
    rng.shuffle(keep)  # IN2-style position randomisation (An et al. 2024): evidence anywhere, including the middle
    return user[:i] + '\n'.join(blocks[k] for k in keep) + user[j:]


def load_rows(path, min_support, max_prompt_tokens, tok, context_tokens=0, seed=83):
    rows = []
    rng = random.Random(seed)
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        words = len(r['answer'].split())
        if r["support"] < min_support or not 8 <= words <= 320:  # self answers run longer than references
            continue
        if context_tokens and 'Context:\n' in r['messages'][1]['content']:
            r['messages'][1]['content'] = shrink(r['messages'][1]['content'], r['answer'], context_tokens, tok, rng)
        prompt = tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False).input_ids
        a = tok(r['answer'].strip() + tok.eos_token, add_special_tokens=False).input_ids
        if len(p) > max_prompt_tokens:
            continue
        rows.append(dict(id=r['id'], paper=r['paper'], prompt=p, answer=a))
    return rows


def split(rows, seed, share=0.05):
    """Hold out whole papers for validation."""
    papers = sorted({r['paper'] for r in rows})
    random.Random(seed).shuffle(papers)
    held = set(papers[:max(1, int(len(papers) * share))])
    return [r for r in rows if r['paper'] not in held], [r for r in rows if r['paper'] in held]


def batch(r, device):
    ids = torch.tensor([r['prompt'] + r['answer']], device=device)
    labels = ids.clone()
    labels[:, :len(r['prompt'])] = -100
    return ids, labels


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    total = n = 0
    for r in rows:
        ids, labels = batch(r, device)
        try:
            total += model(input_ids=ids, labels=labels).loss.item() * len(r['answer'])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        n += len(r['answer'])
    model.train()
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='train_raw.jsonl')
    ap.add_argument('--out', default='reader_adapter')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--accumulate', type=int, default=16)
    ap.add_argument('--min-support', type=float, default=0.6)
    ap.add_argument('--max-prompt-tokens', type=int, default=11000)
    ap.add_argument('--seed', type=int, default=83)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--context-tokens', type=int, default=0,
                    help='cut each context to about this many tokens (24 GB GPU: 2500); 0 keeps the full context')
    ap.add_argument('--max-tokens', type=int, default=0,
                    help='skip examples longer than this (prompt + answer); 24 GB GPU: 2000')
    ap.add_argument('--memory-fraction', type=float, default=0,
                    help='cap torch GPU memory (e.g. 0.88): an example past it is skipped as out-of-memory instead of spilling into shared system memory')
    ap.add_argument('--limit', type=int, default=0, help='train on the first N examples only (smoke test)')
    ap.add_argument('--dry-run', action='store_true', help='tokenise and report the data, load nothing')
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = load_rows(a.data, a.min_support, a.max_prompt_tokens, tok, a.context_tokens, a.seed)
    train, val = split(rows, a.seed)
    if a.max_tokens:  # one over-long example pushes a 24 GB card into shared memory and slows every later step 5x
        train = [r for r in train if len(r['prompt']) + len(r['answer']) <= a.max_tokens]
        val = [r for r in val if len(r['prompt']) + len(r['answer']) <= a.max_tokens]
    if a.limit:
        train, val = train[:a.limit], val[:max(2, a.limit // 10)]
    tokens = sum(len(r['prompt']) + len(r['answer']) for r in train)
    print(f'examples: train {len(train)}, validation {len(val)} (papers held out); '
          f'train tokens per epoch {tokens / 1e6:.1f}M; mean prompt {tokens // max(1, len(train))} tokens', flush=True)
    if a.dry_run:
        return

    from peft import LoraConfig, PeftModel, get_peft_model
    torch.manual_seed(a.seed)
    if a.memory_fraction:  # Windows otherwise spills into system RAM and every later step runs 5-10x slower
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction, 0)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, device_map={'': 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                               bnb_4bit_compute_dtype=torch.bfloat16))
    # Manual k-bit preparation: peft's helper casts the embeddings to float32 (about 1 GB more), too much on 24 GB.
    for p_ in model.parameters():
        p_.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()  # checkpointed blocks need an input that requires grad
    model.config.use_cache = False
    print(f'GPU memory after loading: {torch.cuda.memory_allocated() / 2**30:.1f} GB', flush=True)
    names = {n.split('.')[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) or 'Linear4bit' in type(m).__name__}
    targets = [t for t in ('q_proj', 'k_proj', 'v_proj', 'o_proj') if t in names]
    assert targets, f'no attention projections found among {sorted(names)}'
    print('LoRA targets:', targets, flush=True)
    out = Path(a.out)
    start = 0
    if a.resume and (out / 'adapter_config.json').exists():
        model = PeftModel.from_pretrained(model, str(out), is_trainable=True)
        start = json.loads((out / 'state.json').read_text())['epochs_done']
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias='none',
                                                 target_modules=targets, task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_total = math.ceil(len(train) / a.accumulate) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
    for _ in range(math.ceil(len(train) / a.accumulate) * start):
        sched.step()
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8')
    print(f'validation loss before training: {evaluate(model, val, 0):.4f}', flush=True)
    model.train()
    for epoch in range(start, a.epochs):
        order = train[:]
        random.Random(a.seed + epoch).shuffle(order)
        t0, running = time.time(), 0.0
        for i, r in enumerate(order, 1):
            ids, labels = batch(r, 0)
            try:
                loss = model(input_ids=ids, labels=labels).loss
                (loss / a.accumulate).backward()
                running += loss.item()
            except torch.cuda.OutOfMemoryError:
                n_tokens = ids.shape[1]
                loss = ids = labels = None  # the failed example's graph must not stay alive, or every later step fails too
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f'  out of memory on {r["id"]} ({n_tokens} tokens): skipped', flush=True)
                continue
            if i % a.accumulate == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if i <= 5 or a.limit:  # per-step timing and memory for smoke tests
                print(f'  step {i}: {ids.shape[1]} tokens, loss {loss.item():.3f}, {time.time() - t0:.0f}s since epoch start, '
                      f'peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
            if i % 50 == 0:
                rate = (time.time() - t0) / i
                print(f'epoch {epoch + 1} {i}/{len(order)} loss {running / 50:.4f} {rate:.1f}s/example '
                      f'(epoch ends in {(len(order) - i) * rate / 60:.0f} min) '
                      f'peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
                log.write(json.dumps(dict(epoch=epoch + 1, step=i, loss=running / 50)) + '\n')
                log.flush()
                running = 0.0
        v = evaluate(model, val, 0)
        print(f'epoch {epoch + 1} done: validation loss {v:.4f}', flush=True)
        log.write(json.dumps(dict(epoch=epoch + 1, validation_loss=v)) + '\n')
        log.flush()
        model.save_pretrained(str(out))
        (out / 'state.json').write_text(json.dumps(dict(epochs_done=epoch + 1, validation_loss=v)))
        model.save_pretrained(str(out) + f'_epoch{epoch + 1}')  # every epoch kept: pick by validation loss and dev answers
    print('TRAIN_DONE', flush=True)


if __name__ == '__main__':
    main()
