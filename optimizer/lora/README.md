# Reader adapter (LoRA)

A trained low-rank adapter for the frozen reader, used for AI-paper questions only. The competition rules list
adapters among the allowed auxiliary files, and `peft 0.21.0` is installed on the server.

Method: retrieval-augmented fine-tuning (RAFT, Zhang et al. 2024) with QLoRA (Dettmers et al. 2023). Each training
example is the package's exact request (its system prompt and its own retrieved context, distractors included) with
the dataset's reference answer as the target.

## Steps

| Step | Where | Command |
|---|---|---|
| 1. Training set | this PC, CPU | `python optimizer/lora/build_trainset.py` -> `results/lora/train_raw.jsonl` |
| 2. Dev requests | this PC, CPU | `python optimizer/lora/export_dev_prompts.py` -> `results/lora/dev_prompts.jsonl` |
| 3. Train | rented GPU, 80 GB | `python train_lora.py --data train_raw.jsonl --out reader_adapter --epochs 2` |
| 4. Dev answers | same GPU | `python gen_dev.py --prompts dev_prompts.jsonl --adapters reader_adapter_epoch1 reader_adapter_epoch2` |
| 5. Judge | this PC, experiment server | `python optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_reader_adapter_epoch2.jsonl` |
| 6. Package | this PC | `python optimizer/make_v149.py results/lora/reader_adapter_epoch2` |

Copy to the GPU machine: `train_lora.py`, `gen_dev.py`, `train_raw.jsonl`, `dev_prompts.jsonl`. Copy back: the
`reader_adapter_epoch*` folders and the `dev_answers_*.jsonl` files (into `results/lora/`).

Check the data first without loading the model: `python train_lora.py --data train_raw.jsonl --dry-run`.

## Data

- QASA answerable questions and SciDQA questions whose paper is local; every paper used by a local dev question
  (spiqaB60, scidqa60) is excluded. No facility (DONES) data: none of usable quality exists.
- Kept for training: answers of 8 to 200 words whose content words are at least 60% present in the context
  (`--min-support`), so the adapter is not trained to state what the context does not contain.
- 5% of papers are held out for the validation loss.

## Safety in the package (`optimizer/make_v149.py`)

- Facility questions run inside `model.disable_adapter()`: same weights and requests as v143.
- Missing or broken adapter folder: the base model answers (v143 behaviour).
- `python optimizer/lora/test_adapter_gate.py` checks all of this on a tiny CPU model.

Never train on the development laptop (see the GPU fault note); steps 3 and 4 are for a rented GPU.
