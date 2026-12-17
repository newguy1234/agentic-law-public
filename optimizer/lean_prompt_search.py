"""Bounded, resumable instruction search with a frozen final comparison."""
import argparse
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from lean_prompt_ab import ROOT, QASA, load_qasa, save, ollama_shim

MUTATIONS = {
    'coverage': 'Before answering, identify every requested part and ensure each is addressed. For comparisons, cover the same requested dimensions for every named item.',
    'paper_match': 'For a paper-specific question, match the named method and setting before using a passage. Do not substitute a similar paper or general background for that paper\'s findings.',
    'conditions': 'When passages differ, distinguish their conditions and sources before drawing a conclusion. Check whether a rule is conditional, reversed, or has an exception.',
    'fact_check': 'Before finishing, check numbers, units, directions, and qualifications against the evidence. Remove unsupported specific details while retaining supported parts of the answer.',
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def paired(report, candidate):
    base = {r['id']: r for r in report['baseline']['rows']}
    rows = report[candidate]['rows']
    wins = sum(bool(r['correct']) and not base[r['id']]['correct'] for r in rows)
    losses = sum(not r['correct'] and bool(base[r['id']]['correct']) for r in rows)
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n) if n else 1.
    return {'wins': wins, 'losses': losses, 'net': wins-losses, 'n': len(rows), 'mcnemar_p': p}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/lean_prompt_search_v2_ready_20261011')
    ap.add_argument('--report', type=Path, default=ROOT / 'RESEARCH_REPORT_2026-10-11.md')
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report_text = args.report.read_text(encoding='utf-8')
    block = re.search(r'<!-- optimizer-policy:start -->\s*```json\s*(.*?)\s*```\s*<!-- optimizer-policy:end -->', report_text, re.S)
    if not block:
        raise RuntimeError('Research report has no explicit optimizer policy.')
    policy = json.loads(block.group(1))
    if policy['schema_version'] != 2 or policy['automatic_submission_promotion']:
        raise RuntimeError('Unsupported report policy.')
    if policy['retrieval_caps'] != [10, 24] or policy['supplemental_kb_in_prompt_search']:
        raise RuntimeError('This runner implements only the isolated cap-10/cap-24 ablation, with KB off.')
    mutations = {name: MUTATIONS[name] for name in policy['prompt_mutations']}
    pilot = ROOT / 'results/lean_experimental_factorial'
    baseline = (ROOT / 'submission/system_prompt.txt').read_text(encoding='utf-8').strip()
    prompts = {'baseline': baseline, 'retrieval24': baseline,
               **{k: baseline + '\n\n' + v for k, v in mutations.items()}}
    old = json.loads((ROOT / 'results/lean_prompt_ab_remote25/questions.json').read_text(encoding='utf-8'))
    screen = json.loads((pilot / 'questions.json').read_text(encoding='utf-8'))
    excluded_papers = {q['arxiv_id'] for q in old + screen}
    pool, seen = [], set(excluded_papers)
    for q in load_qasa(1000, 71):
        if q['arxiv_id'] not in seen:
            pool.append(q)
            seen.add(q['arxiv_id'])
    if len(pool) < 14:
        raise RuntimeError('Insufficient disjoint source papers for validation and holdout.')
    splits = {'retrieval_screen': screen, 'retrieval_validation': pool[:6],
              'screen': screen, 'validation': pool[:6], 'holdout': pool[6:14]}
    manifest = {'model': 'olmo-3:7b-instruct', 'prompts': prompts, 'splits': splits,
                'context_layout': 'passages', 'context_order': 'source', 'retrieval_caps': policy['retrieval_caps'],
                'max_new_tokens': policy['max_new_tokens'], 'max_answer_generations': policy['max_answer_generations'],
                'report_sha256': digest(report_text), 'report_policy': policy,
                'baseline_identity': 'Current V53-style source control; not the lost exact V51 artifact',
                'judge_mode': 'strict', 'judge_workers': 1,
                'code_hashes': {p: digest((ROOT / p).read_text(encoding='utf-8')) for p in
                                ['submission/main.py', 'submission/evidence_context.py', 'kaggle/e2e_judge.py',
                                 'optimizer/lean_prompt_search.py']}}
    path = out / 'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        raise RuntimeError('Frozen manifest differs; use a new output directory.')
    save(path, manifest)
    (out / 'research_report_snapshot.md').write_text(report_text, encoding='utf-8')
    for name, prompt in prompts.items():
        (out / f'{name}.txt').write_text(prompt, encoding='utf-8')

    def status(phase, **details):
        save(out / 'status.json', {'phase': phase, 'updated_unix': time.time(), **details})
        print(phase, details, flush=True)

    if args.prepare_only:
        status('prepared', screen=len(screen), validation=6, holdout=8,
               max_generations=manifest['max_answer_generations'], report_sha256=manifest['report_sha256'])
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(ROOT / 'submission'))
    import main as submission
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct', local_files_only=True)
    if max(len(tokenizer(p, add_special_tokens=False)['input_ids']) for p in prompts.values()) > policy['max_prompt_tokens']:
        raise RuntimeError('Prompt exceeds the 300-token search constraint.')
    submission.ARXIV_K = 0
    submission.CONTEXT_ORDER = 'source'
    submission.CONTEXT_LAYOUT = 'passages'
    submission.MAX_CONTEXT_PAPERS = 10
    contexts = {}
    status('preparing_fixed_contexts')
    unique_questions = {q['id']: q for questions in splits.values() for q in questions}
    for cap in policy['retrieval_caps']:
        submission.MAX_CONTEXT_PAPERS = cap
        for q in unique_questions.values():
            target = out / (q['id'].replace('#', '_') + f'_cap{cap}_context.json')
            context = (json.loads(target.read_text(encoding='utf-8'))['context'] if target.exists()
                       else submission._build_context(q['question'], str(QASA / 'pdfs'), tokenizer))
            contexts[(cap, q['id'])] = context
            save(target, {'context': context, 'question_id': q['id'], 'cap': cap})
    submission._cache.clear()
    import reranker
    reranker._model = None
    gc.collect()
    ollama_shim.install(manifest['model'])
    tokenizer, model = submission._load('allenai/Olmo-3-7B-Instruct')

    chosen_cap = 10

    def run_stage(stage, names):
        folder = out / stage
        folder.mkdir(exist_ok=True)
        questions = splits[stage]
        save(folder / 'questions.json', questions)
        for i, q in enumerate(questions):
            order = names[i % len(names):] + names[:i % len(names)]
            for name in order:
                result = folder / f'answers_{name}.json'
                payload = json.loads(result.read_text(encoding='utf-8')) if result.exists() else {'package': name, 'results': []}
                if any(r['id'] == q['id'] for r in payload['results']):
                    continue
                count = sum(len(json.loads(f.read_text(encoding='utf-8'))['results']) for f in out.glob('*/answers_*.json'))
                if count >= manifest['max_answer_generations']:
                    raise RuntimeError('Reached the report-defined answer budget.')
                status('generating', stage=stage, candidate=name, question=i+1, total=len(questions), saved_answers=count)
                before = dict(ollama_shim.STATS)
                started = time.time()
                cap = ((24 if name == 'retrieval24' else 10) if stage.startswith('retrieval_')
                       else (10 if stage == 'holdout' and name == 'baseline' else chosen_cap))
                answer = submission._generate_plain(tokenizer, model, [
                    {'role': 'system', 'content': prompts[name]},
                    {'role': 'user', 'content': submission._lean_user(q['question'], contexts[(cap, q['id'])])}],
                    manifest['max_new_tokens'])
                stats = {k: ollama_shim.STATS[k]-before[k] for k in before}
                if not answer.strip() or stats['calls'] != 1:
                    raise RuntimeError('Failed/empty generation; no fallback or invalid score recorded.')
                payload['results'].append({'id': q['id'], 'domain': 'QASA', 'question_type': q['question_type'],
                                           'answer': answer, 'seconds': time.time()-started, 'llm': stats,
                                           'passage_cap': cap})
                ids = [x['id'] for x in questions]
                payload['results'].sort(key=lambda r: ids.index(r['id']))
                payload['total_seconds'] = sum(r['seconds'] for r in payload['results'])
                save(result, payload)
        status('judging', stage=stage)
        env = dict(os.environ, E2E_JUDGE_MODE='strict', E2E_JUDGE_WORKERS='1')
        subprocess.run([sys.executable, str(ROOT/'kaggle/e2e_judge.py'), str(folder/'questions.json'),
                        str(folder), manifest['model'], '--calibrate'], env=env, check=True)
        report = json.loads((folder/'e2e_report.json').read_text(encoding='utf-8'))
        calibration = report['_calibration']
        if calibration['reference_as_answer_correct'] < .9 or calibration['other_reference_correct'] > .1:
            raise RuntimeError(f'Judge calibration failed at {stage}; stop for inspection, do not select winner.')
        return report

    retrieval_selection = out / 'retrieval_selection.json'
    if retrieval_selection.exists():
        chosen_cap = json.loads(retrieval_selection.read_text(encoding='utf-8'))['cap']
    else:
        retrieval_screen = paired(run_stage('retrieval_screen', ['baseline', 'retrieval24']), 'retrieval24')
        retrieval_validation = paired(run_stage('retrieval_validation', ['baseline', 'retrieval24']), 'retrieval24')
        if retrieval_screen['net'] > 0 and retrieval_validation['net'] > 0:
            chosen_cap = 24
        save(retrieval_selection, {'cap': chosen_cap, 'screen': retrieval_screen,
             'validation': retrieval_validation, 'note': 'Provisional local choice; final holdout compares against cap 10.'})
    screen_report = run_stage('screen', ['baseline'] + list(mutations))
    ranked = sorted(mutations, key=lambda n: (-paired(screen_report, n)['net'], len(prompts[n]), n))
    finalists = ranked[:2]
    save(out/'screen_selection.json', {'finalists': finalists,
        'comparisons': {n: paired(screen_report, n) for n in mutations}})
    validation = run_stage('validation', ['baseline'] + finalists)
    if all(paired(validation, n)['net'] > 0 for n in finalists):
        prompts['crossover'] = baseline + '\n\n' + '\n'.join(MUTATIONS[n] for n in finalists)
        if len(tokenizer(prompts['crossover'], add_special_tokens=False)['input_ids']) <= policy['max_prompt_tokens']:
            (out/'crossover.txt').write_text(prompts['crossover'], encoding='utf-8')
            finalists.append('crossover')
            validation = run_stage('validation', ['baseline'] + finalists)
    best = min(['baseline'] + finalists, key=lambda n: (
        -sum(bool(r['correct']) for r in validation[n]['rows']), len(prompts[n]), n))
    selection = {'selected': best, 'prompt': prompts[best], 'passage_cap': chosen_cap, 'validation_comparisons':
                 {n: paired(validation, n) for n in finalists}}
    save(out/'frozen_selection.json', selection)
    if best == 'baseline' and chosen_cap == 10:
        status('complete', selected='baseline', conclusion='No validation winner. Holdout remains unused.')
        return
    if best == 'baseline':
        best = 'retrieval24'
    holdout = run_stage('holdout', ['baseline', best])
    result = paired(holdout, best)
    save(out/'final_comparison.json', {'candidate': best, **result,
         'note': 'Small same-model judge comparison; no automatic submission change or competition-gain claim.'})
    status('complete', selected=best, holdout=result)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        error_out = (Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv
                     else ROOT / 'results/lean_prompt_search_v2_ready_20261011')
        error_out.mkdir(parents=True, exist_ok=True)
        save(error_out / 'status.json', {'phase': 'failed', 'error': repr(exc), 'updated_unix': time.time()})
        print(f'STOPPED: {exc!r}', flush=True)
        raise
