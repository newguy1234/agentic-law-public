"""Single-change diagnostic, after the paired compaction worker has exited."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'results/overnight_v58_20261012'
OUT = BASE / 'grounding_answers'


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status = json.loads((BASE / 'answers/status.json').read_text())
    if status['phase'] != 'answers_complete_ungraded':
        raise RuntimeError('Prior paired answer run must complete first.')
    source_manifest = json.loads((BASE / 'answers/manifest.json').read_text())
    contexts = BASE / 'contexts_r2'
    old = (ROOT / 'dist/submission_lean_v57_consolidated/system_prompt.txt').read_text().strip()
    new = (BASE / 'grounding_prompt_candidate.txt').read_text().strip()
    manifest = dict(questions=source_manifest['questions'], model=source_manifest['model'],
                    num_ctx=16384, num_predict=2048, seed=83,
                    source_manifest_sha256=hashlib.sha256((BASE / 'answers/manifest.json').read_bytes()).hexdigest(),
                    context_manifest_sha256=hashlib.sha256((contexts / 'manifest.json').read_bytes()).hexdigest(),
                    prompt_sha256=hashlib.sha256(new.encode()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    note='Prompt-only change on V57 contexts. Same inspected development questions; not an independent holdout. Baseline reused, so timing is not randomized.')
    if (OUT / 'manifest.json').exists() and json.loads((OUT / 'manifest.json').read_text()) != manifest:
        raise RuntimeError('Manifest changed; preserve existing run.')
    save(OUT / 'manifest.json', manifest)
    target = OUT / 'answers.json'
    results = json.loads(target.read_text()) if target.exists() else []
    for i, qid in enumerate(manifest['questions']):
        if any(r['id'] == qid for r in results):
            continue
        record = json.loads((contexts / (qid + '.json')).read_text())
        prompt = record['variants']['v57']['prompt']
        if prompt.count(old) != 1:
            raise RuntimeError('Cannot replace system instruction unambiguously.')
        prompt = prompt.replace(old, new, 1)
        save(OUT / 'status.json', dict(phase='generating', question=qid, completed=len(results), total=8))
        body = dict(model=manifest['model'], prompt=prompt, raw=True, stream=False, keep_alive='5m',
                    options=dict(temperature=0, seed=83, num_ctx=16384, num_batch=64, num_thread=4, num_predict=2048))
        request = urllib.request.Request('http://127.0.0.1:11434/api/generate',
                                        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        started = time.time()
        with urllib.request.urlopen(request, timeout=1500) as response:
            result = json.load(response)
        if result.get('error') or not result.get('response', '').strip():
            raise RuntimeError('Invalid response: ' + str(result.get('error', 'empty')))
        results.append(dict(id=qid, domain=record['question']['domain'], answer=result['response'],
                            seconds=time.time()-started, done_reason=result.get('done_reason'),
                            truncated=result.get('done_reason') == 'length',
                            prompt_eval_count=result.get('prompt_eval_count'), eval_count=result.get('eval_count')))
        save(target, results)
        print(qid, 'saved', flush=True)
    save(OUT / 'status.json', dict(phase='complete_ungraded', completed=len(results), total=8))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        save(OUT / 'status.json', dict(phase='failed', error=repr(exc)))
        raise
