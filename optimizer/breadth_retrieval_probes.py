"""Topic probes for corpus access, not an answer-accuracy benchmark."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/corpus_breadth_20261012/retrieval_probes'
QUERIES = [
    ('beam_control', 'reinforcement learning particle accelerator beam steering control sample efficiency'),
    ('rf_control', 'neural network radio frequency cavity resonance control thermal detuning'),
    ('virtual_diagnostics', 'virtual beam diagnostics uncertainty quantification longitudinal phase space'),
    ('anomaly_detection', 'CERN kicker magnet anomaly detection isolation forest equipment faults'),
    ('optimization', 'Bayesian optimization accelerator beam tuning noisy measurements constraints'),
    ('surrogates', 'differentiable accelerator simulation neural surrogate space charge beam dynamics'),
    ('lithium_target', 'IFMIF DONES liquid lithium target thermal hydraulics heat removal'),
    ('neutronics', 'DONES neutron irradiation shielding activation dose material damage'),
    ('ion_sources', 'deuteron ion source low energy beam transport RFQ injection'),
    ('remote_handling', 'DONES remote handling maintenance hot cell activated components'),
    ('synchrotron_optics', 'Synchrotron Radiation Workshop SRW wave optics propagation simulation'),
    ('ai_robustness', 'federated learning Byzantine robust aggregation malicious clients'),
]


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / 'submission'))
    from paperdb import PaperDB
    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'submission/papers.db'
    manifest = dict(database_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), queries=QUERIES,
                    note='Broad topic discovery probes. No reference answers or automatic relevance labels. Bundled retrieval only, not full submission reranking or QA accuracy.')
    if (OUT/'manifest.json').exists():
        old = json.loads((OUT/'manifest.json').read_text())
        if old != json.loads(json.dumps(manifest)):
            raise RuntimeError('Corpus or queries changed; choose a new output directory.')
    save(OUT/'manifest.json', manifest)
    db = PaperDB(path, device='cpu')
    titles = dict(db.conn.execute('SELECT id,title FROM papers'))
    for i, (name, query) in enumerate(QUERIES):
        target = OUT/(name+'.json')
        if target.exists():
            continue
        save(OUT/'status.json', dict(phase='searching', completed=i, total=len(QUERIES), topic=name))
        started = time.time()
        hits = db.search(query, k=5, max_per_paper=2)
        save(target, dict(query=query, seconds=time.time()-started,
                         hits=[dict(paper_id=h['paper_id'], title=titles.get(h['paper_id']),
                                    text=h['text'], source=h.get('source'), score=float(h['score'])) for h in hits]))
        print(name, [titles.get(h['paper_id']) for h in hits[:2]], flush=True)
    save(OUT/'status.json', dict(phase='complete_unreviewed', completed=len(QUERIES), total=len(QUERIES)))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        save(OUT/'status.json', dict(phase='failed', error=repr(exc)))
        raise
