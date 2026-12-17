"""Check supplemental-source access through final packing; no answer model or gold labels."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/corpus_breadth_20261012/context_access'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT/'submission'))


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    import torch
    torch.set_num_threads(2)
    import main as submission
    from transformers import AutoTokenizer
    from breadth_retrieval_probes import QUERIES
    OUT.mkdir(parents=True, exist_ok=True)
    corpus_dir = str(ROOT/'data/manual_pdfs/benchmark_sources')
    queries = [(k,q) for k,q in QUERIES if k in {'beam_control','virtual_diagnostics','anomaly_detection','synchrotron_optics','neutronics','ion_sources'}]
    manifest = dict(queries=queries, database_sha256=hashlib.sha256((ROOT/'submission/papers.db').read_bytes()).hexdigest(),
                    code_sha256=hashlib.sha256((ROOT/'submission/main.py').read_bytes()).hexdigest(),
                    corpus=[dict(name=p.name,size=p.stat().st_size,mtime=p.stat().st_mtime_ns) for p in sorted(Path(corpus_dir).glob('*.pdf'))],
                    note='Same working retrieval code and expanded knowledge base for both variants. Only ARXIV_K changes 0 to8; IDENTITY_MATCH=False in both to isolate ordinary supplementation. Not exact V57 or full current-default identity settings. Topic probes, not QA scores.')
    if (OUT/'manifest.json').exists() and json.loads((OUT/'manifest.json').read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError('Manifest changed; preserve results.')
    save(OUT/'manifest.json',manifest)
    tokenizer=AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct',local_files_only=True)
    submission.DEVICE='cpu'
    submission.IDENTITY_MATCH=False
    corpus, knowledge=submission._retrievers(corpus_dir)
    corpus_sources={p['source'] for p in corpus.list_papers()}
    for i,(key,query) in enumerate(queries):
        path=OUT/(key+'.json')
        if path.exists(): continue
        record=dict(query=query,variants={})
        for k in (0,8):
            save(OUT/'status.json',dict(phase='selecting',topic=key,supplement_k=k,completed=i,total=len(queries)))
            submission.ARXIV_K=k
            submission._CONTEXT_SELECTION_CACHE.clear()
            start=time.time()
            context=submission._build_context(query,corpus_dir,tokenizer)
            hits=list(submission._CONTEXT_SELECTION_CACHE.values())[-1]
            record['variants'][str(k)]=dict(seconds=time.time()-start,context=context,
                context_tokens=len(tokenizer(context,add_special_tokens=False)['input_ids']),
                selected=[dict(title=h.get('title'),source=h.get('source'),text=h['text'],
                               supplemental=h.get('source') not in corpus_sources) for h in hits])
        save(path,record)
        print(key,{k:sum(h['supplemental'] for h in v['selected']) for k,v in record['variants'].items()},flush=True)
    save(OUT/'status.json',dict(phase='complete_unreviewed',completed=len(queries),total=len(queries)))


if __name__=='__main__':
    try: main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'status.json',dict(phase='failed',error=repr(exc)))
        raise
