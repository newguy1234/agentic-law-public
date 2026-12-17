"""Locate expert-positive Accel-IR passages across the whole V57 corpus, without indexing labels."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import time
import zlib
from benchmark_source_coverage import ROOT,shingles


def main():
    folder=ROOT/'results/overnight_v58_20261012/physics_sources'
    folder.mkdir(parents=True,exist_ok=True)
    with (ROOT/'data/benchmarks/accel_ir/Accel_IR_expert_core.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['Label']=='1']
    gold=[shingles(r['chunk_text']) for r in rows]
    owners=defaultdict(list)
    for i,terms in enumerate(gold):
        for term in terms:
            owners[term].append(i)
    vocabulary=set(owners)
    found=[defaultdict(set) for _ in rows]
    database=ROOT/'dist/submission_lean_v57_consolidated/papers.db'
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    papers={pid:dict(title=title,source=source) for pid,title,source in db.execute('SELECT id,title,source FROM papers')}
    started=time.time()
    for n,(pid,blob) in enumerate(db.execute('SELECT paper_id,text_z FROM chunks WHERE text_z IS NOT NULL'),1):
        text=zlib.decompress(blob).decode('utf-8')
        for term in shingles(text) & vocabulary:
            for i in owners[term]:
                found[i][pid].add(term)
        if n%25000==0:
            status=dict(phase='scanning',chunks=n,seconds=time.time()-started)
            (folder/'global_status.json').write_text(json.dumps(status),encoding='utf-8')
            print(json.dumps(status),flush=True)
    db.close()
    output=[]
    for i,row in enumerate(rows):
        best=sorted(found[i],key=lambda pid:-len(found[i][pid]))[:3]
        output.append(dict(question=row['Question'],question_reference=row['Referenced_file(s)'],
                           relevant_passage=row['chunk_text'],
                           best_sources=[dict(paper_id=pid,**papers[pid],
                                              shingle_coverage=len(found[i][pid])/len(gold[i]) if gold[i] else 0)
                                         for pid in best]))
    report=dict(positive_pairs=len(rows),
                pairs_with_half_passage_in_one_paper=sum(bool(r['best_sources']) and r['best_sources'][0]['shingle_coverage']>=.5 for r in output),
                rows=output,seconds=time.time()-started,
                limitations='Diagnostic benchmark passages only, stored in results, not production evidence. '
                            'Shingle overlap is not semantic support. Math, versions and normalization can lower overlap. '
                            'Counts describe availability, not retrieval or answer accuracy.')
    (folder/'global_availability.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (folder/'global_status.json').write_text(json.dumps(dict(phase='complete',**{k:v for k,v in report.items() if k!='rows'})),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    main()
