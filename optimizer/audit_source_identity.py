"""Compare the pre-change matcher with explicit identity controls on real metadata."""
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'submission'))
from source_identity import catalogue, match_sources, normalize


def main():
    out=ROOT/'results/named_paper_matching_20261013'
    out.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect((ROOT/'submission_v60/papers.db').as_uri()+'?mode=ro',uri=True)
    conn.row_factory=sqlite3.Row
    papers=[dict(r) for r in conn.execute('select id,source,title,url from papers')]
    class Catalog:
        def list_papers(self): return papers
    db=Catalog()
    db.conn=conn
    papers=catalogue(db)
    conn.close()
    old=subprocess.check_output(['git','show','e65c97a:submission/main.py'],cwd=ROOT).decode()
    nodes=[n for n in ast.parse(old).body if
           (isinstance(n,ast.FunctionDef) and n.name=='_matched_sources') or
           (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_TITLE_STOP' for t in n.targets))]
    scope={'re':re}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'old_matcher','exec'),scope)
    class DB:
        def list_papers(self): return papers
    cases=[dict(kind='generic_topic',question=q,expected=[]) for q in (
        'How can training stability be improved?', 'How does beam control work?',
        'What affects accelerator performance?', 'How are neural networks trained?',
        'What are the challenges in radiation shielding?', 'How is uncertainty quantified?',
        'How do simulation models improve predictions?', 'What are the limitations of optimization?',
        'What controls lithium target temperature?', 'How can retrieval accuracy improve?')]
    pool=[p for p in papers if len(normalize(p['title'] or '').split())>=5 and '"' not in (p['title'] or '')]
    random.Random(83).shuffle(pool)
    for p in pool[:30]:
        expected=sorted({r['source'] for r in papers if normalize(r['title'] or '')==normalize(p['title'])})
        cases.append(dict(kind='quoted_title',question='In the paper "'+p['title']+'", what is the principal finding?',expected=expected))
        cases.append(dict(kind='unquoted_title',question='According to '+p['title']+', what is the principal finding?',expected=expected))
    rows=[]
    for case in cases:
        start=time.perf_counter()
        before=scope['_matched_sources'](case['question'],DB())
        old_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter()
        after=match_sources(case['question'],papers)
        new_ms=(time.perf_counter()-start)*1000
        expected=set(case['expected'])
        rows.append(dict(**case,old=sorted(before),new=sorted(after),old_extra=len(before-expected),new_extra=len(after-expected),
                         old_missing=len(expected-before),new_missing=len(expected-after),old_ms=old_ms,new_ms=new_ms))
    summary=dict(papers=len(papers),controls=len(rows),
                 old_extra_matches=sum(r['old_extra'] for r in rows),new_extra_matches=sum(r['new_extra'] for r in rows),
                 old_missing=sum(r['old_missing'] for r in rows),new_missing=sum(r['new_missing'] for r in rows),
                 old_ms=sum(r['old_ms'] for r in rows),new_ms=sum(r['new_ms'] for r in rows),
                 metadata_sha256=hashlib.sha256(json.dumps(papers,sort_keys=True).encode()).hexdigest(),
                 note='Constructed identity controls over real metadata; not retrieval recall or answer accuracy. Generic questions do not explicitly name any paper.')
    (out/'controls.json').write_text(json.dumps(dict(summary=summary,cases=rows),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
