"""Check Accel-IR source identity and annotated-passage availability without ingesting answers."""
import csv
import json
import re
import sqlite3
import zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/overnight_v58_20261012/physics_sources'


def norm(text):
    return re.sub(r'[^a-z0-9]','',text.casefold())


def shingles(text):
    tokens=re.findall(r'[a-z0-9]+',text.casefold())
    return {' '.join(tokens[i:i+6]) for i in range(max(0,len(tokens)-5))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'data/benchmarks/accel_ir/source_manifest.json').read_text(encoding='utf-8'))
    with (ROOT/'data/benchmarks/accel_ir/Accel_IR_expert_core.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    dbpath=ROOT/'dist/submission_lean_v57_consolidated/papers.db'
    db=sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True)
    papers=list(db.execute('SELECT id,title,source,url FROM papers'))
    inventory=[]
    available={}
    for entry in manifest:
        ids=[pid for pid,title,source,url in papers if entry['url'] in (source,url)
             or norm(entry['title'])==norm(title or '')]
        entry=dict(entry,paper_ids=ids,indexed=bool(ids),chunks=0)
        chunks=[]
        for pid in ids:
            chunks += [zlib.decompress(b).decode('utf-8') for b, in db.execute(
                'SELECT text_z FROM chunks WHERE paper_id=? AND text_z IS NOT NULL',(pid,))]
        entry['chunks']=len(chunks)
        available[entry['file']]=set().union(*(shingles(c) for c in chunks)) if chunks else set()
        inventory.append(entry)
    db.close()
    checked=[]
    for i,row in enumerate(rows):
        if row['Label']!='1':
            continue
        filenames=[entry['file'] for entry in inventory
                   if entry['file'].casefold() in row['Referenced_file(s)'].casefold()]
        gold=shingles(row['chunk_text'])
        stored=set().union(*(available[name] for name in filenames)) if filenames else set()
        coverage=len(gold & stored)/len(gold) if gold and filenames else None
        checked.append(dict(row=i,question=row['Question'],reference=row['Referenced_file(s)'],
                            manifest_files=filenames,annotated_passage_shingle_coverage=coverage,
                            availability_only=True))
    mapped=[r for r in checked if r['annotated_passage_shingle_coverage'] is not None]
    result=dict(database=str(dbpath),benchmark_pairs=len(rows),unique_questions=len({r['Question'] for r in rows}),
                source_manifest_entries=len(inventory),indexed_manifest_entries=sum(x['indexed'] for x in inventory),
                positive_pairs=len(checked),mapped_positive_pairs=len(mapped),
                mapped_pairs_with_half_passage_available=sum(r['annotated_passage_shingle_coverage']>=.5 for r in mapped),
                sources=inventory,positive_passage_checks=checked,
                limitation='Exact source keys/titles and overlap with QUESTION-referenced papers only. '
                           'Accel-IR candidate passages can come from other relevant papers/IPAC sources; '
                           'Referenced_file(s) must not be assumed to identify each candidate chunk. '
                           'Low overlap is therefore not evidence of missing/corrupt corpus text. '
                           'Not retrieval recall or answer accuracy. No benchmark answers ingested.')
    (OUT/'coverage.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Accel-IR source availability in V57','',
           f"{result['indexed_manifest_entries']} of {len(inventory)} manifest sources have matching indexed identities.",
           f"{len(mapped)} of {len(checked)} positive passage labels map to the manifest; "
           f"{result['mapped_pairs_with_half_passage_available']} mapped pairs have at least half their six-word shingles in stored text.",
           '',result['limitation'],'','## Missing indexed identities','']
    lines += ['- '+x['title'] for x in inventory if not x['indexed']]
    lines+=['','## Unmapped references','']
    lines+=['- '+s for s in sorted({x['reference'] for x in checked if not x['manifest_files']})]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['sources','positive_passage_checks']}),flush=True)


if __name__=='__main__':
    main()
