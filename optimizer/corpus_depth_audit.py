"""Audit physics/AI coverage separately; counts identify leads, never certify answerability."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import zlib

ROOT = Path(__file__).resolve().parent.parent
TOPICS = {
 'Physics / lithium target and thermal hydraulics': r'lithium.{0,45}(?:target|loop|flow|jet)|heat exchanger|thermal.hydraulic',
 'Physics / impurities, tritium and beryllium': r'tritium|beryllium|(?:cold|hot|nitrogen) trap|impurity control',
 'Physics / activation, shielding and dose': r'activation|shielding|dose rate|residual dose|FISPACT',
 'Physics / beam diagnostics': r'beam diagnostic|beam profile|scintillat|optical transition radiation|beam loss monitor',
 'Physics / RF and accelerator structures': r'radio.frequency|RFQ|superconducting.{0,30}(?:cavit|linac)|cryomodule',
 'Physics / beam dynamics and transport': r'beam dynamics|space.charge|emittance|beam transport|halo',
 'Physics / ion sources and injection': r'ion source|injector|low.energy beam transport|deuteron source',
 'Physics / materials and irradiation': r'irradiation|displacement.{0,15}atom|material.{0,30}(?:damage|test)|neutron spectrum',
 'Physics / maintenance and remote handling': r'remote handling|hands.on maintenance|maintainability|hot cell',
 'Physics / controls, safety and availability': r'machine protection|interlock|reliability|availability|safety system',
 'AI / retrieval and generative search': r'retrieval.augmented|generative retrieval|OneSearch|dense retrieval',
 'AI / counterfactuals, explanation and fairness': r'counterfactual|explainab|fairness|ONB.MACF|REVEL',
 'AI / time series and forecasting': r'time.series|forecasting|WinStat',
 'AI / self-supervised representation learning': r'self.supervised|contrastive learning|SimCLR',
 'AI / state-space sequence models': r'state.space model|Mamba|selective scan',
 'AI / federated and robust learning': r'federated learning|Byzantine|robust aggregation',
 'AI / fuzzy and cognitive systems': r'fuzzy cognitive|fuzzy logic|fuzzy inference',
 'AI / zero-shot and diffusion methods': r'zero.shot|ZeroDiff|diffusion model',
 'AI / statistical comparison and evaluation': r'Bayesian.{0,40}(?:test|compar)|statistical significance|ThinkMore',
 'AI / general-purpose learning systems': r'general.purpose artificial intelligence|GPAIS|active learning',
 'AI / mathematical foundations': r'Banach|lush space|numerical index|functional analysis',
}
PATTERNS = {k: re.compile(v, re.I) for k,v in TOPICS.items()}
METHODS = ['OneSearch','ONB-MACF','WinStat','ThinkMore','Fairness by Brute Force','ZeroDiff','SimCLR','Mamba','GPAIS','REVEL']


def audit(path):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    papers = {pid:dict(id=pid, source=src, title=title or '', topic=topic or '', chunks=0,
                      characters_including_overlap=0, pages=set(), tables=0, equations=0)
              for pid,src,title,topic in db.execute('SELECT id,source,title,topic FROM papers')}
    report = {k:dict(title_papers=[], body_papers=set(), examples=[]) for k in TOPICS}
    for pid,p in papers.items():
        for name,rx in PATTERNS.items():
            if rx.search(p['title']):
                report[name]['title_papers'].append(dict(id=pid,title=p['title'],source=p['source']))
    errors = 0
    for n,(pid,page,blob,tags) in enumerate(db.execute('SELECT paper_id,page,text_z,ctags FROM chunks'),1):
        try:
            text = zlib.decompress(blob).decode('utf-8') if blob else ''
        except (zlib.error,UnicodeError):
            errors += 1
            continue
        p = papers[pid]
        p['chunks'] += 1
        p['characters_including_overlap'] += len(text)
        if page is not None:
            p['pages'].add(page)
        p['tables'] += int('has:table' in (tags or ''))
        p['equations'] += int('has:equation' in (tags or ''))
        if 'section:references' in (tags or '') or len(text.split()) < 50:
            continue
        flat = ' '.join(text.split())
        for name,rx in PATTERNS.items():
            match = rx.search(flat)
            if not match:
                continue
            group = report[name]
            fresh = pid not in group['body_papers']
            group['body_papers'].add(pid)
            if fresh and len(group['examples']) < 5:
                group['examples'].append(dict(paper_id=pid,title=p['title'],source=p['source'],page=page,
                    excerpt=flat[max(0,match.start()-100):match.end()+240],support_verified=False))
        if n % 50000 == 0:
            print(f'{path.name}: {n} chunks',flush=True)
    for group in report.values():
        group['body_papers'] = sorted(group['body_papers'])
        group['body_paper_count'] = len(group['body_papers'])
    for p in papers.values():
        p['pages_recorded'] = len(p.pop('pages'))
    methods = {method:[dict(id=p['id'],title=p['title'],source=p['source']) for p in papers.values()
                       if method.casefold() in p['title'].casefold()] for method in METHODS}
    db.close()
    return dict(database=str(path),paper_count=len(papers),corrupt_chunks=errors,topics=report,
                named_method_title_candidates=methods,papers=list(papers.values()),
                limits=['Lexical matches may be related work or citations, not primary sources.',
                        'Title matches do not establish the exact paper or version.',
                        'Character counts include overlapping windows.',
                        'No private competition inventory or domain-level scores are available.'])


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/overnight_v58_20261012/corpus_audit')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    reports={}
    for name,path in [('v57',ROOT/'dist/submission_lean_v57_consolidated/papers.db'),
                      ('expanded',ROOT/'data/archives/papers_expanded_2961.db')]:
        result=audit(path)
        (args.out/f'{name}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        reports[name]=result
    lines=['# Physics and AI corpus depth audit','',
           'Counts locate acquisition and inspection priorities. They do not certify depth or answer accuracy.',
           'The physics and AI groups overlap; do not add them into a paper total.','',
           '| Topic | V57 title candidates | V57 body mentions | Expanded title candidates | Expanded body mentions |',
           '|---|---:|---:|---:|---:|']
    for topic in TOPICS:
        a,b=reports['v57']['topics'][topic],reports['expanded']['topics'][topic]
        lines.append(f"| {topic} | {len(a['title_papers'])} | {a['body_paper_count']} | {len(b['title_papers'])} | {b['body_paper_count']} |")
    lines+=['','## Exact-source acquisition leads','']
    for name in METHODS:
        a=reports['v57']['named_method_title_candidates'][name]
        b=reports['expanded']['named_method_title_candidates'][name]
        lines.append(f'- {name}: {len(a)} V57 title candidates; {len(b)} archive candidates. Inspect identity/version and full text.')
    lines+=['','## Required next stage','',
      'Inspect candidate passages, units, table headers, conditions and contradictions. Then compare retrieval from supplied documents versus selective supplementation, separately for physics and AI. V57 disables bundled passage injection; archive expansion alone cannot improve answer evidence.',
      'Use public questions only as diagnostics. Keep synthetic questions separately labeled and never index their reference answers.']
    (args.out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
