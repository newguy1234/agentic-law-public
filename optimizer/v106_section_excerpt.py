"""Development prototype: explicit-title section supplement, no answer labels in selection.
Markdown corpus adapter only; deployment integration is not yet implemented.
"""
import json,re,math,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v108_regression/section_excerpt'
STOP=set('the a an in of to and is are does do how what why can for with this that it its given paper result consider from be as on or by at which would could should their there have has'.split())
def words(s):return [w for w in re.findall('[a-z]{3,}',s.lower()) if w not in STOP]
def select(question,context,corpus):
    m=re.match(r"^In the paper '([^']+)',\s*(.*)",question,re.S)
    if not m:return None
    matches=[p for p in corpus.glob('*.md') if p.read_text(encoding='utf-8').splitlines()[0].lstrip('# ').strip()==m[1]]
    if len(matches)!=1:return None
    path=matches[0];text=path.read_text(encoding='utf-8');sections=re.split(r'(?m)(?=^#{1,6} )',text)
    blocks=[];seen=set()
    for si,sec in enumerate(sections):
        for para in sec.split('\n\n'):
            key=' '.join(para.split())
            if len(para)<150 or key in seen:continue
            seen.add(key);blocks.append((si,para,Counter(words(para))))
    if not blocks:return None
    df=Counter(w for _,_,c in blocks for w in c);avg=sum(sum(c.values()) for _,_,c in blocks)/len(blocks);query=set(words(m[2]));rank=[]
    for si,para,c in blocks:
        score=sum(math.log(1+(len(blocks)-df[w]+.5)/(df[w]+.5))*c[w]*2.2/(c[w]+1.2*(.25+.75*sum(c.values())/avg)) for w in query if c[w])
        rank.append((score,si,para))
    score,si,para=max(rank,key=lambda x:x[0]);sec=sections[si].strip()
    if score<=0 or len(sec)>9000 or len(sec)<150 or sec in context:return None
    # Avoid duplicating a section whose paragraph content is already mostly present.
    paras=[p for p in sec.split('\n\n') if len(p)>100]
    if paras and sum(len(p) for p in paras if p in context)>0.7*sum(map(len,paras)):return None
    parts=sec.split('\n\n')
    lead=next((p for p in parts[1:] if len(p)>100), '')
    # Same winning section; preserve its heading and introductory scope plus best matching paragraph.
    excerpts=list(dict.fromkeys(p for p in (sec.splitlines()[0],lead,para) if p))
    excerpt='\n\n'.join(excerpts)
    if len(excerpt)>3600:return None  # retain whole paragraphs, never truncate equations
    return dict(source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),heading=sec.splitlines()[0],score=score,text=excerpt,full_section_characters=len(sec))
def main():
    OUT.mkdir(exist_ok=True);corpus=ROOT/'results/v106_goal/expanded_scidqa/development/corpus'
    rows=json.loads((corpus.parent/'contexts_v106.json').read_text(encoding='utf-8'));audit=[]
    for row in rows:
        selected=select(row['question'],row['contexts']['candidate'],corpus)
        if selected:
            row['contexts']['candidate']='[Supplementary passage from the explicitly named paper]\n'+selected['text']+'\n\n'+row['contexts']['candidate']
            audit.append(dict(id=row['id'],**selected))
    (OUT/'contexts.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    (OUT/'selection.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('changed',len(audit))
    for r in audit:
        if r['id']=='scidqa_761':print(r['id'],r['heading'],len(r['text']))
if __name__=='__main__':main()
