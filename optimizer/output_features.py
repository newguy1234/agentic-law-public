import json,re,glob,statistics as st,collections
rows=[]; seen=set()
refs={}
for f in glob.glob('results/evaluator_v2_20261014/dev_*.json'):
    try:
        for q in json.load(open(f,encoding='utf-8')): refs[q['id']]=q
    except Exception: pass
for f in glob.glob('results/package_eval/*/results_*.json'):
    st_=f.split('/')[-2] if '/' in f else f
    d=json.load(open(f,encoding='utf-8'))
    for pkg,v in d.items():
        for qid,a in v.get('answers',{}).items():
            k=(qid,a['answer'][:200])
            if k in seen: continue
            seen.add(k); rows.append((qid,a['ok'],a['answer']))
HEDGE=re.compile(r"\b(likely|may|might|could|possibly|probably|appears?|suggests?|not (?:explicitly|directly) (?:stated|mentioned|given)|does not (?:specify|state|provide|mention)|unclear|no information)\b",re.I)
NOINFO=re.compile(r"not (?:explicitly |directly )?(?:stated|mentioned|provided|given|specified)|does not (?:specify|state|provide|mention|contain)|no (?:information|data)",re.I)
CTX=re.compile(r"\b(the (?:provided |given )?context|the documents?|\[D\d+\])",re.I)
def feats(qid,a):
    q=refs.get(qid,{}); ref=q.get('reference','')
    w=len(a.split()); rw=len(ref.split()) or 1
    rn=set(re.findall(r'\d+(?:\.\d+)?',ref)); an=set(re.findall(r'\d+(?:\.\d+)?',a))
    return dict(domain=q.get('domain','?'), words=w, ratio=w/rw,
        hedges=len(HEDGE.findall(a)), noinfo=bool(NOINFO.search(a)), cites_ctx=bool(CTX.search(a)),
        unfinished=not a.rstrip().endswith(('.', ')', '"', '*', ']','$')),
        num_overlap=(len(rn&an)/len(rn)) if rn else None,
        first_sent_words=len(re.split(r'(?<=[.!?])\s',a.strip())[0].split()),
        list_fmt=bool(re.search(r'^\s*(?:[-*]|\d+\.)\s',a,re.M)))
R=[(ok,feats(q,a)) for q,ok,a in rows if q in refs]
print('answers',len(R),'correct',sum(o for o,_ in R))
def rate(name,pred):
    s=[o for o,f in R if pred(f)]; n=[o for o,f in R if not pred(f)]
    if s and n: print(f'{name:38s} with: {sum(s)/len(s):.2f} (n={len(s)})  without: {sum(n)/len(n):.2f} (n={len(n)})')
for dom in ['DONES','AI']:
    print('==',dom); RR=R
    R=[x for x in RR if x[1]['domain']==dom]
    rate('says info not in context',lambda f:f['noinfo'])
    rate('>=3 hedge words',lambda f:f['hedges']>=3)
    rate('mentions "the context"/[D]',lambda f:f['cites_ctx'])
    rate('unfinished ending',lambda f:f['unfinished'])
    rate('list formatting',lambda f:f['list_fmt'])
    rate('answer > 3x reference length',lambda f:f['ratio']>3)
    rate('answer < 1x reference length',lambda f:f['ratio']<1)
    rate('first sentence <= 25 words',lambda f:f['first_sent_words']<=25)
    rate('has all reference numbers',lambda f:f['num_overlap']==1)
    rate('misses some reference number',lambda f:f['num_overlap'] is not None and f['num_overlap']<1)
    for b in [(0,60),(60,120),(120,200),(200,999)]:
        s=[o for o,f in R if b[0]<=f['words']<b[1]]
        if s: print(f'   words {b}: {sum(s)/len(s):.2f} (n={len(s)})')
    R=RR

print('\n== PAIRED: same question, one version right and one wrong (cancels question difficulty)')
by=collections.defaultdict(list)
for q,ok,a in rows:
    if q in refs: by[q].append((ok,feats(q,a),a))
pairs=collections.defaultdict(list)
for q,L in by.items():
    R_=[f for o,f,_ in L if o]; W_=[f for o,f,_ in L if not o]
    if R_ and W_:
        dom=refs[q].get('domain')
        for k in ['words','hedges','first_sent_words']:
            pairs[(dom,k)].append(st.mean(f[k] for f in R_)-st.mean(f[k] for f in W_))
        for k in ['noinfo','list_fmt','cites_ctx']:
            pairs[(dom,k)].append(st.mean(f[k] for f in R_)-st.mean(f[k] for f in W_))
        nr=[f['num_overlap'] for f in R_ if f['num_overlap'] is not None]; nw=[f['num_overlap'] for f in W_ if f['num_overlap'] is not None]
        if nr and nw: pairs[(dom,'num_overlap')].append(st.mean(nr)-st.mean(nw))
for (dom,k),v in sorted(pairs.items()):
    print(f'{dom:5s} {k:18s} right-minus-wrong mean {st.mean(v):+.2f}  (questions={len(v)}, right higher in {sum(x>0 for x in v)}, lower in {sum(x<0 for x in v)})')
