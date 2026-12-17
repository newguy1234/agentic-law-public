import os, re, shutil, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
src, dst = Path('dist/submission_v82_short_answers_candidate'), Path('dist/submission_v84_all_positive_candidate')
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
p = dst / 'main.py'
s = p.read_text(encoding='utf-8-sig')
for k, v in dict(TABLE_PROBE_K=8, RETRIEVAL_CANDIDATES=80, NEIGHBOR_ANCHORS=5, ARXIV_K=4, MAX_NEW_TOKENS=800).items():
    s, n = re.subn(rf'^{k} = .*$', f'{k} = {v!r}  # v84: overnight search / answer-length tail analysis', s, count=1, flags=re.M)
    assert n == 1, k
p.write_text(s, encoding='utf-8')

# add the two open-access DONES papers to the bundled library
sys.path.insert(0, str(dst.resolve()))
import pymupdf
from paperdb import PaperDB, chunk_text
db = PaperDB(dst / 'papers.db', device='cpu')
papers = [
    ('data/eval_corpus/dones_extra/lithium_systems_of_IFMIF_DONES_2025.pdf',
     'https://iopscience.iop.org/article/10.1088/1741-4326/adc284',
     'The lithium systems of the IFMIF-DONES facility'),
    ('data/eval_corpus/dones_extra/status_of_DONES_neutronics_source_terms_2025.pdf',
     'https://publikationen.bibliothek.kit.edu/1000187161',
     'Status of DONES neutronics, source terms analyses and radiation protections'),
]
for pdf, url, title in papers:
    if db.conn.execute('SELECT id FROM papers WHERE url=?', (url,)).fetchone():
        print('already present', title)
        continue
    chunks = []
    with pymupdf.open(pdf) as d:
        for page_no, page in enumerate(d, 1):
            for text in chunk_text(page.get_text(), size=1000, overlap=200):
                chunks.append(dict(kind='text', text=text, position=len(chunks), page=page_no,
                                   embed_text=title + '\n' + text, ctags=['provenance:open-access-cc-by']))
    pid = db.add_paper(url, url, title, chunks, topic='oa/ifmif-dones')
    print('added', pid, title, len(chunks), 'chunks')
db.conn.commit()
print('papers', db.conn.execute('SELECT count(*) FROM papers').fetchone()[0])
