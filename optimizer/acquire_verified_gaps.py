"""Acquire verified primary-source leads; never insert sample answers as evidence."""
import json
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paper_atlas.models import Paper
from paper_atlas.store import PaperStore
from paper_atlas.llm import fetch_open_pdf, read_pdf_pages

out = ROOT / 'results/competition_source_audit_20261011'
out.mkdir(parents=True, exist_ok=True)
papers = [
    Paper(id='arxiv:2405.12326', arxiv_id='2405.12326',
          title='Overlap Number of Balls Model-Agnostic CounterFactuals (ONB-MACF): A Data-Morphology-based Counterfactual Generation Method for Trustworthy Artificial Intelligence',
          year=2024, url='https://arxiv.org/abs/2405.12326', providers=['verified-primary-source']),
    Paper(id='arxiv:2509.03236', arxiv_id='2509.03236',
          title='OneSearch: A Preliminary Exploration of the Unified End-to-End Generative Framework for E-commerce Search',
          year=2025, url='https://arxiv.org/abs/2509.03236', providers=['verified-primary-source']),
    Paper(id='url:https://www.mdpi.com/2504-4990/8/1/7',
          title='WinStat: A Family of Trainable Positional Encodings for Transformers in Time Series Forecasting',
          year=2026, url='https://www.mdpi.com/2504-4990/8/1/7', providers=['verified-primary-source']),
]
store = PaperStore()
ledger_path = out / 'gap_acquisition.json'
ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else {}
if 'collection_id' not in ledger:
    ledger['collection_id'] = store.create_collection('Competition coverage gaps: verified primary-source leads', papers)
else:
    store.upsert_papers(papers)
ledger['papers'] = []
for paper in papers:
    row = {'id': paper.id, 'title': paper.title, 'source_url': paper.url,
           'status': 'metadata_verified_full_text_pending', 'submission_indexed': False}
    try:
        pdf = fetch_open_pdf(paper)
        if pdf:
            pages = read_pdf_pages(pdf, max_pages=10000)
            text = '\n\n'.join(pages)
            path = out / (re.sub(r'[^a-zA-Z0-9_.-]', '_', paper.id) + '_fulltext.txt')
            path.write_text(text, encoding='utf-8')
            row.update(status='downloaded_and_text_extracted' if text.strip() else 'downloaded_no_readable_text',
                       pdf=str(pdf), text=str(path), pages_with_text=len(pages), characters=len(text),
                       note='Not yet semantically checked for support of sample questions or added to the competition index.')
    except Exception as exc:
        row['download_error'] = str(exc)
    ledger['papers'].append(row)
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding='utf-8')
    print(json.dumps(row), flush=True)
print('Atlas collection: ' + ledger['collection_id'], flush=True)
