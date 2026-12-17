"""Compare PDF extraction for the DONES documents: the package's PyMuPDF path versus docling (layout + tables).

For each PDF: extracted characters, number of tables, and how many numbers-with-units the unit parser finds, plus
for each DONES dev question whose reference values come from these documents, whether those values appear anywhere
in the extracted text (an upper bound on what retrieval could ever find). Runs in the tools environment, CPU,
capped threads.

    .venv-tools\\Scripts\\python.exe optimizer/docling_compare.py data/eval_corpus/dones_pdfs
"""
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import units

ROOT = Path(__file__).resolve().parents[1]


def pymupdf_text(path):
    import pymupdf
    with pymupdf.open(path) as doc:
        text = '\n'.join(p.get_text() for p in doc)
        tables = []
        for page in doc:
            try:
                tables += [t.to_markdown() for t in page.find_tables().tables]
            except Exception:
                pass
    return text + '\n' + '\n'.join(tables), len(tables)


def docling_text(path, converter):
    result = converter.convert(str(path))
    md = result.document.export_to_markdown()
    return md, md.count('\n|---') + md.count('\n| ---')


def main(folder):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    rows, texts = [], {}
    started = time.monotonic()
    for pdf in sorted(Path(folder).glob('*.pdf')):
        t0 = time.monotonic()
        a, a_tables = pymupdf_text(pdf)
        t1 = time.monotonic()
        try:
            b, b_tables = docling_text(pdf, converter)
        except Exception as e:
            b, b_tables = '', 0
            print('docling failed on', pdf.name, e, flush=True)
        t2 = time.monotonic()
        texts[pdf.name] = (a, b)
        rows.append(dict(file=pdf.name, pymupdf_chars=len(a), docling_chars=len(b), pymupdf_tables=a_tables, docling_tables=b_tables,
                         pymupdf_values=len(units.find_quantity_spans(a)), docling_values=len(units.find_quantity_spans(b)),
                         pymupdf_seconds=round(t1 - t0, 1), docling_seconds=round(t2 - t1, 1)))
        print(json.dumps(rows[-1]), flush=True)
    # reference values of DONES questions: present in which extraction?
    num = re.compile(r'(?<![\w.])\d+(?:\.\d+)?(?![\w])')
    qs = json.loads((ROOT / 'data/qa/challenge_samples.json').read_text(encoding='utf-8'))
    found = []
    for q in qs:
        if q['domain'] != 'DONES':
            continue
        values = {v for v in num.findall(q['answer'][:600]) if '.' in v or len(v) >= 2}
        if not values:
            continue
        a_blob = ' '.join(t[0] for t in texts.values())
        b_blob = ' '.join(t[1] for t in texts.values())
        found.append(dict(id=q['id'], values=len(values), in_pymupdf=sum(v in a_blob for v in values), in_docling=sum(v in b_blob for v in values)))
    report = dict(files=len(rows), seconds=time.monotonic() - started, per_file=rows, public_dones_reference_values=found,
                  totals={k: sum(r[k] for r in rows) for k in ('pymupdf_tables', 'docling_tables', 'pymupdf_values', 'docling_values',
                                                                'pymupdf_seconds', 'docling_seconds')})
    (ROOT / 'results/hh/docling_compare.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(dict(totals=report['totals'], reference_values=found), indent=1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
