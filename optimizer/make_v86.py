"""v86 = v85 + rows rebuilt for tables find_tables() misses (optimizer/table_rows.py), indexed as table passages."""
import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--src', default='dist/submission_v85_notes_protected_candidate')
ap.add_argument('--dst', default='dist/submission_v86_table_rows_candidate')
args = ap.parse_args()
src, dst = ROOT / args.src, ROOT / args.dst
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy(ROOT / 'optimizer/table_rows.py', dst / 'table_rows.py')
p = dst / 'main.py'
s = p.read_text(encoding='utf-8-sig')
anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
assert anchor in s
s = s.replace(anchor, anchor + '\nTABLE_ROWS = True  # rebuild rows of borderless tables find_tables() misses (table_rows.py)')
old = '            tables = _pdf_tables(doc) if EXTRACT_TABLES else []\n'
new = old + ('            if TABLE_ROWS:\n'
             '                try:\n'
             '                    from table_rows import document_table_rows\n'
             '                    found = {int(m) for m in re.findall(r"^Table \\d+ on page (\\d+):", "\\n".join(tables), re.M)}\n'
             '                    tables += document_table_rows(doc, skip_pages=found)\n'
             '                except Exception as e:\n'
             '                    print(f"[rag] table rows skipped for {path.name}: {e!r}")\n')
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s, encoding='utf-8')
print('built', dst)
