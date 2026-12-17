import sqlite3
from pathlib import Path

db = Path("submission/papers.db")
con = sqlite3.connect(db)
rows = con.execute(
    "SELECT id, title FROM papers WHERE lower(title) LIKE '%remote%' "
    "OR lower(title) LIKE '%opm%' OR lower(title) LIKE '%opc ua%' "
    "OR lower(title) LIKE '%mast crane%' OR lower(title) LIKE '%handling%'"
).fetchall()
out = Path("results/corpus_breadth_20261012/remote_handling_titles.txt")
lines = [f"{i}\t{t}" for i, t in rows]
out.write_text("\n".join(lines) + f"\ncount {len(lines)}\n", encoding="utf-8")
print(len(lines))
