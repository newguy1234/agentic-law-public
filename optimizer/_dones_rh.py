import sqlite3
from pathlib import Path

con = sqlite3.connect("submission/papers.db")
rows = con.execute(
    """
    SELECT id, title FROM papers
    WHERE lower(title) LIKE '%ifmif%'
      AND (lower(title) LIKE '%remote%' OR lower(title) LIKE '%handling%'
           OR lower(title) LIKE '%crane%' OR lower(title) LIKE '%manipul%'
           OR lower(title) LIKE '%test cell%' OR lower(title) LIKE '%maintenance%')
    ORDER BY id
    """
).fetchall()
Path("results/corpus_breadth_20261012/dones_rh_titles.txt").write_text(
    "\n".join(f"{i}\t{t}" for i, t in rows) + f"\n{len(rows)}\n", encoding="utf-8"
)
print(len(rows))
