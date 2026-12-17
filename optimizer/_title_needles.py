import sqlite3
con = sqlite3.connect("submission/papers.db")
needles = [
    "beam dump",
    "high energy beam transport",
    "hebt",
    "methodology for remote handling",
    "accelerator systems of dones",
    "shielding of the beam dump",
]
for n in needles:
    rows = con.execute(
        "SELECT id, title FROM papers WHERE lower(title) LIKE ?", (f"%{n}%",)
    ).fetchall()
    print("---", n, len(rows))
    for i, t in rows[:8]:
        print(i, t[:140])
