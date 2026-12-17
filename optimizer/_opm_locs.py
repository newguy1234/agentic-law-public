import json
from pathlib import Path

oa = json.loads(Path("results/corpus_breadth_20261012/openalex_opm.json").read_text(encoding="utf-8"))
up = Path("results/corpus_breadth_20261012/unpaywall_opm.json")
print("unpaywall bytes", up.stat().st_size)
print("oa", oa.get("open_access"))
locs = []
for loc in [oa.get("primary_location") or {}] + (oa.get("locations") or []):
    locs.append({
        "is_oa": loc.get("is_oa"),
        "pdf": loc.get("pdf_url"),
        "landing": loc.get("landing_page_url"),
        "version": loc.get("version"),
        "source": (loc.get("source") or {}).get("display_name"),
    })
Path("results/corpus_breadth_20261012/opm_locations.json").write_text(
    json.dumps(locs, indent=2), encoding="utf-8"
)
print(len(locs))
