"""v143 = v135 + title-safe domain routing: an ambiguous facility word inside a quoted paper title ("In the paper
'Shielding Federated Learning: ...'") no longer routes an AI-paper question to the facility path (library passages, no
stop sentence). Unambiguous facility names route as before, wherever they occur; questions without a quoted title are
unchanged.

    python optimizer/make_v143.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD_GATE = '    return ARXIV_K if _LIBRARY_DOMAIN.search(question) else 0\n'
NEW_GATE = '    return ARXIV_K if _facility(question) else 0\n'
OLD_STOP = '        if ROUTED_STOP and not _LIBRARY_DOMAIN.search(question) and _STOP_ANCHOR in system:\n'
NEW_STOP = '        if ROUTED_STOP and not _facility(question) and _STOP_ANCHOR in system:\n'
OLD_FLAG = 'ROUTED_STOP = True'
NEW_FLAG = '''TITLE_SAFE_ROUTING = True  # ambiguous facility words inside a quoted paper title do not route (v143)
_LEAD_TITLE = re.compile(r"^\\s*In the paper\\s+(['\\"\\u2018\\u201c])(.+?)['\\"\\u2019\\u201d](?=[,.:;?\\s])", re.IGNORECASE)
_FACILITY_NAME = re.compile(r"\\b(ifmif|dones|eveda|lipac|fusion|neutron\\w*|deuteron\\w*|lithium|tritium|accelerator\\w*)\\b",
                            re.IGNORECASE)


def _facility(question: str):
    """_LIBRARY_DOMAIN on the question; a quoted paper title counts only through unambiguous facility names."""
    if TITLE_SAFE_ROUTING:
        try:
            title = _LEAD_TITLE.match(question)
            if title and not _FACILITY_NAME.search(question):
                return _LIBRARY_DOMAIN.search(question[title.end():])
        except Exception as e:
            print(f"[rag] title-safe routing skipped: {e!r}")
    return _LIBRARY_DOMAIN.search(question)


ROUTED_STOP = True'''
CHANGELOG = '''# v143 change log

v143 = v135 + title-safe domain routing (only `main.py` differs).

## 2026-11-11: v143

- A question that starts with "In the paper '<title>'" is tested for facility vocabulary without the title, unless it
  contains an unambiguous facility name (IFMIF, DONES, fusion, neutron, lithium, ...). Fixes AI-paper questions such as
  'Shielding Federated Learning' being given fusion-library passages and losing the stop sentence.

'''


def main():
    src, dst = ROOT / 'dist/submission_v135_v134_routedstop_candidate', ROOT / 'dist/submission_v143_v135_titleroute_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_GATE) == 1 and m.count(OLD_STOP) == 1 and m.count(OLD_FLAG) == 1
    p.write_text(m.replace(OLD_GATE, NEW_GATE).replace(OLD_STOP, NEW_STOP).replace(OLD_FLAG, NEW_FLAG), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
