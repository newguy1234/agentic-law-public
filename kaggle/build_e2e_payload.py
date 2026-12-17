"""Build the checksummed, chunked payload that is typed into the Kaggle notebook for the e2e A/B run."""
import ast, base64, difflib, glob, hashlib, io, json, lzma, os, sys, tarfile, zipfile

SP = sys.argv[1]
# patches need the exact code of the Kaggle dataset: dist/kaggle_bundle.zip, or git HEAD (identical code)
import subprocess


class _GitBase:
    def read(self, name):
        return subprocess.run(["git", "show", f"HEAD:{name}"], capture_output=True, check=True).stdout


B = zipfile.ZipFile("dist/kaggle_bundle.zip") if os.path.exists("dist/kaggle_bundle.zip") else _GitBase()
GEPA = os.environ.get("E2E_GEPA") == "1"  # also ship today's GEPA submission (submission/) as gepa_today
norm = lambda b: b.decode("utf-8").replace("\r\n", "\n")
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()


def patch(base, target):
    a, b = base.split("\n"), target.split("\n")
    ops = [(i1, i2, b[j1:j2]) for tag, i1, i2, j1, j2 in
           difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"]
    lines = a[:]
    for i1, i2, new in reversed(ops):
        lines[i1:i2] = new
    assert "\n".join(lines) == target
    return {"base_md5": md5(base), "out_md5": md5(target), "ops": ops}


files = {}
V = lambda f: open(os.path.join("submission_v51", f), "rb").read()
V51 = os.environ.get("E2E_V51", "1") == "1"
for f in (["main.py", "agent_tools.py", "paperdb.py"] if V51 else []):  # the 51.43 line incl. the variant switches
    files[f"e2e/v51/{f}.patch.json"] = json.dumps(patch(norm(B.read("submission/" + f)), norm(V(f))),
                                                  separators=(",", ":")).encode()
if V51:
    files["e2e/v51/system_prompt.txt"] = V("system_prompt.txt")
if GEPA:  # the GEPA submission = current submission/ (GEPA system prompt + research instruction)
    S = lambda f: open(os.path.join("submission", f), "rb").read()
    for f in ["main.py", "agent_tools.py"]:
        files[f"e2e/gepa/{f}.patch.json"] = json.dumps(patch(norm(B.read("submission/" + f)), norm(S(f))),
                                                       separators=(",", ":")).encode()
    files["e2e/gepa/system_prompt.txt"] = S("system_prompt.txt")
    files["e2e/gepa/instructions.json"] = S("instructions.json")
MIN = os.environ.get("E2E_MIN") == "1"  # retrieval-only CPU runs: package patches + run script only
urls = json.load(open("kaggle/e2e_corpus_urls.json", encoding="utf-8"))
if not MIN:
    files["e2e/e2e_corpus_urls.json"] = json.dumps([{"url": u["url"]} for u in urls], separators=(",", ":")).encode()
if not MIN and os.path.exists("kaggle/e2e_distractor_urls.json"):
    files["e2e/e2e_distractor_urls.json"] = open("kaggle/e2e_distractor_urls.json", "rb").read()
for src, dst in ([(os.environ.get("E2E_RUN", "kaggle/e2e_run.py"), "e2e/e2e_run.py")] if MIN else
                 [("kaggle/e2e_one.py", "e2e/e2e_one.py"), ("kaggle/e2e_judge.py", "e2e/e2e_judge.py"),
                 (os.environ.get("E2E_RUN", "kaggle/e2e_run.py"), "e2e/e2e_run.py"), ("optimizer/ollama_shim.py", "e2e/ollama_shim.py"), ("kaggle/judge_regression.py", "e2e/judge_regression.py")]):
    files[dst] = open(src, "rb").read()
for k, v in files.items():
    if k.endswith(".py"):
        ast.parse(v.decode("utf-8"))
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w") as tf:
    for k, v in files.items():
        ti = tarfile.TarInfo(k); ti.size = len(v); tf.addfile(ti, io.BytesIO(v))
blob = base64.b64encode(lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME)).decode()
chunks = [blob[i:i + 4600] for i in range(0, len(blob), 4600)]
h = [hashlib.md5(c.encode()).hexdigest()[:8] for c in chunks]
lines = ["P = []"] + [f'P.append("{c}")' for c in chunks]
lines.append("import base64, lzma, hashlib, io, tarfile, shutil; H = " + repr(h)
             + "; bad = [i for i, (c, h) in enumerate(zip(P, H)) if hashlib.md5(c.encode()).hexdigest()[:8] != h]; "
             + "print('chunks', len(P), 'bad', bad); assert not bad and len(P) == len(H), 'retype chunks ' + str(bad); "
             + "shutil.rmtree('/kaggle/working/patch', ignore_errors=True); "
             + "tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(''.join(P))))).extractall('/kaggle/working/patch'); "
             + "exec(open('/kaggle/working/patch/e2e/e2e_run.py').read())")
for f in glob.glob(os.path.join(SP, "e2e_line*.txt")):
    os.remove(f)
for i, l in enumerate(lines):
    open(os.path.join(SP, f"e2e_line{i}.txt"), "w").write(l)
print("b64", len(blob), "chunks", len(chunks), h)
