"""Publish already built, versioned assets from the current main commit."""
from pathlib import Path
import hashlib, json, os, re, subprocess, sys, zipfile

NAME = "FreqMind"
root = Path(__file__).resolve().parent
os.chdir(root)
repo = "RuSheng920/" + NAME
tag = "v" + Path("VERSION").read_text(encoding="utf-8").strip()
if not re.fullmatch(r"v[0-9]+\.[0-9]+(?:\.[0-9]+)?", tag):
    sys.exit("Expected a stable VERSION such as 1.1")

if "--publish" in sys.argv:
    exists = subprocess.run(["gh", "release", "view", tag, "-R", repo],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if exists:
        print("Release already published: " + tag)
        sys.exit(0)

dist = Path("dist")
dist.mkdir(exist_ok=True)

def output(*cmd):
    return subprocess.check_output(cmd, encoding="utf-8").strip()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

base = Path("freqforge")
card = json.loads((base/"ai/model.json").read_text(encoding="utf-8"))
if (card["model_version"] != tag or digest(base/"ai/policy.txt") != card["policy_txt"]["sha256"]
        or digest(base/"ai/model.bin") != card.get("binary_model", {}).get("sha256")
        or digest(Path("freqmind/artifacts/policy_d3qn_seed0.npz")) != card["source_npz"]["sha256"]):
    sys.exit("Re-export the selected model with python -m freqmind.export")
files = [dist/"FreqMind.zip"]
with zipfile.ZipFile(files[0],"w",zipfile.ZIP_DEFLATED) as z:
    for name in ["ai/policy.txt","ai/model.json","ai/model.bin","bin/freqmindd"]:
        z.write(base/name,name)

manifest = dist / "manifest.json"
manifest.write_text(json.dumps({"version":tag, "files":{p.name:digest(p) for p in files}}, indent=2)+"\n", encoding="utf-8")
if "--publish" not in sys.argv:
    print(manifest)
    sys.exit(0)
commit = output("git","rev-parse","HEAD")
# CI cross-compiles bin/freqmindd from source right before packaging; ignore that build artifact in the dirty check.
if output("git","status","--porcelain","--",".",":(exclude)freqforge/bin/freqmindd") or output("gh","api","repos/"+repo+"/commits/main","--jq",".sha") != commit:
    sys.exit("Commit changes and push main before publishing")
subprocess.run(["gh","release","create",tag,"-R",repo,"--target",commit,"--title",NAME+" "+tag,
                "--notes-file", "RELEASE_NOTES.md", *map(str,files),str(manifest)],check=True)
# The module owns release numbering and deduplication.
if "--bootstrap" not in sys.argv:
    module_token = os.environ.get("JIE_TUNE_DISPATCH_TOKEN", "")
    if module_token:
        env = dict(os.environ, GH_TOKEN=module_token)
        trigger = subprocess.run(["gh","api","-X","POST","repos/RuSheng920/JieTune/dispatches",
                                  "-f","event_type=freqmind-released"], env=env)
    else:
        trigger = subprocess.run(["gh","workflow","run","release.yml","-R","RuSheng920/JieTune","--ref","main"])
    if trigger.returncode:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print("warning: could not trigger JieTune release; its 15-minute schedule will pick up this release")
            sys.exit(0)
        module = root.parent / "JieTune"
        if not (module / "release.py").is_file():
            sys.exit("Component published. Run release.py in a clean JieTune main checkout.")
        subprocess.run([sys.executable,"release.py"],cwd=module,check=True)
