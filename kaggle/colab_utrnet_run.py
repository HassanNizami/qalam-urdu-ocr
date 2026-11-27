"""Colab launcher: score UTRNet-Large on all 829 newspaper blocks on a T4.

UTRNet is 47M parameters at 32x400, so a GPU makes this minutes instead of the ~35 hours
it needs on CPU (measured 152 s/block locally). Everything is pulled by Kaggle dataset
slug: the wheel, the kernel scripts, UTRNet's weights plus its architecture code, and the
829-block evaluation set.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

IN, WORK = Path("/content/in"), Path("/content/work-utrnet")
IN.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
DATASETS = ["hassannizami2012/qalam-urdu-ocr-source",
            "hassannizami2012/qalam-urdu-ocr-kernels",
            "hassannizami2012/qalam-utrnet-weights",
            "hassannizami2012/qalam-unb-829"]
REFRESH = {"qalam-urdu-ocr-source", "qalam-urdu-ocr-kernels"}

def run(cmd, check=True):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(((r.stdout or "")[-1000:] + (r.stderr or "")[-1000:]), flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode})")
    return r

run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "timm", "imgaug",
     "opencv-python-headless", "pytz", "natsort", "einops"])
tok = os.environ.get("KAGGLE_API_TOKEN")
if not tok:
    raise SystemExit("KAGGLE_API_TOKEN missing")
p = Path.home() / ".kaggle" / "access_token"; p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(tok); p.chmod(0o600)
kl = shutil.which("kaggle")
for slug in DATASETS:
    dest = IN / slug.split("/")[-1]
    if dest.exists() and any(dest.iterdir()) and dest.name not in REFRESH:
        print("present:", dest, flush=True); continue
    if dest.exists():
        for stale in dest.iterdir():
            stale.unlink() if stale.is_file() else shutil.rmtree(stale)
    dest.mkdir(parents=True, exist_ok=True)
    run([kl, "datasets", "download", "-d", slug, "-p", str(dest), "--unzip", "--quiet"])

wheel = next(iter((IN / "qalam-urdu-ocr-source").glob("*.whl")), None)
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(wheel)])
script = next(iter((IN / "qalam-urdu-ocr-kernels").glob("utrnet_eval.py")), None)
utr = IN / "qalam-utrnet-weights"
ckpt = next(iter(utr.glob("*.pth")), None)
repo = utr
print("ckpt:", ckpt, "| repo files:", len(list(utr.iterdir())), flush=True)

env = dict(os.environ)
env.update({"QALAM_UTRNET_REPO": str(repo), "QALAM_UTRNET_CKPT": str(ckpt),
            "PYTHONPATH": str(IN / "qalam-urdu-ocr-kernels"),
            "QALAM_INPUT_ROOT": str(IN)})
proc = subprocess.Popen([sys.executable, "-u", str(script), "--limit", "829",
                         "--batch", "48", "--device", "cuda",
                         "--references", str(IN / "qalam-unb-829" / "references.jsonl"),
                         "--out", str(WORK / "utrnet-829.json")],
                        env=env, cwd=str(utr), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line.rstrip(), flush=True)
proc.wait()
print("exit:", proc.returncode, flush=True)
report = WORK / "utrnet-829.json"
if report.exists():
    print("FINAL", json.dumps(json.loads(report.read_text()), indent=2), flush=True)
print("COLAB UTRNET RUN COMPLETE", flush=True)
