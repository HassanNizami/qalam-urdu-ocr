"""Colab launcher: sync Kaggle datasets, then run the two-arm line gate on this VM.

Why this exists: Kaggle GPU quota is exhausted and Kaggle's TPU queue is 11-24 h, while
a Colab T4 was verified available (14.6 GB, torch 2.14.1+cu130). Because Colab has a real
CUDA GPU, the existing CUDA code path runs unchanged - no torch_xla port needed here.

Everything is pulled by Kaggle dataset slug, so no large uploads are needed: the wheel,
the kernel scripts, the synthetic renders and the evaluation data all arrive via
`kaggle datasets download` into /content/in/<slug>, mirroring the Kaggle mount layout.

Run (from the project root, so the log lands somewhere persistent):

    KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token) \
      colab run --gpu T4 --session gate1 --keep --timeout 0 \
        --env KAGGLE_API_TOKEN=... kaggle/colab_gate_run.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

IN = Path("/content/in")
WORK = Path("/content/work")
IN.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "hassannizami2012/qalam-urdu-ocr-source",
    "hassannizami2012/qalam-urdu-ocr-kernels",
    "hassannizami2012/qalam-urdu-ocr-synth-144k",
    "hassannizami2012/qalam-utrset-real",
    "hassannizami2012/qalam-urdu-ocr-round2-clean",
    "hassannizami2012/qalam-unb-829",
]


def run(cmd, check=True):
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    tail = (result.stdout or "")[-1200:] + (result.stderr or "")[-1200:]
    print(tail, flush=True)
    if check and result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode}): {' '.join(cmd)}")
    return result


print("python", sys.version.split()[0], flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "peft",
     "accelerate", "sentencepiece", "protobuf"])
KAGGLE_BIN = shutil.which("kaggle")
if KAGGLE_BIN is None:
    raise SystemExit("kaggle CLI not found after install")
print("kaggle CLI:", KAGGLE_BIN, flush=True)

token = os.environ.get("KAGGLE_API_TOKEN")
if not token:
    raise SystemExit("KAGGLE_API_TOKEN is not set")
token_path = Path.home() / ".kaggle" / "access_token"
token_path.parent.mkdir(parents=True, exist_ok=True)
token_path.write_text(token)
token_path.chmod(0o600)
print("kaggle access token installed", flush=True)

REFRESH = {"qalam-urdu-ocr-source", "qalam-urdu-ocr-kernels"}   # small, code only
for slug in DATASETS:
    dest = IN / slug.split("/")[-1]
    if dest.exists() and any(dest.iterdir()) and dest.name not in REFRESH:
        print(f"already present: {dest}", flush=True)
        continue
    if dest.name in REFRESH and dest.exists():
        for stale in dest.iterdir():
            stale.unlink() if stale.is_file() else shutil.rmtree(stale)
    dest.mkdir(parents=True, exist_ok=True)
    run([KAGGLE_BIN, "datasets", "download", "-d", slug, "-p", str(dest),
         "--unzip", "--quiet"])

for slug in DATASETS:
    dest = IN / slug.split("/")[-1]
    print(f"{dest}: {len(list(dest.rglob('*')))} entries", flush=True)

wheel = next(iter((IN / "qalam-urdu-ocr-source").glob("*.whl")), None)
if wheel is None:
    raise SystemExit("wheel not found in the source dataset")
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(wheel)])

kernels = IN / "qalam-urdu-ocr-kernels"
gate = next(iter(kernels.glob("qalam_line_gate.py")), None)
if gate is None:
    raise SystemExit("gate script not found in the kernels dataset")

report = WORK / "line-gate-report.json"
if os.environ.get("QALAM_GATE_FRESH") == "1":
    # a previous attempt may have left a report and arm dirs trained on buggy data
    for stale in [report, *WORK.glob("arm-*-metrics.json"),
                  WORK / "arm-mix-mid-metrics.json"]:
        if stale.exists():
            stale.unlink()
            print(f"removed stale {stale}", flush=True)
    for stale_dir in WORK.glob("arm-*"):
        if stale_dir.is_dir():
            shutil.rmtree(stale_dir)
            print(f"removed stale dir {stale_dir}", flush=True)
if report.exists():
    print("report already exists, skipping the run", flush=True)
else:
    env = dict(os.environ)
    env["QALAM_INPUT_ROOT"] = str(IN)
    env["QALAM_WORK_ROOT"] = str(WORK)
    env.update({k: v for k, v in os.environ.items() if k.startswith("QALAM_GATE")})
    print("launching gate:", {k: v for k, v in env.items() if k.startswith("QALAM_")},
          flush=True)
    # stream child output so a failure is visible in the Colab log, not swallowed
    proc = subprocess.Popen([sys.executable, "-u", str(gate)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    proc.wait()
    print("gate exit code:", proc.returncode, flush=True)

if report.exists():
    data = json.loads(report.read_text())
    print("FINAL REPORT", flush=True)
    print(json.dumps({"verdict": data.get("verdict"),
                      "delta_cer_points": data.get("delta_cer_points"),
                      "paired": data.get("paired"),
                      "win_rate": data.get("win_rate"),
                      "criteria": data.get("criteria"),
                      "still_improving": data.get("still_improving"),
                      "arms": data.get("arms")}, indent=2), flush=True)
print("COLAB GATE RUN COMPLETE", flush=True)
