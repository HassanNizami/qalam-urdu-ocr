"""Colab launcher: VLM fine-tune "Recipe 2" to test whether the resolution fix works.

Background: three earlier LoRA fine-tunes regressed 7-13 CER points on every page. The root
cause was a train/serve resolution mismatch - training built line crops at ~94 visual
tokens while serving used ~200 - which is now fixed and verified by a CPU parity check
(pixel_values sha256, image_grid_thw and image token count all identical).

Recipe 2 (arbitrated): gold-only data, lr 5e-5, ~1000 steps, vision encoder frozen, LoRA on
the LLM projections, validation CER every 100 steps, and an abort if CER is still above the
zero-shot 26.21 % at step 200. It isolates the resolution fix: no synthetic data, no
projector confound.

Everything is pulled by Kaggle dataset slug and unpacked into /content/in/<slug>, matching
the Kaggle mount layout, so the same trainer runs unchanged.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

IN = Path("/content/in")
WORK = Path("/content/work-vlm")
IN.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "hassannizami2012/qalam-urdu-ocr-source",
    "hassannizami2012/qalam-urdu-ocr-kernels",
    "hassannizami2012/qalam-utrset-real",
    "hassannizami2012/qalam-urdu-ocr-round2-clean",
    "hassannizami2012/qalam-urdu-ocr-eval-dev",
    "hassannizami2012/qalam-secrets",
]
REFRESH = {"qalam-urdu-ocr-source", "qalam-urdu-ocr-kernels"}


def run(cmd, check=True):
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(((result.stdout or "")[-1200:] + (result.stderr or "")[-1200:]), flush=True)
    if check and result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode})")
    return result


print("python", sys.version.split()[0], flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "peft",
     "accelerate", "sentencepiece", "protobuf"])

TOKEN = os.environ.get("KAGGLE_API_TOKEN")
if not TOKEN:
    raise SystemExit("KAGGLE_API_TOKEN is not set")
tp = Path.home() / ".kaggle" / "access_token"
tp.parent.mkdir(parents=True, exist_ok=True)
tp.write_text(TOKEN)
tp.chmod(0o600)
KAGGLE_BIN = shutil.which("kaggle")

for slug in DATASETS:
    dest = IN / slug.split("/")[-1]
    if dest.exists() and any(dest.iterdir()) and dest.name not in REFRESH:
        print("present:", dest, flush=True)
        continue
    if dest.exists():
        for stale in dest.iterdir():
            stale.unlink() if stale.is_file() else shutil.rmtree(stale)
    dest.mkdir(parents=True, exist_ok=True)
    run([KAGGLE_BIN, "datasets", "download", "-d", slug, "-p", str(dest),
         "--unzip", "--quiet"])

# transformers falls back to a reference causal_conv1d implementation without this,
# which it reports as "much slower" - a large share of our 9.5 s steps.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "causal-conv1d"],
               capture_output=True)
try:
    import causal_conv1d  # noqa: F401
    print("causal-conv1d: installed", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"causal-conv1d unavailable ({type(exc).__name__}); reference path in use",
          flush=True)

wheel = next(iter((IN / "qalam-urdu-ocr-source").glob("*.whl")), None)
if wheel is None:
    raise SystemExit("wheel missing")
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(wheel)])

trainer = next(iter((IN / "qalam-urdu-ocr-kernels").glob("qalam_train.py")), None)
if trainer is None:
    raise SystemExit("qalam_train.py missing from the kernels dataset")

# HF token for the checkpoint mirror, if the secrets dataset carries one
for candidate in IN.rglob("hf_token.txt"):
    os.environ.setdefault("HF_TOKEN", candidate.read_text(encoding="utf-8").strip())
    print("HF token loaded from", candidate, flush=True)
    break

env = dict(os.environ)
env.update({
    "QALAM_INPUT_ROOT": str(IN),
    "QALAM_MIX": "qaari-off",          # Recipe 2: gold only
    "QALAM_LR": "5e-5",                # arbitrated: 1e-4 was never validated post-fix
    "QALAM_GATE_STEPS": "200",         # verdict point
    "QALAM_GATE_EARLY": "100",
    "QALAM_ALLOW_RUN2": "0",           # one controlled run, no auto-retry
    "QALAM_PER_SOURCE": "5500",
    "QALAM_TIME_BUDGET_MIN": "180",
})
print("env:", {k: v for k, v in env.items() if k.startswith("QALAM_")}, flush=True)

proc = subprocess.Popen([sys.executable, "-u", str(trainer)], env=env, cwd=str(IN),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        bufsize=1)
for line in proc.stdout:
    print(line.rstrip(), flush=True)
proc.wait()
print("trainer exit code:", proc.returncode, flush=True)

for name in ("gate-report.json", "runs-gate/qalam-ft-lines__qaari-dev.predictions.meta.json"):
    for candidate in IN.rglob(name):
        print("artifact:", candidate, flush=True)

report = next(iter(IN.rglob("gate-report.json")), None)
if report is not None:
    data = json.loads(report.read_text())
    print("GATE REPORT", flush=True)
    print(json.dumps({k: data.get(k) for k in
                      ("abort", "reasons", "trimmed_mean_cer_points", "page_losses",
                       "page_wins", "changed_line_fraction")}, indent=2), flush=True)
print("COLAB VLM RUN COMPLETE", flush=True)
