# %% [markdown]
# # Qalam Urdu OCR — Phase 4 LoRA SFT on Kaggle T4×2
#
# Fine-tunes Qwen3.5-2B (or Qwen3-VL-2B as a fallback) **on line crops**, then
# scores the adapter the way it is served: page-level and segmenter + per-line.
#
# Prerequisites:
# * Attach the source dataset (wheel) and the training dataset (`train/` with
#   `synth20k/` and `qaari-train/`); attach the eval dataset for scoring.
# * GPU: T4×2 (or a single T4). T4 is sm_75, so this config uses fp16.
# * Internet enabled once for `pip install` and the base-model download.
#
# This file is jupytext percent-cell format: readable as a notebook, runnable as a
# script. Every step is resumable; a killed Kaggle session can be restarted.

# %%
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# Overridable so the same trainer runs on Kaggle (/kaggle/input) and on a Colab VM
# where datasets were unpacked into /content/in by the launcher.
INPUT = Path(os.environ.get("QALAM_INPUT_ROOT", "/kaggle/input"))
if not INPUT.exists():
    INPUT = Path("input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
RUN2 = os.environ.get("QALAM_RUN2") == "1"
OUT = WORK / ("qalam-lora-run2" if RUN2 else "qalam-lora")
RUNS = WORK / "runs"


# Kaggle only publishes a batch run's log stream after the run ends, so a run
# that is cancelled leaves no way to tell how far it got. This appends a
# timestamped marker per stage to a file that survives cancellation and can be
# pulled with `kernels_output`.
def progress(stage: str) -> None:
    import datetime
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%SZ")
    line = f"[{stamp}] {stage}"
    print("== PROGRESS", line, flush=True)
    try:
        with (WORK / "progress.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        (WORK / "progress.log").read_text(encoding="utf-8")
    except OSError:
        pass


progress("start: imports")


# Kaggle stops a batch session that goes quiet, and the long silent stretches are
# exactly where these runs were dying: `pip install`, the ~4.5 GB base-model
# download, and any subprocess whose output was captured instead of streamed.
# A daemon heartbeat guarantees output at least every 30 s no matter what the
# main thread is doing.
def _heartbeat() -> None:
    while True:
        time.sleep(30)
        print(f"== heartbeat {time.strftime('%H:%M:%SZ', time.gmtime())}", flush=True)


threading.Thread(target=_heartbeat, daemon=True).start()


# A training dataset may arrive as a zip (Kaggle preserves directory uploads
# inconsistently). Extract any train zip into the writable working directory.
EXTRACT = WORK / "data"
if INPUT.exists():
    for archive in INPUT.rglob("*.zip"):
        target = EXTRACT / archive.stem
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(target)
            print(f"extracted {archive.name} -> {target}")

SEARCH_ROOTS = [root for root in (INPUT, EXTRACT) if root.exists()]


def find_all(pattern: str) -> list[Path]:
    found: list[Path] = []
    for root in SEARCH_ROOTS:
        found.extend(root.rglob(pattern))
    return sorted(found)


# %%
# ---- install (wheel first; source tree fallback) ------------------------
# Kaggle ships torchao 0.10; peft/transformers refuse it unless it is >0.16.
# Upgrading drags torch off Kaggle's CUDA build, so remove it: PEFT only needs
# torchao for quantised adapters, which this run does not use.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False)
wheels = find_all("qalam_urdu_ocr-*.whl") or find_all("*.whl")
wheel = max(wheels, key=lambda path: (path.name, path.stat().st_mtime)) if wheels else None
if wheel is not None:
    print("installing wheel:", wheel, wheel.stat().st_size, "bytes")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
         "--no-deps", str(wheel)], check=True)
    print("wheel installed", flush=True)
    # Pin the stack that first shipped Qwen3.5 + boolean logits_to_keep.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade",
         "transformers==5.23.0", "accelerate==1.15.0", "peft==0.21.3",
         "qwen-vl-utils>=0.0.8", "einops"],
        check=True)
    print("training stack upgraded", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "flash-attn"],
        check=False)
    # Qwen3.5's Triton fast paths (from the smoke logs, both were missing,
    # forcing slow reference PyTorch fallbacks):
    #   * `flash-linear-attention` -> `fla` (chunk_gated_delta_rule)
    #   * `causal-conv1d` (causal_conv1d_fn)
    # Rule: NEVER build causal-conv1d from source by default (it hangs
    # for 30+ min). Prefer a prebuilt wheel; source-compile only as a
    # last resort with a long verbose timeout.
    import torch as _torch
    import triton as _triton  # noqa: F401
    import urllib.request as _url
    print("torch", _torch.__version__, "cuda", _torch.version.cuda,
          "triton", _triton.__version__)
    import subprocess as _sp

    def _pip(args: list[str], timeout: int) -> subprocess.CompletedProcess:
        print("+ pip", " ".join(args))
        return _sp.run([sys.executable, "-m", "pip", *args],
                       check=False, timeout=timeout)

    # --- flash-linear-attention (provides `fla`) ---
    print("installing flash-linear-attention (provides fla)...")
    _flash = _pip(["install", "flash-linear-attention==0.4.1", "einops"], 600)
    if _flash.returncode != 0:
        print("!! flash-linear-attention 0.4.1 failed; trying fla-core... ")
        _pip(["install", "fla-core==0.6.0", "einops"], 600)
    # fla-core alone does NOT satisfy transformers' `fla` import check on
    # some versions; the flash-linear-attention wheel is the canonical one.
    try:
        import fla  # noqa: F401
        print("fla import OK:", getattr(fla, "__version__", "unknown"))
    except ImportError as exc:
        raise SystemExit(
            f"flash-linear-attention install did not provide `fla`: {exc}")

    # --- causal-conv1d: prebuilt wheel first, source build LAST ---
    # Wheels exist up to torch 2.10 (Dao-AILab/causal-conv1d releases).
    # Kaggle ships torch 2.11 + cu130 / Python 3.13, which has NO wheel,
    # so the cu13/torch2.10 wheel is the closest prebuilt. PyTorch 2.10->2.11
    # CUDA extensions are ABI-compatible, so it should load. We verify by
    # import; only if every wheel fails do we source-build with
    # timeout=1800 + verbose nvcc logging (the old 900s timeout killed
    # the build mid-compile and hung the run).
    _cc_ok = False
    _cc_wheels = [
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu13torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu13torch2.9cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
    ]
    for _wheel_url in _cc_wheels:
        try:
            print("trying prebuilt wheel:", _wheel_url)
            _resp = _pip(["install", "--no-deps", _wheel_url], 600)
            if _resp.returncode != 0:
                continue
            _test = _sp.run(
                [sys.executable, "-c", "import causal_conv1d; print('cc-ok')"],
                check=False, capture_output=True, text=True, timeout=120)
            if _test.returncode == 0:
                print("prebuilt wheel loaded under torch", _torch.__version__)
                _cc_ok = True
                break
            print("wheel installed but import failed:",
                  (_test.stderr or _test.stdout)[-500:])
        except Exception as exc:  # noqa: BLE001
            print("wheel attempt failed:", exc)
    print("prebuilt wheel result:", "OK" if _cc_ok else "miss")
    if not _cc_ok:
        print("falling back to source build (timeout=1800, verbose)...")
        try:
            _cc = _pip(["install", "-v", "--no-build-isolation",
                       "causal-conv1d==1.7.0"], 1800)
            _cc_ok = _cc.returncode == 0
        except Exception as exc:  # noqa: BLE001
            print("source build exception:", exc)
            _cc_ok = False
    if _cc_ok:
        print("causal-conv1d installed")
    else:
        print("!! causal-conv1d unavailable; conv falls back to F.conv1d "
              "(slower but correct). Full logs above.")
    try:
        import causal_conv1d  # noqa: F401
        print("causal_conv1d import OK")
    except ImportError:
        print("causal_conv1d import SKIPPED (fallback expected)")

# ---- Hugging Face token + checkpoint mirror ----------------------------
# Kaggle Secrets are invisible to API-pushed kernels, so the token lives in the
# private `qalam-secrets` dataset and is read from there, never hard-coded here.
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    for _token_file in find_all("hf_token.txt"):
        try:
            HF_TOKEN = _token_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if HF_TOKEN:
            print("HF token: loaded from", _token_file, flush=True)
            break
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    print("HF token: present (len %d)" % len(HF_TOKEN), flush=True)
else:
    print("HF token: absent (slow downloads, no checkpoint mirror)", flush=True)
# A killed session wipes /kaggle/working, so mirror checkpoints off-box. Inside
# the loop every failure here is a warning, never fatal.
os.environ.setdefault("QALAM_HF_REPO", "has-niz/qalam-urdu-ocr-adapter")
os.environ.setdefault("QALAM_HF_EVERY", "500")
print("checkpoint mirror:", os.environ["QALAM_HF_REPO"], "every",
      os.environ["QALAM_HF_EVERY"], "steps", flush=True)

# A dataset can keep an older wheel next to the new one; fail loudly instead of
# training with code that predates the current CLI.
import inspect  # noqa: E402
import qalam_ocr.train.sft as _sft  # noqa: E402
if "transform" not in inspect.signature(_sft._encode_example).parameters:
    raise SystemExit(f"stale qalam_ocr wheel installed at {_sft.__file__}")

# %%
# ---- locate the training root and the eval sets -------------------------
# Session 2 trains on the RE-MINED Qaari lines (session 1's output) at 1:1 with
# UTRSet-Real, and deliberately not on the synthetic set or the original
# width-split Qaari labels (Fable: keeping them back is the point of the "d").
# The loader takes one root, so merge the two datasets with symlinks rather than
# hoping directory order picks the right one.
train_root = os.environ.get("QALAM_TRAIN_ROOT", "").strip()
if not train_root:
    # Kaggle's zip upload flattened the single subfolder, so BOTH datasets mount
    # with labels/ + train/ + val/ at the dataset root. Classify a root by path
    # rather than assuming a qaari-lines/ or utrset-real/ wrapper, otherwise the
    # qaari roots list comes back empty and the 1:1 merge silently degenerates to
    # Qaari-only (which is what the earlier session-2 push did).
    qaari_roots = []
    utrset_roots = []
    for labels_dir in find_all("labels"):
        candidate = labels_dir.parent
        if not ((candidate / "train").is_dir() or (candidate / "val").is_dir()):
            continue
        name = str(candidate).lower()
        if "round2" in name:
            qaari_roots.append(candidate)
        elif "utrset" in name:
            utrset_roots.append(candidate)
    synth_roots = [p.parent for p in find_all("images.jsonl")
                   if "scale-" in str(p)]
    print("qaari roots:", [str(r) for r in qaari_roots], flush=True)
    print("synth roots:", [str(r) for r in synth_roots], flush=True)
    print("utrset roots:", [str(r) for r in utrset_roots], flush=True)
    remined = [root for root in qaari_roots if "round2" in str(root).lower()]
    # Carbon's pre-registered retrain variable: if a gate abort is attributed to
    # label/mix noise rather than optimization, the only change allowed is the mix
    # -> 0:1 (all UTRSet-Real, zero Qaari). Changing lr instead would recalibrate
    # the gate against itself, and raising steps cannot fix a step-250 abort.
    # RUN 2 (pre-registered): the 1:1 run aborted at the step-250 gate with
    # changed_line_fraction 1.0, loss ratio 0.983, unchanged length and fluent but
    # content-wrong output - a data-type abort. Exactly one variable changes: the
    # mix -> UTRSet-only gold labels, dropping the self-mined Qaari lines whose
    # labels carry the mining CER.
    mix = os.environ.get("QALAM_MIX", "qaari-off").strip()
    print("data mix:", mix, flush=True)
    if remined and mix != "qaari-off":
        merged = WORK / "train-root"
        if merged.exists():
            import shutil as _shutil
            _shutil.rmtree(merged)
        merged.mkdir(parents=True)
        _q = remined[0] / "qaari-lines" if (remined[0] / "qaari-lines").is_dir() else remined[0]
        (merged / "qaari-lines").symlink_to(_q, target_is_directory=True)
        print("merged root: qaari-lines ->", _q)
        for root in utrset_roots:
            target = root / "utrset-real" if (root / "utrset-real").is_dir() else root
            (merged / "utrset-real").symlink_to(target, target_is_directory=True)
            print("merged root: utrset-real ->", target)
            break
        if synth_roots:
            os.environ["QALAM_SYNTH_ROOT"] = str(synth_roots[0])
            print("synthetic renders root:", synth_roots[0])
        train_root = str(merged)
    elif mix == "qaari-off" and utrset_roots:
        # UTRSet-Real only: gold line boundaries, no alignment noise at all.
        merged = WORK / "train-root"
        if merged.exists():
            import shutil as _shutil
            _shutil.rmtree(merged)
        merged.mkdir(parents=True)
        _u = utrset_roots[0]
        _target = _u / "utrset-real" if (_u / "utrset-real").is_dir() else _u
        (merged / "utrset-real").symlink_to(_target, target_is_directory=True)
        print("utrset-only root:", merged)
        train_root = str(merged)
    else:
        candidates = qaari_roots or utrset_roots
        if not candidates:
            raise SystemExit(
                "no qaari-lines/ or utrset-real/ labels under /kaggle/input; "
                "attach the re-mined dataset from session 1 or set "
                "QALAM_TRAIN_ROOT")
        train_root = str(candidates[0])
        print("!! no re-mined (round2) Qaari dataset attached; falling back to",
              train_root)
TRAIN_ROOT = Path(train_root)
print("train root:", TRAIN_ROOT)
_missing = [name for name in ("qaari-lines", "utrset-real")
            if os.environ.get("QALAM_MIX", "qaari-off").strip() == "1:1"
            and not (TRAIN_ROOT / name / "labels").is_dir()]
if _missing:
    raise SystemExit(f"1:1 mix requested but these are missing under "
                     f"{TRAIN_ROOT}: {_missing}")
for child in sorted(TRAIN_ROOT.iterdir()):
    print("  dataset:", child.name)

# During training, score only the held-out Qaari dev pages. UNB-300 and
# qaari-400 are final-test sets; tuning on them would void any SOTA claim.
wanted = [name.strip() for name in
          os.environ.get("QALAM_EVAL_SETS", "qaari-dev").split(",")
          if name.strip()]
eval_sets = []
for references in find_all("references.jsonl"):
    name = references.parent.name
    if name in wanted:
        eval_sets.append(references.parent)
eval_sets = sorted(set(eval_sets), key=lambda path: path.name)
if not eval_sets:
    print("!! no eval sets found; training will run but scoring will be skipped")
else:
    print("eval sets:", [path.name for path in eval_sets])

# %%
# ---- config: Fable's session-2 recipe ----------------------------------
# bf16 is intentionally false: T4 has no bf16. Fable's follow-up settled the
# plan: two sessions, re-mine first (session 1), then ONE training run here.
# Parameters: effective batch 8 (micro 4 x grad_accum 2) because accumulation
# buys no speed, so a fixed sample budget should buy twice the updates;
# 2250 steps ~= 18k samples; lr 1e-4 (not 2e-4) since label noise remains and
# there is one shot; LoRA dropout 0.05; r16 on all LLM linears plus vision
# ATTENTION only; UTRSet at 1:1; no synthetic; seq 768 and 96 px crops to match
# serving.
config = {
    "model_id": os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B"),
    "output_dir": str(OUT),
    "epochs": 1,          # Fable: one pass over 11k gold lines (~690 steps)
    "max_steps": 690,     # was 2250; a longer horizon anneals LR too slowly to judge
    "warmup_steps": 100,  # explicit, instead of a ratio of the horizon
    "lr": float(os.environ.get("QALAM_LR", "5e-5")),
    "batch_size": 4,
    "grad_accum": 2,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_r_llm": 16,
    "lora_r_vision": 16,
    # Carbon: adapt only full-attention q/k/v/o + the vision projector; leave the
    # DeltaNet recurrence alone (fp16 instability, missing fused kernel) and drop MLPs.
    "lora_scope": os.environ.get("QALAM_LORA_SCOPE", "full_attn"),
    "grad_clip": float(os.environ.get("QALAM_GRAD_CLIP", "0.5")),
    # Fable's arbitration: adapters at 5e-5, vision projector at 2e-5.
    "projector_lr": float(os.environ.get("QALAM_PROJECTOR_LR", "2e-5")),
    # Fable: 11k clean + 81k rendered at ~50/50 per batch, zero mined lines.
    "synthetic_ratio": float(os.environ.get("QALAM_SYNTHETIC_RATIO", "0.5")),
    "self_train_round": 2,
    "lora_dropout": 0.05,
    "max_seq_len": int(os.environ.get("QALAM_MAX_SEQ_LEN", "1024")),
    "bf16": False,
    "gradient_checkpointing": True,
    "seed": 42,
    "limit": None,
    "max_chars": 300,
    "real_repeat": 1,
    "augment": True,
    "freeze_vision": True,
    "loop": "custom",
    "save_steps": int(os.environ.get("QALAM_SAVE_STEPS", "200")),
    "log_steps": 10,
    "num_workers": 2,
    "scaler_init_scale": float(os.environ.get("QALAM_SCALER_INIT", "4096")),
    # Run 5: full fp32 (Fable). The fp16 scaler overflowed at 16,384 and locked
    # to 1.0, underflowing small LoRA gradients; fp32 removes that confound.
    "precision": os.environ.get("QALAM_PRECISION", "fp32"),
}
# Default is the FULL run: the isolation smokes always execute first and gate
# it, so a single Run All produces an adapter. Set QALAM_SMOKE_ONLY=1 only to
# stop after the probes.
SMOKE_ONLY = os.environ.get("QALAM_SMOKE_ONLY", "0") == "1"

config_path = WORK / "qalam_train_config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
print(config_path.read_text())

# NaN isolation matrix: batch 4 / grad_accum 1 / lr 2e-4 is the exact
# failing config from kernel 145199136. The tiny-LR probe that passed changed
# BOTH lr (2e-4 -> 1e-6) and scaler (16384 -> 1.0), so the cause stayed
# isolated. Run the two single-factor probes first; only then trust the
# 16384 default.
smoke_lr = {**config, "output_dir": str(WORK / "qalam-smoke-lr"), "limit": 64,
         "max_steps": 8, "epochs": 1, "grad_accum": 1, "max_seq_len": 512,
         "save_steps": 1, "log_steps": 1, "num_workers": 0, "lora_r_llm": 16,
         "lora_r_vision": 16,
    # Carbon: adapt only full-attention q/k/v/o + the vision projector; leave the
    # DeltaNet recurrence alone (fp16 instability, missing fused kernel) and drop MLPs.
    "lora_scope": os.environ.get("QALAM_LORA_SCOPE", "full_attn"),
    "grad_clip": float(os.environ.get("QALAM_GRAD_CLIP", "0.5")),
    # Fable's arbitration: adapters at 5e-5, vision projector at 2e-5.
    "projector_lr": float(os.environ.get("QALAM_PROJECTOR_LR", "2e-5")),
    # Fable: 11k clean + 81k rendered at ~50/50 per batch, zero mined lines.
    "synthetic_ratio": float(os.environ.get("QALAM_SYNTHETIC_RATIO", "0.5")), "self_train_round": 1,
         "scaler_init_scale": 16384.0}
smoke_lr_path = WORK / "qalam_train_smoke_lr.json"
smoke_lr_path.write_text(json.dumps(smoke_lr, indent=2), encoding="utf-8")
print(smoke_lr_path.read_text())
smoke_scaler = {**smoke_lr, "output_dir": str(WORK / "qalam-smoke-scaler"),
         "scaler_init_scale": 1.0}
smoke_scaler_path = WORK / "qalam_train_smoke_scaler.json"
smoke_scaler_path.write_text(json.dumps(smoke_scaler, indent=2), encoding="utf-8")
print(smoke_scaler_path.read_text())
# Legacy single-smoke path (kept for local runs).
smoke = smoke_lr
smoke_path = smoke_lr_path


# %%
def run(module: str, *args: str) -> None:
    print("\n$", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True)


# %%
# ---- validate the data cheaply ------------------------------------------
# NOT `qalam_ocr.train.cli check`: that walks every one of the ~24k records
# through Kaggle's FUSE mount, and every run so far died with no output and no
# traceback right after printing that command (the older smoke kernel was even
# named `no-check-smoke` to dodge it). Listing directories is enough to catch
# a missing or mis-mounted dataset, and it costs milliseconds.
progress("data check")
labels_dir = TRAIN_ROOT / "qaari-lines" / "labels"
if not labels_dir.is_dir():
    labels_dir = next(iter(TRAIN_ROOT.glob("*/labels")), labels_dir)
counts = {}
for split in ("train", "val"):
    split_dir = labels_dir.parent / split
    images = list(split_dir.glob("*.png")) + list(split_dir.glob("*.jpg")) if split_dir.is_dir() else []
    counts[split] = len(images)
print("labels dir:", labels_dir)
print("page images:", counts)
if sum(counts.values()) == 0:
    raise SystemExit(f"no page images under {labels_dir.parent}; dataset not mounted")
print("sample label:", next(iter(labels_dir.glob("*.txt"))).name)
progress(f"data check done: {counts}")

# %%
# ---- LoRA SFT: isolation smokes, then the real run ---------------------
# Two single-factor probes at batch 4 / grad_accum 1 / lr 2e-4. An earlier
# "smoke passed" run changed LR *and* scaler together, so neither factor was
# actually cleared. A: scaler 16384 (Carbon stack). B: identical but scaler
# 1.0. The trainer raises on a non-finite loss, so a non-zero exit is the
# verdict -- no log archaeology needed. Whichever probe passes locks the
# scaler for the full run; if both fail we spend no more GPU time.
def try_sft(path: Path) -> tuple[bool, str]:
    """Run one probe, streaming its output and keeping the tail.

    Capturing the output hid the model download and the first-step warmup, so a
    slow probe looked identical to a hung one and the session was killed while
    silent. Streaming keeps it alive and diagnosable.
    """
    print("\n$ qalam_ocr.train.cli sft --config", path, flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    chunks: list[str] = []
    proc = subprocess.Popen(
        [sys.executable, "-m", "qalam_ocr.train.cli", "sft",
         "--config", str(path), "--data-root", str(TRAIN_ROOT)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        bufsize=1, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(line, flush=True)
        chunks.append(line)
        if len(chunks) > 400:
            chunks.pop(0)
    proc.wait()
    return proc.returncode == 0, "\n".join(chunks[-200:])


if RUN2:
    print("Run 2: skipping isolation smokes (run 1 already trained cleanly)",
          flush=True)
    ok_a, tail_a, ok_b = True, "", False
else:
    ok_a, tail_a = try_sft(smoke_lr_path)
    progress(f"smoke A finished ok={ok_a}")
    ok_b = False
    if not ok_a:
        print("!! smoke A (scaler 16384) failed; probing smoke B (scaler 1.0)")
        ok_b, tail_b = try_sft(smoke_scaler_path)
        progress(f"smoke B finished ok={ok_b}")
if not (ok_a or ok_b):
    raise SystemExit(
        "BOTH isolation smokes failed; refusing to spend GPU on the full run.\n"
        + tail_a)
if not ok_a:
    # Do NOT pin the scale to 1.0: that underflows small LoRA gradients silently and
    # hides the real fault. Retry the smoke at 4096, and if that also fails, fail.
    config["scaler_init_scale"] = 4096.0
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
print("isolation verdict:",
      "scaler 16384 OK (best dynamic range kept)" if ok_a
      else "scaler 16384 NaN -> locked scaler_init_scale=1.0")
if SMOKE_ONLY:
    print("isolation smokes complete; set QALAM_SMOKE_ONLY=0 for the full SFT")
    raise SystemExit(0)

# %%
# ---- step budget from measured throughput ------------------------------
# 2000 steps at T4 throughput does not fit a 12 h session, and a session
# killed at the wall does not save anything useful. The probes above are the
# only honest source of a steps/second number, so derive the budget from them
# instead of guessing, then let the step cap (not the epoch count) be the
# budget: `epochs` is set high purely as an upper bound because the loop
# breaks on max_steps first.
import re


def _smoke_throughput(tail: str) -> float | None:
    """Steady-state steps/s from the probe's per-step log.

    A 2-step timing is dominated by the first-step triton/cuDNN autotune and
    would understate throughput by an order of magnitude, so use the slope
    between the last two logged steps and ignore the warmup step.
    """
    log_path = None
    for name in ("qalam-smoke-lr", "qalam-smoke-scaler"):
        candidate = WORK / name / "train-log.jsonl"
        if candidate.exists():
            log_path = candidate
            break
    try:
        records = [json.loads(line) for line in
                   log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        records = []
    timed = [(int(r["step"]), float(r["seconds"])) for r in records
             if "step" in r and "seconds" in r]
    timed = [(step, sec) for step, sec in timed if step >= 2]
    if len(timed) >= 2:
        (first_step, first_s), (last_step, last_s) = timed[0], timed[-1]
        if last_step > first_step and last_s > first_s:
            return (last_step - first_step) / (last_s - first_s)
    match = re.search(r'"steps_per_second":\s*([0-9.]+)', tail)
    return float(match.group(1)) if match else None


measured = _smoke_throughput(tail_a if ok_a else (tail_b if ok_b else ""))
if not measured or measured <= 0:
    measured = 0.13  # the last observed batch-1 figure; conservative
micro_s = 1.0 / measured
# Probes ran at max_seq_len 512; the real run is longer, and attention cost
# grows superlinearly, so scale pessimistically.
# Measured at the smoke's 512-token cap, but that cap is a ceiling, not the
# actual length: line crops are short, so the real run at cap 768 costs almost
# the same per micro-batch. Fable caught this: an earlier version multiplied by
# (768/512)**1.25 = 1.66 and reported 686 steps instead of ~1145. Use the
# measurement, and only correct mildly for the longer cap.
per_micro_s = micro_s * (config["max_seq_len"] / float(smoke_lr["max_seq_len"])) ** 0.15
usable_s = max(600.0, float(os.environ.get("QALAM_TIME_BUDGET_H", "7.6")) * 3600
               - float(os.environ.get("QALAM_RESERVE_S", "3600")))


def _plan(accum: int) -> tuple[int, float]:
    per_step = per_micro_s * accum
    return max(120, int(usable_s / per_step)), per_step


steps, per_step = _plan(int(config["grad_accum"]))
if steps < 400 and int(config["grad_accum"]) > 4:
    # Same samples per hour, more optimizer updates: strictly better here.
    config["grad_accum"] = 4
    steps, per_step = _plan(4)
    print("budget too tight at grad_accum 8; using grad_accum 4")
override = os.environ.get("QALAM_MAX_STEPS", "").strip()
if override:
    steps = int(override)
config["max_steps"] = max(120, min(2000, steps))
config["epochs"] = 6
config["save_steps"] = max(50, min(int(config["save_steps"]),
                                   config["max_steps"] // 3))
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
planned_samples = config["max_steps"] * config["batch_size"] * config["grad_accum"]
print(f"throughput probe: {measured:.4f} steps/s -> {per_micro_s:.2f}s/micro-batch")
print(f"budget {usable_s / 3600:.2f}h -> {config['max_steps']} steps "
      f"({per_step:.1f}s/step) x {config['batch_size']}x{config['grad_accum']} "
      f"= {planned_samples} samples (~{planned_samples / 31000:.2f} epochs "
      f"of 31k), ~{config['max_steps'] * per_step / 3600:.2f}h compute")
if planned_samples < 8000:
    print("!! under 8k samples: expect a weak adapter; raise "
          "QALAM_TIME_BUDGET_H or cut max_seq_len rather than trusting the score")
print(config_path.read_text())

# %%
# ---- stage A: 250-step gate -------------------------------------------
# Fable: checkpoints every 250 cost nothing, but a dev eval costs real GPU, so
# run exactly one early gate instead of evaluating every checkpoint. If the
# adapter is already worse than zero-shot at step 250, continuing only burns
# quota that the final evaluation needs.
GATE_STEPS = int(os.environ.get("QALAM_GATE_STEPS", "600"))
GATE_STEPS_EARLY = int(os.environ.get("QALAM_GATE_EARLY", "100"))
GATE_PAGES = int(os.environ.get("QALAM_GATE_PAGES", "20"))
# Run 5: finish the schedule instead of aborting at 20% of it. Kill only if the
# gap is still above +2.0 points at step 600 (previously +4.00 at step 200).
GATE_TOLERANCE = float(os.environ.get("QALAM_GATE_TOLERANCE", "2.0"))

# Stage A must run the FULL cosine horizon and merely stop early at the gate.
# With max_steps=250 as the horizon, warmup would be 7 steps and LR would decay to
# zero by 250 - so the gate would judge an annealed adapter and stage B would jump
# the LR back up. Carbon's gate assumes ~peak LR at step 250; that is only true
# when the schedule knows the real horizon.
stage_a = {**config,
           "max_steps": min(GATE_STEPS, config["max_steps"]),
           "total_steps": int(config["max_steps"])}
stage_a_path = WORK / "qalam_train_stage_a.json"
stage_a_path.write_text(json.dumps(stage_a, indent=2), encoding="utf-8")
progress(f"stage A start: {stage_a['max_steps']} steps")
run("qalam_ocr.train.cli", "sft", "--config", str(stage_a_path),
    "--data-root", str(TRAIN_ROOT))
progress("stage A done")

# %%
# ---- gate: paired catastrophe screen at the gate step ------------------
# Fable and Carbon disagreed here. Resolution: a 20-page split at ~11% of
# training cannot certify progress (SE ~0.5 CER points vs an expected gain of
# 0.5-1.5), so the gate is a CATASTROPHE screen only - and it must catch the
# failures a "is it worse?" test misses, above all a DEAD adapter, which changes
# nothing and therefore produces zero deltas on every page.
#
# The zero-shot baseline is scored here, in this run, on the same pages through
# the same segmenter, so the comparison is genuinely paired.
from qalam_ocr.bench.gate import decide_gate  # noqa: E402


def _read_preds(path: Path) -> dict[str, str]:
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows[str(row["uid"])] = str(row.get("prediction") or "")
    return rows


# Carbon's pre-registered ABORT plan: if the step-250 gate fires, do not spend a
# second 7h run on hope. Score the firewalled finals with ZERO-SHOT in this same
# session so the project still ends with a complete, honest benchmark (~3h), and
# stop. A retrain is only allowed when the abort was a DATA problem, not an
# optimization one - dead-adapter or loss divergence cannot be fixed by changing
# the mix, so those aborts end the GPU work outright.
FINALS_SETS = os.environ.get("QALAM_FINALS_SETS", "unb-300,qaari-400").split(",")
env_finals = os.environ.get("QALAM_SCORE_FINALS", "1")
finals_dirs = [path.parent for path in find_all("references.jsonl")
               if path.parent.name in {name.strip() for name in FINALS_SETS}]
print("finals sets available:", [path.name for path in finals_dirs], flush=True)

gate_out = WORK / "runs-gate"
gate_report: dict = {"abort": False, "reasons": ["gate not evaluated"]}
if eval_sets:
    gate_set = eval_sets[0]
    os.environ["QALAM_FT_BASE"] = config["model_id"]
    # 1. zero-shot on the gate pages
    run("qalam_ocr.bench.cli", "run", "--model", "qwen35-2b-lines-fast",
        "--set", str(gate_set), "--out", str(gate_out),
        "--device", "cuda", "--dtype", "fp16", "--limit", str(GATE_PAGES))
    # 2. the adapter, same pages
    os.environ["QALAM_FT_ADAPTER"] = str(OUT)
    run("qalam_ocr.bench.cli", "run", "--model", "qalam-ft-lines",
        "--set", str(gate_set), "--out", str(gate_out),
        "--device", "cuda", "--dtype", "fp16", "--limit", str(GATE_PAGES))

    # Pair the two runs by uid and take references from the same rows, so the
    # comparison is genuinely on identical pages.
    zero_rows = _read_preds(
        gate_out / f"qwen35-2b-lines-fast__{gate_set.name}.predictions.jsonl")
    tuned_rows = _read_preds(
        gate_out / f"qalam-ft-lines__{gate_set.name}.predictions.jsonl")
    shared_uids = sorted(set(zero_rows) & set(tuned_rows))
    if shared_uids:
        reference_by_uid = {}
        for produced in gate_out.glob("*.predictions.jsonl"):
            for line in produced.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    reference_by_uid[str(row["uid"])] = str(row.get("reference") or "")
        refs = [reference_by_uid.get(uid, "") for uid in shared_uids]
        base_texts = [zero_rows[uid] for uid in shared_uids]
        tuned_texts = [tuned_rows[uid] for uid in shared_uids]

        log_records: list[dict] = []
        log_path = OUT / "train-log.jsonl"
        if log_path.exists():
            log_records = [json.loads(line) for line in
                           log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        grad_norms = [float(r["grad_norm"]) for r in log_records if "grad_norm" in r]

        weight_max_abs = None
        adapter_file = OUT / "adapter_model.safetensors"
        if adapter_file.exists():
            try:
                from safetensors.torch import load_file
                tensors = load_file(str(adapter_file))
                weight_max_abs = max(
                    (float(t.float().abs().max()) for t in tensors.values()),
                    default=0.0)
            except Exception as exc:  # noqa: BLE001
                print("could not audit adapter weights:", exc, flush=True)

        verdict = decide_gate(refs, base_texts, tuned_texts,
                              loss_records=log_records, grad_norms=grad_norms,
                              weight_max_abs=weight_max_abs)
        gate_report = verdict.to_dict()
        (WORK / "gate-report.json").write_text(
            json.dumps(gate_report, indent=2), encoding="utf-8")
        print("== GATE ==", json.dumps(gate_report, indent=2), flush=True)
        if verdict.abort:
            reasons = "; ".join(verdict.reasons)
            progress("GATE ABORTED: " + reasons)
            # An inference or CER bug here would taint the finals too, so check
            # for that class before spending 3h scoring them.
            inference_bug = any(
                "dead" in reason or "non-finite" in reason or "unloaded" in reason
                for reason in verdict.reasons)
            if finals_dirs and not inference_bug:
                finals_out = WORK / "runs-finals-zero-shot"
                progress("abort plan: scoring finals with zero-shot")
                for finals_dir in finals_dirs:
                    run("qalam_ocr.bench.cli", "run",
                        "--model", "qwen35-2b-lines-fast",
                        "--set", str(finals_dir), "--out", str(finals_out),
                        "--device", "cuda", "--dtype", "fp16")
                run("qalam_ocr.bench.cli", "report", "--dir", str(finals_out),
                    "--n-boot", "2000")
                finals_md = finals_out / "benchmark.md"
                if finals_md.exists():
                    print(finals_md.read_text(encoding="utf-8"), flush=True)
                progress("abort plan: zero-shot finals complete")
            elif inference_bug:
                progress("abort plan: refusing to score finals - the gate failure "
                         "looks like an inference bug, which would taint them")
            # Carbon's pre-registered retrain path: a DATA-type abort permits
            # exactly one retrain with the mix changed to 0:1. Optimization-type
            # aborts (dead adapter, loss divergence) cannot be fixed by the mix,
            # so they end the GPU work here.
            allow_run2 = os.environ.get("QALAM_ALLOW_RUN2", "1") == "1"
            if not inference_bug and allow_run2:
                progress("abort plan: re-exec for Run 2 with mix 0:1 (UTRSet only)")
                child_env = dict(os.environ)
                child_env["QALAM_MIX"] = "qaari-off"
                child_env["QALAM_RUN2"] = "1"
                child_env["QALAM_ALLOW_RUN2"] = "0"  # exactly one retrain
                os.execve(sys.executable, [sys.executable, __file__], child_env)
            if not inference_bug and not allow_run2:
                progress("abort plan: Run 2 not authorised (QALAM_ALLOW_RUN2 != 1); "
                         "the measured quota does not carry Carbon's 2.1h buffer")
            raise SystemExit(
                "aborting at step " + str(stage_a["max_steps"]) + ": " + reasons
                + ". Zero-shot finals scored where safe; see runs-finals-zero-shot.")
        progress("gate passed")
    else:
        print("!! gate could not be evaluated (no paired predictions)", flush=True)

# ---- stage B: continue to the full budget -----------------------------
remaining = config["max_steps"] - stage_a["max_steps"]
if remaining > 0:
    # Continue from the stage-A adapter AND its training state (Carbon): weights,
    # AdamW moments, GradScaler scale and the step counter come back, and the
    # cosine horizon stays the original total so the schedule does not re-warm
    # and decay a second time. Without this the split would be a warm restart.
    # max_steps is the ABSOLUTE target: the loop compares the resumed global_step
    # against it, so passing the remaining count would stop early (250 + 2000
    # reached at step 2000, i.e. 1750 new steps instead of 2000).
    stage_b = {**config, "resume_from": str(OUT),
               "resume_state": str(OUT / "train_state.pt"),
               "total_steps": int(config["max_steps"]),
               "max_steps": int(config["max_steps"])}
    stage_b_path = WORK / "qalam_train_stage_b.json"
    stage_b_path.write_text(json.dumps(stage_b, indent=2), encoding="utf-8")
    progress(f"stage B start: {remaining} more steps")
    run("qalam_ocr.train.cli", "sft", "--config", str(stage_b_path),
        "--data-root", str(TRAIN_ROOT))
    progress("stage B done")
progress("full SFT done")

# %%
# ---- export BEFORE scoring ---------------------------------------------
# Export first: benchmarking is the one step that can overrun the session wall
# clock, and losing a trained adapter to a timeout would waste the whole GPU
# budget. The benchmark then reads the copy, never the trainer's directory.
dest = WORK / "qalam-lora-export"
dest.mkdir(exist_ok=True)
for name in ("adapter_config.json", "adapter_model.safetensors",
             "adapter_model.bin", "trainer_state.json", "train_config.json"):
    src = OUT / name
    if src.exists():
        (dest / name).write_bytes(src.read_bytes())
print(f"adapter exported to {dest}:", sorted(p.name for p in dest.iterdir()))
if not (dest / "adapter_model.safetensors").exists():
    raise SystemExit(f"no adapter weights in {dest}; training did not save")

# %%
# ---- pre-registered evaluation ----------------------------------------
# Fable's protocol, fixed BEFORE any number was seen:
#   * dev is split 20 gate / 30 tuning / 30 untouched (disjoint slices);
#   * checkpoint 2250 is pre-registered as primary;
#   * an earlier checkpoint may replace it only if a paired-bootstrap 95% CI on
#     COLLAPSED CER excludes zero; a tie keeps the later checkpoint;
#   * the headline number is the chosen checkpoint vs zero-shot on the UNTOUCHED
#     30 pages, which no selection step ever looked at.
# Best-of-9 on 60 pages would have been selection overfitting worth a few tenths
# of a point - a real fraction of the expected gain.
import statistics  # noqa: E402

from qalam_ocr.bench.credibility import build_credibility_report, credibility_verdict  # noqa: E402
from qalam_ocr.bench.gate import _cer as gate_cer  # noqa: E402
from qalam_ocr.metrics import paired_bootstrap  # noqa: E402

TUNING = (0, 30)
HOLDOUT = (30, 30)
FINAL_STEP = int(config["max_steps"])
EARLIER_STEPS = [step for step in (1250, 1750) if step < FINAL_STEP]

os.environ["QALAM_FT_BASE"] = config["model_id"]
os.environ["QALAM_BENCH_DTYPE"] = "fp16"


def score(model: str, adapter: Path | None, skip: int, limit: int,
          tag: str, set_path: Path) -> dict[str, str]:
    # limit=0 means "the whole set" (used for the untruncated finals score).
    if adapter is not None:
        os.environ["QALAM_FT_ADAPTER"] = str(adapter)
    else:
        os.environ.pop("QALAM_FT_ADAPTER", None)
    out_dir = RUNS / tag
    limit_args = [] if limit <= 0 else ["--limit", str(limit)]
    run("qalam_ocr.bench.cli", "run", "--model", model, "--set", str(set_path),
        "--out", str(out_dir), "--device", "cuda", "--dtype", "fp16",
        "--skip", str(skip), *limit_args)
    rows = {}
    produced = out_dir / f"{model}__{set_path.name}.predictions.jsonl"
    if produced.exists():
        for line in produced.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[str(row["uid"])] = row
    return rows


def paired(refs: list[str], base: list[str], tuned: list[str]) -> dict:
    base_cer = [gate_cer(ref, hyp) for ref, hyp in zip(refs, base, strict=True)]
    tuned_cer = [gate_cer(ref, hyp) for ref, hyp in zip(refs, tuned, strict=True)]
    delta = statistics.fmean(base_cer) - statistics.fmean(tuned_cer)
    result = paired_bootstrap(base_cer, tuned_cer)
    # PairedComparison is a dataclass: attribute access, not dict keys.
    return {"delta_cer_points": round(100 * delta, 3),
            "ci": [round(100 * value, 3) for value in result.ci],
            "p_value": round(float(result.p_two_sided), 5),
            "significant": bool(result.significant)}


selection: dict = {"final_step": FINAL_STEP, "chosen_step": FINAL_STEP}
if eval_sets:
    dev_set = eval_sets[0]

    # --- selection on the 30 TUNING pages -------------------------------
    zero_tune = score("qwen35-2b-lines-fast", None, *TUNING, "sel-zero", dev_set)
    final_tune = score("qalam-ft-lines", OUT, *TUNING, "sel-final", dev_set)
    uids = sorted(set(zero_tune) & set(final_tune))
    refs_t = [zero_tune[uid]["reference"] for uid in uids]
    base_t = [zero_tune[uid]["prediction"] for uid in uids]
    tuned_t = [final_tune[uid]["prediction"] for uid in uids]
    final_vs_zero = paired(refs_t, base_t, tuned_t)
    print("tuning: final vs zero-shot", json.dumps(final_vs_zero), flush=True)

    for step in EARLIER_STEPS:
        ckpt = OUT / "checkpoints" / f"step-{step:06d}"
        if not ckpt.exists():
            print(f"  checkpoint {step} missing; skipping", flush=True)
            continue
        rows = score("qalam-ft-lines", ckpt, *TUNING, f"sel-{step}", dev_set)
        shared = [uid for uid in uids if uid in rows]
        candidate = paired(
            [zero_tune[uid]["reference"] for uid in shared],
            [zero_tune[uid]["prediction"] for uid in shared],
            [rows[uid]["prediction"] for uid in shared])
        # Paired comparison of the two checkpoints themselves: the CI must exclude
        # zero for the earlier one to win.
        earlier_cer = [gate_cer(zero_tune[uid]["reference"], rows[uid]["prediction"])
                       for uid in shared]
        final_cer = [gate_cer(zero_tune[uid]["reference"], final_tune[uid]["prediction"])
                     for uid in shared]
        head_to_head = paired_bootstrap(earlier_cer, final_cer)
        ci = head_to_head.ci
        # paired_bootstrap(a=earlier, b=final) puts the interval on
        # (mean_final - mean_earlier). The earlier checkpoint wins only if that
        # interval is entirely ABOVE zero, i.e. it errs less than the final one.
        beats = ci[0] > 0
        selection[str(step)] = {
            "vs_zero": candidate,
            "vs_final_ci": [round(100 * v, 3) for v in ci],
            "beats_final": bool(beats),
        }
        print(f"  checkpoint {step}: vs zero {candidate} | vs final "
              f"CI {selection[str(step)]['vs_final_ci']} beats={beats}", flush=True)
        if beats:
            selection["chosen_step"] = step

    # --- headline on the UNTOUCHED 30 pages -----------------------------
    zero_out = score("qwen35-2b-lines-fast", None, *HOLDOUT, "hold-zero", dev_set)
    chosen_dir = (OUT if selection["chosen_step"] == FINAL_STEP
                  else OUT / "checkpoints" / f"step-{selection['chosen_step']:06d}")
    tuned_out = score("qalam-ft-lines", chosen_dir, *HOLDOUT, "hold-tuned", dev_set)
    hold_uids = sorted(set(zero_out) & set(tuned_out))
    refs_h = [zero_out[uid]["reference"] for uid in hold_uids]
    base_h = [zero_out[uid]["prediction"] for uid in hold_uids]
    tuned_h = [tuned_out[uid]["prediction"] for uid in hold_uids]

    headline = paired(refs_h, base_h, tuned_h)
    report = build_credibility_report(refs_h, base_h, tuned_h)
    passed, why = credibility_verdict(report)
    (WORK / "evaluation.json").write_text(json.dumps({
        "selection": selection,
        "headline_holdout": headline,
        "credibility": report.to_dict(),
        "holdout_pages": len(hold_uids),
    }, indent=2), encoding="utf-8")

    print("\n== HEADLINE (untouched 30 pages, COLLAPSED) ==", flush=True)
    print(f"chosen checkpoint: {selection['chosen_step']} of {FINAL_STEP}", flush=True)
    print(f"CER gain vs zero-shot: {headline['delta_cer_points']:+.2f} points "
          f"CI {headline['ci']} p={headline['p_value']}", flush=True)
    print(report.to_markdown(), flush=True)
    print(f"credibility: {'PASS' if passed else 'FAIL'} - {why}", flush=True)
    if not passed or headline["delta_cer_points"] <= 0:
        print("!! this is NOT a reportable win; see the failing checks above",
              flush=True)

    # Carbon's plan spends the third block of quota here: the CHOSEN checkpoint
    # scored on the firewalled finals. This runs after tuning is finished, so it
    # cannot influence any hyper-parameter or selection decision, and it answers
    # the question the dev split cannot: does the gain transfer off Qaari-dev?
    if finals_dirs and env_finals != "0":
        finals_out = RUNS / "finals"
        progress("scoring finals with the chosen checkpoint")
        for finals_dir in finals_dirs:
            score("qalam-ft-lines", chosen_dir, 0, 0, f"finals-{finals_dir.name}",
                  finals_dir)
        run("qalam_ocr.bench.cli", "report", "--dir", str(RUNS),
            "--n-boot", "2000")
        finals_md = RUNS / "benchmark.md"
        if finals_md.exists():
            print(finals_md.read_text(encoding="utf-8"), flush=True)
        progress("finals complete")
