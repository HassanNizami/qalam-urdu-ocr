"""Private Kaggle entry point for Qalam's pinned clean-room MMU pretraining run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

INPUT = Path(os.environ.get("QALAM_INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get(
    "QALAM_WORK_ROOT",
    "/kaggle/working" if Path("/kaggle/working").exists() else os.getcwd(),
))
PREPARE_ONLY = os.environ.get("QALAM_PREPARE_ONLY") == "1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(name: str) -> Path:
    matches = sorted(INPUT.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {name} under {INPUT}, found {len(matches)}")
    return matches[0]


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    card_path = artifact("owned-pretrain-run-card.json")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    run_id = card["run_id"]
    expected = card["artifacts"]
    paths = {name: artifact(name) for name in expected}
    for name, path in paths.items():
        actual = sha256(path)
        if actual != expected[name]["sha256"]:
            raise RuntimeError(f"{name} SHA256 mismatch: {actual} != {expected[name]['sha256']}")

    train = card["training"]
    data = card["data"]
    out = WORK / f"{run_id}.pt"
    log = WORK / f"{run_id}.log"
    argv = [
        str(paths["owned_pretrain.py"]),
        "--data", str(paths[data["local_file"]]),
        "--config", data["config"],
        "--steps", str(train["steps"]),
        "--batch", str(train["batch"]),
        "--backbone", train["backbone"],
        "--accum", str(train["accum"]),
        "--imgW", str(train["imgW"]),
        "--imgH", str(train.get("imgH", 32)),
        "--lr", str(train["lr"]),
        "--val-every", str(train["val_every"]),
        "--val-size", str(train["val_size"]),
        "--val-skip", str(train.get("val_skip", 1)),
        "--shuffle", str(train.get("shuffle", "stream")),
        "--max-hours", str(train["max_hours"]),
        "--device", "auto",
        "--out", str(out),
        "--log", str(log),
    ]
    if data.get("charset_extra_file"):
        argv += ["--charset-extra-file", str(paths[data["charset_extra_file"]])]
    if train.get("init_checkpoint"):
        argv += ["--init", str(paths[train["init_checkpoint"]])]
    if card.get("data", {}).get("exclude_text_file") or train.get("exclude_text_file"):
        name = train.get("exclude_text_file") or card["data"]["exclude_text_file"]
        argv += ["--exclude-text-file", str(paths[name])]
    if int(train.get("digit_oversample", 1)) != 1:
        argv += ["--digit-oversample", str(int(train["digit_oversample"]))]

    if PREPARE_ONLY:
        print(json.dumps({
            "status": "PREPARED_ONLY",
            "run_id": run_id,
            "verified_artifacts": {name: str(path) for name, path in paths.items()},
            "argv": argv,
        }, indent=2), flush=True)
        return

    for package, module in (("pyarrow", "pyarrow"), ("timm", "timm")):
        if importlib.util.find_spec(module) is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)
    wheel = next(path for path in paths.values() if path.suffix == ".whl")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheel),
    ], check=True)
    print("verified run card and installed pinned source wheel", flush=True)
    sys.argv = argv
    try:
        runpy.run_path(str(paths["owned_pretrain.py"]), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise

    if not out.is_file() or not log.is_file():
        raise RuntimeError("training returned without both checkpoint and log")
    text = log.read_text(encoding="utf-8")
    matches = re.findall(r"best_val_line_cer=([0-9.]+)@(-?\d+)", text)
    if not matches:
        raise RuntimeError("final best validation CER was not recorded")
    best_cer, best_step = matches[-1]
    metric = card.get("metric", {}).get("name", "corpus_cer_on_mmu_internal_dev")
    result = {
        "schema": "qalam.clean-room-training-result/v1",
        "run_id": run_id,
        "status": "COMPLETE",
        "metric": metric,
        "best_val_corpus_cer": float(best_cer),
        "best_step": int(best_step),
        "run_card_sha256": sha256(card_path),
        "checkpoint": {"path": str(out), "bytes": out.stat().st_size, "sha256": sha256(out)},
        "log": {"path": str(log), "bytes": log.stat().st_size, "sha256": sha256(log)},
        "locked_test_access": False,
        "certification_claim": False,
    }
    result_path = WORK / f"{run_id}.result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (WORK / f"{run_id}.run-card.json").write_text(
        json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
