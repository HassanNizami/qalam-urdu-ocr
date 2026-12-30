"""Newspaper launch/retention gates: synthetic artifacts only, no network or model data."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SCRIPT = ROOT / "data" / "run" / "launch_window.py"
HARVEST_SCRIPT = ROOT / "data" / "run" / "harvest_reports.sh"
ARCHIVAL_SCRIPT = ROOT / "data" / "kaggle-push" / "pro-news-archival" / "run.py"
DIGEST = hashlib.sha256(b"checkpoint").hexdigest()


def _load_launch(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, LAUNCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def launch() -> ModuleType:
    return _load_launch("launch_window_test")


def _load_archival() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pro_news_archival_test", ARCHIVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pro_news_archival_test"] = module
    spec.loader.exec_module(module)
    return module


def test_archival_resolver_remaps_stale_absolute_dataset_paths(tmp_path: Path) -> None:
    root = tmp_path / "qalam-news-ref400"
    actual = root / "qaari-lines" / "val" / "line.png"
    actual.parent.mkdir(parents=True)
    actual.write_bytes(b"image")
    stale = "/kaggle/input/datasets/hassannizami2012/qalam-news-ref400/qaari-lines/val/line.png"
    kernel = _load_archival()
    assert kernel.resolve_image(stale, root) == actual
    assert kernel.resolve_image("qaari-lines/val/line.png", root) == actual


def test_archival_notebook_cell_matches_run_py() -> None:
    notebook = json.loads(ARCHIVAL_SCRIPT.with_suffix(".ipynb").read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(cells) == 1
    assert "".join(cells[0]["source"]) == ARCHIVAL_SCRIPT.read_text(encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_verification(root: Path, **overrides: object) -> None:
    manifest_path = root / "retained.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "domain_gates_pass": True,
        "launch_allowed": True,
    }
    payload.update(overrides)
    path = root / "verification.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest["files"][path.name] = {"bytes": path.stat().st_size, "sha256": _sha(path)}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _make_retention(
    root: Path,
    checkpoint: bytes = b"checkpoint",
    retained_at: str = "2026-12-06T00:00:00+00:00",
) -> None:
    root.mkdir(parents=True)
    digest = hashlib.sha256(checkpoint).hexdigest()
    contents = {
        "news_combined.pt": checkpoint,
        "eval-unb.json": b"{}",
        "eval-gold.json": b"{}",
        f"journal-news_combined-{digest[:12]}-single.jsonl": b'{"uid":"unb0000"}\n{"uid":"gold0000"}\n',
        "journal-qalam-3-newspaper-70m-bbbbbbbbbbbb-single.jsonl": b'{"uid":"unb0000"}\n',
    }
    files = {}
    for name, content in contents.items():
        path = root / name
        path.write_bytes(content)
        files[name] = {"bytes": len(content), "sha256": _sha(path)}
    manifest = {
        "complete": True,
        "retained_at": retained_at,
        "checkpoint_sha256": digest,
        "combined_journal_uid_prefixes": ["gold", "unb"],
        "files": files,
    }
    (root / "retained.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_verification(root)


def test_complete_versioned_retention_opens_the_gate(
    launch: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "RETENTION_ROOT", tmp_path)
    root = tmp_path / f"pro-news-archival-{DIGEST}"
    _make_retention(root)
    assert launch.news_archival_retention() == root


@pytest.mark.parametrize(
    "damage",
    [
        "news_combined.pt",
        "eval-unb.json",
        "eval-gold.json",
        "verification.json",
        "verification-false",
        "verification-nonboolean",
        "verification-launch-false",
        "verification-launch-nonboolean",
        "verification-wrong-checkpoint",
        "verification-same-size-tamper",
        "verification-unlisted",
        "bad-verification",
        "combined-journal",
        "base-journal",
        "bad-manifest",
        "bad-prefixes",
        "bad-retained-at",
        "wrong-size",
        "checkpoint-content-tamper",
        "checkpoint-manifest-digest",
        "combined-journal-digest",
        "launch-sentinel-only",
    ],
)
def test_retention_fails_closed(
    launch: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    monkeypatch.setattr(launch, "RETENTION_ROOT", tmp_path)
    if damage == "launch-sentinel-only":
        (tmp_path / ".launched-1205-pro-news-archival").write_text("launched", encoding="utf-8")
    else:
        root = tmp_path / f"pro-news-archival-{DIGEST}"
        _make_retention(root)
        if damage == "combined-journal":
            next(root.glob("journal-news_combined-*")).unlink()
        elif damage == "base-journal":
            next(root.glob("journal-qalam-3-newspaper-70m-*")).unlink()
        elif damage == "verification-false":
            _write_verification(root, domain_gates_pass=False)
        elif damage == "verification-nonboolean":
            _write_verification(root, domain_gates_pass=1)
        elif damage == "verification-launch-false":
            _write_verification(root, launch_allowed=False)
        elif damage == "verification-launch-nonboolean":
            _write_verification(root, launch_allowed=1)
        elif damage == "verification-same-size-tamper":
            path = root / "verification.json"
            original_size = path.stat().st_size
            path.write_text(path.read_text(encoding="utf-8").replace(" ", "\n", 1), encoding="utf-8")
            assert path.stat().st_size == original_size
        elif damage == "verification-wrong-checkpoint":
            _write_verification(root, checkpoint_sha256="b" * 64)
        elif damage == "verification-unlisted":
            manifest_path = root / "retained.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["files"]["verification.json"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        elif damage == "bad-verification":
            path = root / "verification.json"
            path.write_text("{", encoding="utf-8")
            manifest_path = root / "retained.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"][path.name] = {"bytes": path.stat().st_size, "sha256": _sha(path)}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        elif damage == "bad-manifest":
            (root / "retained.json").write_text("{", encoding="utf-8")
        elif damage == "bad-prefixes":
            manifest_path = root / "retained.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["combined_journal_uid_prefixes"] = None
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        elif damage == "bad-retained-at":
            manifest_path = root / "retained.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["retained_at"] = "not-a-timestamp"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        elif damage == "checkpoint-content-tamper":
            (root / "news_combined.pt").write_bytes(b"Checkpoint")
        elif damage == "checkpoint-manifest-digest":
            manifest_path = root / "retained.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["news_combined.pt"]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        elif damage == "combined-journal-digest":
            original = f"journal-news_combined-{DIGEST[:12]}-single.jsonl"
            renamed = "journal-news_combined-000000000000-single.jsonl"
            (root / original).rename(root / renamed)
            manifest_path = root / "retained.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"][renamed] = manifest["files"].pop(original)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        elif damage == "wrong-size":
            (root / "news_combined.pt").write_bytes(b"different-size")
        else:
            (root / damage).unlink()
    assert launch.news_archival_retention() is None


def test_newer_unpassed_retention_cannot_fall_back_to_an_older_passing_one(
    launch: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "RETENTION_ROOT", tmp_path)
    old_checkpoint = b"old checkpoint"
    new_checkpoint = b"new checkpoint"
    old_digest = hashlib.sha256(old_checkpoint).hexdigest()
    new_digest = hashlib.sha256(new_checkpoint).hexdigest()
    _make_retention(
        tmp_path / f"pro-news-archival-{old_digest}",
        checkpoint=old_checkpoint,
        retained_at="2026-12-06T00:00:00+00:00",
    )
    new_root = tmp_path / f"pro-news-archival-{new_digest}"
    _make_retention(
        new_root,
        checkpoint=new_checkpoint,
        retained_at="2026-12-06T01:00:00+00:00",
    )
    _write_verification(new_root, domain_gates_pass=False, launch_allowed=False)
    assert launch.news_archival_retention() is None


@pytest.mark.parametrize("blocked_arm", ["hand-pro", "pro-merged"])
@pytest.mark.parametrize("retention_state", ["missing", "unpassed"])
def test_launcher_cannot_race_past_retention(
    launch: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked_arm: str,
    retention_state: str,
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "data" / "run"
    run_dir.mkdir(parents=True)
    retention_root = repo / "data" / "evals" / "kernel-reports"
    if retention_state == "unpassed":
        root = retention_root / f"pro-news-archival-{DIGEST}"
        _make_retention(root)
        _write_verification(root, domain_gates_pass=False, launch_allowed=False)
    monkeypatch.setattr(launch, "REPO", repo)
    monkeypatch.setattr(launch, "RETENTION_ROOT", retention_root)
    monkeypatch.setattr(launch, "LOG", tmp_path / "launch.log")
    monkeypatch.setattr(
        launch, "FIRE_AFTER", launch.dt.datetime(2000, 1, 1, tzinfo=launch.dt.timezone.utc)
    )
    monkeypatch.setattr(launch, "kernel_status", lambda _ref: "IDLE")
    monkeypatch.setattr(launch, "gpu_hours_left", lambda: 10.0)
    for name, _ref in launch.QUEUE:
        if name not in {"hand-pro", "pro-merged"} or name == "hand-pro" and blocked_arm == "pro-merged":
            launch.sentinel(name).write_text("launched\n", encoding="utf-8")
    calls = []

    def forbidden_run(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Kaggle must not be called before local retention")

    monkeypatch.setattr(launch.subprocess, "run", forbidden_run)
    assert launch.main() == 0
    assert calls == []
    assert not launch.sentinel(blocked_arm).exists()


def test_complete_retention_allows_the_next_arm(
    launch: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "data" / "run").mkdir(parents=True)
    reports = repo / "data" / "evals" / "kernel-reports"
    _make_retention(reports / f"pro-news-archival-{DIGEST}")
    monkeypatch.setattr(launch, "REPO", repo)
    monkeypatch.setattr(launch, "RETENTION_ROOT", reports)
    monkeypatch.setattr(launch, "LOG", tmp_path / "launch.log")
    monkeypatch.setattr(
        launch, "FIRE_AFTER", launch.dt.datetime(2000, 1, 1, tzinfo=launch.dt.timezone.utc)
    )
    monkeypatch.setattr(launch, "kernel_status", lambda _ref: "IDLE")
    monkeypatch.setattr(launch, "gpu_hours_left", lambda: 10.0)
    monkeypatch.setattr(launch.time, "sleep", lambda _seconds: None)
    for name, _ref in launch.QUEUE:
        if name not in {"hand-pro", "pro-merged"}:
            launch.sentinel(name).write_text("launched\n", encoding="utf-8")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    assert launch.main() == 0
    assert len(calls) == 1
    assert calls[0][:3] == [str(launch.KAGGLE), "kernels", "push"]
    assert launch.sentinel("hand-pro").is_file()


def _fake_kaggle(path: Path) -> None:
    code = "#!" + sys.executable + "\n" + r'''
import hashlib
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
action = args[1]
ref = args[2]
unb = ref.endswith("/qalam-unb-dense")
combined = ref.endswith("/qalam-pro-news-archival")
complete = unb or combined
if action == "status":
    error = combined and os.environ.get("QALAM_FAKE_ERROR")
    state = "ERROR" if error else ("COMPLETE" if complete else "RUNNING")
    print(f'{ref} has status "KernelWorkerStatus.{state}"')
    raise SystemExit(0)

base_name = "journal-qalam-3-newspaper-70m-bbbbbbbbbbbb-single.jsonl"
tuned_name = "journal-unb_tuned-cccccccccccc-single.jsonl"
combined_name = "journal-news_combined-aaaaaaaaaaaa-single.jsonl"
if action == "files":
    print("name,size")
    if unb:
        for name in ("base.json", "eval.json", base_name, tuned_name):
            print(f"{name},10")
    elif combined and not os.environ.get("QALAM_FAKE_ERROR"):
        for name in ("eval-unb.json", "eval-gold.json", "news_combined.pt", combined_name):
            print(f"{name},10")
    raise SystemExit(0)
if action != "output":
    raise SystemExit(2)

out = Path(args[args.index("-p") + 1])
out.mkdir(parents=True, exist_ok=True)

def write_json(name, payload):
    (out / name).write_text(json.dumps(payload), encoding="utf-8")

def write_journal(name, prefixes):
    rows = []
    for prefix, count in prefixes:
        rows.extend({"uid": f"{prefix}{i:04d}", "text": "x", "cer": 0.5} for i in range(count))
    (out / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

if unb:
    write_json("base.json", {"blocks": 350, "journal": base_name})
    write_json("eval.json", {"blocks": 350, "journal": tuned_name})
    write_journal(base_name, (("unb", 350),))
    write_journal(tuned_name, (("unb", 350),))
elif combined:
    checkpoint = b"synthetic combined checkpoint"
    assert hashlib.sha256(checkpoint).hexdigest() == "a" * 64
    (out / "news_combined.pt").write_bytes(checkpoint)
    write_json("eval-unb.json", {"blocks": 350, "journal": "/kaggle/working/" + combined_name})
    if not os.environ.get("QALAM_FAKE_ERROR"):
        write_json("eval-gold.json", {"blocks": 400, "journal": "/kaggle/working/" + combined_name})
    prefixes = [("unb", 350)]
    if not os.environ.get("QALAM_FAKE_INVALID") and not os.environ.get("QALAM_FAKE_ERROR"):
        prefixes.append(("gold", 400))
    write_journal(combined_name, prefixes)
'''
    # The fixture checkpoint digest is fixed to keep the retention path deterministic.
    checkpoint_digest = hashlib.sha256(b"synthetic combined checkpoint").hexdigest()
    code = code.replace('assert hashlib.sha256(checkpoint).hexdigest() == "a" * 64',
                        f'assert hashlib.sha256(checkpoint).hexdigest() == "{checkpoint_digest}"')
    code = code.replace('combined_name = "journal-news_combined-aaaaaaaaaaaa-single.jsonl"',
                        f'combined_name = "journal-news_combined-{checkpoint_digest[:12]}-single.jsonl"')
    path.write_text(code, encoding="utf-8")
    path.chmod(0o755)


def _run_harvest(
    repo: Path, fake: Path, monkeypatch: pytest.MonkeyPatch, invalid: bool = False, error: bool = False
) -> None:
    monkeypatch.setenv("QALAM_REPO", str(repo))
    monkeypatch.setenv("QALAM_KAGGLE", str(fake))
    monkeypatch.setenv("QALAM_PYTHON", sys.executable)
    if invalid:
        monkeypatch.setenv("QALAM_FAKE_INVALID", "1")
    else:
        monkeypatch.delenv("QALAM_FAKE_INVALID", raising=False)
    if error:
        monkeypatch.setenv("QALAM_FAKE_ERROR", "1")
    else:
        monkeypatch.delenv("QALAM_FAKE_ERROR", raising=False)
    subprocess.run(["sh", str(HARVEST_SCRIPT)], cwd=repo, check=True, capture_output=True, timeout=60)


@pytest.mark.parametrize(("invalid", "error"), [(False, False), (True, False), (False, True)])
def test_harvest_retains_all_paired_inputs_atomically(
    launch: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: bool,
    error: bool,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    fake = tmp_path / "fake-kaggle"
    _fake_kaggle(fake)
    _run_harvest(repo, fake, monkeypatch, invalid=invalid, error=error)
    reports = repo / "data" / "evals" / "kernel-reports"
    retained = [p for p in reports.glob("pro-news-archival-*/retained.json")
                if "-partial-" not in p.parent.name]
    partial = list(reports.glob("pro-news-archival-partial-*/retained.json"))
    if invalid:
        assert retained == []
        assert partial == []
        return
    monkeypatch.setattr(launch, "RETENTION_ROOT", reports)
    if error:
        assert retained == []
        assert len(partial) == 1
        final = partial[0].parent
        manifest = json.loads(partial[0].read_text(encoding="utf-8"))
        assert manifest["complete"] is False
        assert manifest["source_status"] == "ERROR"
        assert len(manifest["files"]) == 7
        combined = next(final.glob("journal-news_combined-*"))
        assert len(combined.read_text(encoding="utf-8").splitlines()) == 350
        assert launch.news_archival_retention() is None
    else:
        assert len(retained) == 1
        final = retained[0].parent
        manifest = json.loads(retained[0].read_text(encoding="utf-8"))
        assert manifest["complete"] is True
        assert manifest["checkpoint_sha256"] == final.name.removeprefix("pro-news-archival-")
        assert len(manifest["files"]) == 8
        combined = next(final.glob("journal-news_combined-*"))
        assert len(combined.read_text(encoding="utf-8").splitlines()) == 750
        base = next(final.glob("journal-qalam-3-newspaper-70m-*"))
        assert len(base.read_text(encoding="utf-8").splitlines()) == 350
        assert launch.news_archival_retention() is None
        _write_verification(final)
        assert launch.news_archival_retention() == final
    checkpoint = final / "news_combined.pt"
    original = (checkpoint.read_bytes(), checkpoint.stat().st_mtime_ns)
    _run_harvest(repo, fake, monkeypatch, error=error)
    assert (checkpoint.read_bytes(), checkpoint.stat().st_mtime_ns) == original
