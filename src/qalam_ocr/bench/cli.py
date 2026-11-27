"""``qalam-bench``: list candidates, run a model over an evaluation set, score it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import __version__
from ..data.build_shards import write_eval_set
from ..data.ingest import IngestReport, iter_source
from .models import MODELS, list_models
from .report import collect_runs, write_report
from .runner import run_eval
from .sets import list_eval_sets, load_eval_set

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qalam-bench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"qalam-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("models", help="list benchmark candidates")
    listing.set_defaults(handler=_cmd_models)

    sets_cmd = sub.add_parser("sets", help="list evaluation sets under a directory")
    sets_cmd.add_argument("root", nargs="?", default="data/eval")
    sets_cmd.set_defaults(handler=_cmd_sets)

    build = sub.add_parser("build-set", help="ingest a registered source as an eval set")
    build.add_argument("source")
    build.add_argument("--out", required=True)
    build.add_argument("--limit", type=int, default=None)
    build.add_argument("--max-row-groups", type=int, default=None)
    build.set_defaults(handler=_cmd_build_set)

    run = sub.add_parser("run", help="run one model over one evaluation set")
    run.add_argument("--model", required=True)
    run.add_argument("--set", dest="set_path", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--skip", type=int, default=0,
                     help="skip the first N samples (score a disjoint dev slice)")
    run.add_argument("--device", default=None)
    run.add_argument("--dtype", default=None)
    run.add_argument("--no-resume", action="store_true")
    run.set_defaults(handler=_cmd_run)

    matrix = sub.add_parser("matrix", help="run every model over every set")
    matrix.add_argument("--sets", nargs="+", required=True)
    matrix.add_argument("--models", nargs="+", default=None)
    matrix.add_argument("--out", required=True)
    matrix.add_argument("--limit", type=int, default=None)
    matrix.add_argument("--skip", type=int, default=0)
    matrix.add_argument("--device", default=None)
    matrix.add_argument("--dtype", default=None)
    matrix.set_defaults(handler=_cmd_matrix)

    report = sub.add_parser("report", help="score predictions and write a leaderboard")
    report.add_argument("--dir", required=True)
    report.add_argument("--against", default=None,
                        help="model key to compare everything against (default: best)")
    report.add_argument("--n-boot", type=int, default=2000)
    report.set_defaults(handler=_cmd_report)

    return parser


def _cmd_models(args: argparse.Namespace) -> int:
    print(f"{'key':<12}{'kind':<13}{'params':<38}model")
    for row in list_models():
        print(f"{row['key']:<12}{row['kind']:<13}{row['params_hint'] or '-':<38}"
              f"{row['model_id'] or '-'}")
        if row["notes"]:
            print(f"  {row['notes']}")
    return 0


def _cmd_sets(args: argparse.Namespace) -> int:
    sets = list_eval_sets(args.root)
    if not sets:
        print(f"no evaluation sets under {args.root}", file=sys.stderr)
        return 2
    print(json.dumps([s.to_dict() for s in sets], ensure_ascii=False, indent=2))
    return 0


def _cmd_build_set(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    report = IngestReport(args.source)
    stream = iter_source(args.source, limit=args.limit,
                         max_row_groups=args.max_row_groups, report=report)
    manifest, references = write_eval_set(stream, out)
    print(json.dumps({
        "source": args.source,
        "ingest": report.to_dict(),
        "eval_set": {"references": str(references), "entries": len(manifest.entries),
                     "root_digest": manifest.root_digest},
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    eval_set = load_eval_set(args.set_path)
    outcome = run_eval(args.model, eval_set, args.out, limit=args.limit,
                       skip=getattr(args, "skip", 0) or 0,
                       resume=not args.no_resume, device=args.device,
                       dtype=args.dtype)
    print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
    return 0 if outcome.error is None else 1


def _cmd_matrix(args: argparse.Namespace) -> int:
    model_keys = args.models or [key for key in MODELS if key != "tesseract"]
    outcomes = []
    for set_path in args.sets:
        eval_set = load_eval_set(set_path)
        for model_key in model_keys:
            print(f"\n== {model_key} on {eval_set.name} ({len(eval_set)} samples)")
            outcome = run_eval(model_key, eval_set, args.out, limit=args.limit,
                               skip=getattr(args, "skip", 0) or 0,
                               device=args.device, dtype=args.dtype)
            outcomes.append(outcome.to_dict())
            if outcome.error:
                print(f"   !! {outcome.error}", file=sys.stderr)
    (Path(args.out).expanduser() / "matrix.json").write_text(
        json.dumps(outcomes, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [row for row in outcomes if row["error"]]
    print(f"\n{len(outcomes) - len(failed)}/{len(outcomes)} runs completed")
    return 0 if not failed else 1


def _cmd_report(args: argparse.Namespace) -> int:
    runs = collect_runs(args.dir, n_boot=args.n_boot)
    if not runs:
        print(f"no predictions found in {args.dir}", file=sys.stderr)
        return 2
    md_path, json_path = write_report(runs, args.dir, against=args.against)
    print(md_path.read_text(encoding="utf-8"))
    print(f"wrote {md_path} and {json_path}")
    for run in runs:
        print(run.report.summary(), file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
