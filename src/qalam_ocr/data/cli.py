"""``qalam-data``: build, inspect and verify Urdu OCR training data.

Commands mirror the pipeline stages, and every one writes inspectable files (images
plus labels plus a manifest) rather than an opaque cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .build_shards import write_dataset, write_eval_set
from .fonts import FONTS, available_fonts, font_dir, install_fonts
from .generate import SyntheticPlan, generate_synthetic
from .ingest import IngestReport, iter_local_pairs, iter_source
from .qa import QaStats
from .sources import SOURCES, list_sources, resolve_files
from .splits import Manifest

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qalam-data",
        description="Urdu OCR data: font setup, real ingest, synthetic generation, shards, manifests.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- sources ----------------------------------------------------------
    sources = sub.add_parser("sources", help="list registered real Urdu sources")
    sources.add_argument("--json", action="store_true", help="emit JSON")
    sources.set_defaults(handler=_cmd_sources)

    files = sub.add_parser("files", help="resolve a source's parquet files")
    files.add_argument("source")
    files.set_defaults(handler=_cmd_files)

    # -- fonts ------------------------------------------------------------
    fonts = sub.add_parser("fonts", help="list or install the OFL Urdu fonts")
    fonts.add_argument("--install", action="store_true")
    fonts.add_argument("--keys", nargs="*", default=None)
    fonts.add_argument("--force", action="store_true")
    fonts.set_defaults(handler=_cmd_fonts)

    # -- ingest -----------------------------------------------------------
    ingest = sub.add_parser("ingest", help="ingest real data (parquet source or local folder)")
    ingest.add_argument("target", help="a registry source key, or 'local'")
    ingest.add_argument("--dir", default=None, help="directory for 'local' ingest")
    ingest.add_argument("--limit", type=int, default=None,
                        help="stop after N samples (default: the whole source)")
    ingest.add_argument("--row-groups", type=int, default=None,
                        help="cap row groups read per file (limits remote transfer)")
    ingest.add_argument("--out", required=True)
    ingest.add_argument("--shard-size", type=int, default=500)
    ingest.add_argument("--no-qa", action="store_true")
    ingest.add_argument("--eval-set", action="store_true",
                        help="write benchmark images + references instead of training shards")
    ingest.add_argument("--allow-noncommercial", action="store_true",
                        help="permit non-commercial sources in training shards")
    ingest.set_defaults(handler=_cmd_ingest)

    # -- generate ---------------------------------------------------------
    generate = sub.add_parser("generate", help="render synthetic Urdu documents")
    generate.add_argument("--count", type=int, default=100)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--out", required=True)
    generate.add_argument("--fonts", nargs="*", default=None)
    generate.add_argument("--layouts", nargs="*", default=None,
                          help="subset of line paragraph page table form mixed")
    generate.add_argument("--severity", type=float, default=1.0)
    generate.add_argument("--shard-size", type=int, default=500)
    generate.add_argument("--corpus", default=None,
                          help="text corpus file (one document per line); "
                               "defaults to the builtin sentence pool")
    generate.set_defaults(handler=_cmd_generate)

    corpus = sub.add_parser("corpus", help="build a text corpus for synthetic rendering")
    corpus.add_argument("--upti-zip", default=None, help="UPTI 2.0 archive (Zenodo, CC-BY-4.0)")
    corpus.add_argument("--texts", nargs="*", default=None, help="extra .txt files to include")
    corpus.add_argument("--out", required=True)
    corpus.add_argument("--limit", type=int, default=None)
    corpus.set_defaults(handler=_cmd_corpus)

    # -- verify / stats ---------------------------------------------------
    verify = sub.add_parser("verify", help="verify a manifest digest and split leakage")
    verify.add_argument("path")
    verify.set_defaults(handler=_cmd_verify)

    stats = sub.add_parser("stats", help="summarise a built dataset directory")
    stats.add_argument("path")
    stats.set_defaults(handler=_cmd_stats)

    return parser


# --------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------

def _cmd_sources(args: argparse.Namespace) -> int:
    rows = list_sources()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print(f"{'key':<14}{'role':<12}{'license':<16}repo")
    for row in rows:
        print(f"{row['key']:<14}{row['role']:<12}"
              f"{(row['license'] or 'unstated'):<16}{row['repo_id']}")
        print(f"  {row['description']}")
        if row["notes"]:
            print(f"  note: {row['notes']}")
    return 0


def _cmd_files(args: argparse.Namespace) -> int:
    try:
        urls = resolve_files(SOURCES[args.source])
    except KeyError:
        print(f"unknown source {args.source!r}; known: {', '.join(sorted(SOURCES))}",
              file=sys.stderr)
        return 2
    for url in urls:
        print(url)
    return 0


def _cmd_fonts(args: argparse.Namespace) -> int:
    if args.install:
        installed = install_fonts(keys=args.keys, force=args.force)
        for key, digest in installed.items():
            print(f"{key:<16}{FONTS[key].family:<22}{digest[:16]}…")
        print(f"fonts in {font_dir()}")
        return 0
    present = set(available_fonts())
    print(f"cache: {font_dir()}")
    for key, info in FONTS.items():
        mark = "installed" if key in present else "-"
        print(f"{key:<16}{info.style:<10}{info.family:<22}{mark}")
    if not present:
        print("\nnone installed; run `qalam-data fonts --install`")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    report = IngestReport(source=args.target, qa=QaStats())

    if args.target == "local":
        if not args.dir:
            print("--dir is required for local ingest", file=sys.stderr)
            return 2
        stream = iter_local_pairs(args.dir, qa=not args.no_qa, report=report)
    else:
        stream = iter_source(
            args.target, limit=args.limit, max_row_groups=args.row_groups,
            qa=not args.no_qa, report=report)

    if args.eval_set:
        manifest, references = write_eval_set(_tee(stream, out / "labels"), out)
        print(json.dumps({
            "ingest": {**report.to_dict(), "limit": args.limit},
            "eval_set": {
                "references": str(references),
                "entries": len(manifest.entries),
                "root_digest": manifest.root_digest,
            },
        }, ensure_ascii=False, indent=2))
        return 0

    manifest, summaries, skipped = write_dataset(
        _tee(stream, out / "labels"), out, shard_size=args.shard_size,
        allow_noncommercial=args.allow_noncommercial)

    print(json.dumps({
        "ingest": {**report.to_dict(), "limit": args.limit},
        "policy_skipped": skipped,
        "manifest": {
            "entries": len(manifest.entries),
            "root_digest": manifest.root_digest,
            "counts": manifest.counts(),
            "by_source": manifest.by_source(),
        },
        "shards": {split: summary.to_dict() for split, summary in summaries.items()},
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_corpus(args: argparse.Namespace) -> int:
    from .corpora import iter_upti_zip, write_corpus

    def _lines():
        if args.upti_zip:
            yield from iter_upti_zip(args.upti_zip)
        for extra in args.texts or ():
            with open(extra, encoding="utf-8") as handle:  # noqa: PTH123
                yield from handle

    if not args.upti_zip and not args.texts:
        print("nothing to collect: pass --upti-zip and/or --texts", file=sys.stderr)
        return 2
    written = write_corpus(_lines(), args.out, limit=args.limit)
    print(json.dumps({"out": str(args.out), "lines": written}, ensure_ascii=False, indent=2))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    layouts = None
    if args.layouts:
        from .generate import LAYOUT_WEIGHTS
        known = dict(LAYOUT_WEIGHTS)
        unknown = [name for name in args.layouts if name not in known]
        if unknown:
            print(f"unknown layouts: {unknown}; known: {list(known)}", file=sys.stderr)
            return 2
        layouts = [(name, known[name]) for name in args.layouts]

    plan = SyntheticPlan(
        count=args.count, seed=args.seed, fonts=args.fonts,
        severity=args.severity, layouts=layouts or SyntheticPlan().layouts)
    pool = None
    if args.corpus:
        from .corpora import iter_texts
        pool = list(iter_texts(corpus=args.corpus))
        if not pool:
            print(f"corpus is empty: {args.corpus}", file=sys.stderr)
            return 2

    stats = QaStats()
    try:
        stream = generate_synthetic(plan, pool=pool, stats=stats)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    manifest, summaries, skipped = write_dataset(
        _tee(stream, out / "labels"), out, shard_size=args.shard_size)
    print(json.dumps({
        "generated": stats.to_dict(),
        "policy_skipped": skipped,
        "manifest": {
            "entries": len(manifest.entries),
            "root_digest": manifest.root_digest,
            "counts": manifest.counts(),
            "leakage": manifest.group_leakage(),
        },
        "shards": {split: summary.to_dict() for split, summary in summaries.items()},
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = Manifest.read(args.path)
    result = manifest.verify(args.path)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def _cmd_stats(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser()
    manifest_path = root / "manifest.jsonl"
    if not manifest_path.exists():
        print(f"no manifest at {manifest_path}", file=sys.stderr)
        return 2
    manifest = Manifest.read(manifest_path)
    images = list(root.glob("*/*.png"))
    sizes = [path.stat().st_size for path in images]
    print(json.dumps({
        "entries": len(manifest.entries),
        "counts": manifest.counts(),
        "by_source": manifest.by_source(),
        "groups": len({entry.split_group for entry in manifest.entries}),
        "root_digest": manifest.root_digest,
        "images": len(images),
        "image_megabytes": round(sum(sizes) / 1e6, 1) if sizes else 0.0,
        "mean_chars": round(
            sum(e.chars for e in manifest.entries) / max(1, len(manifest.entries)), 1),
        "leakage": manifest.group_leakage(),
    }, indent=2))
    return 0


def _tee(samples, label_dir: Path):
    """Write ``uid.txt`` sidecars while streaming, so shards remain auditable."""
    label_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        (label_dir / f"{sample.uid[:24]}.txt").write_text(sample.text_norm, encoding="utf-8")
        yield sample


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
