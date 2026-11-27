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

    # -- mine line crops --------------------------------------------------
    mine = sub.add_parser(
        "mine-lines",
        help="cut page scans into line crops and align their page transcript",
    )
    mine.add_argument("source", help="dataset directory with labels/ and train/val/")
    mine.add_argument("--out", required=True)
    mine.add_argument("--dataset", default="qaari-lines")
    mine.add_argument("--splits", nargs="+", default=["train", "val"])
    mine.add_argument("--limit", type=int, default=None, help="cap pages written")
    mine.add_argument("--min-line-height", type=int, default=48)
    mine.add_argument("--max-chars-per-line", type=int, default=400)
    mine.add_argument("--image-format", choices=("png", "jpg"), default="png")
    mine.add_argument("--use-hypothesis-align", action="store_true",
                      help="align by per-line OCR hypotheses (round-2 mining)")
    mine.add_argument("--hypotheses-dir", default=None,
                      help="dir of <page>.json line-hypothesis lists (round-2)")
    mine.add_argument("--boundary-weight", type=float, default=0.35)
    mine.add_argument("--min-coverage", type=float, default=0.55)
    mine.add_argument("--only-hypotheses", action="store_true",
                      help="mine only pages that have a hypothesis file")
    mine.add_argument("--hypothesis-cut-labels", action="store_true",
                      help="cut labels at each crop's own hypothesis boundary "
                           "instead of at transcript line breaks")
    mine.set_defaults(handler=_cmd_mine)

    # -- pre-registered round-2 data decision ------------------------------
    decide = sub.add_parser(
        "decide-round2",
        help="apply the pre-registered round-2 data rule to cached hypotheses",
    )
    decide.add_argument("page_root",
                        help="page dataset with labels/ and train/val/")
    decide.add_argument("--hypotheses-dir", required=True,
                        help="dir of <page>.json per-line hypothesis lists")
    decide.add_argument("--splits", nargs="+", default=["train", "val"])
    decide.add_argument("--limit", type=int, default=None)
    decide.add_argument("--min-line-coverage", type=float, default=0.55)
    decide.add_argument("--max-line-cer", type=float, default=0.40)
    decide.add_argument("--min-page-keep", type=float, default=0.70)
    decide.add_argument("--bias-check", action="store_true",
                        help="also compare geometry of kept vs dropped pages")
    decide.add_argument("--bias-limit", type=int, default=None,
                        help="cap pages examined by the bias check")
    decide.add_argument("--diagnostics", default=None,
                        help="page-diagnostics.jsonl from the mining run")
    decide.add_argument("--json", action="store_true", help="emit JSON only")
    decide.set_defaults(handler=_cmd_decide_round2)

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


def _cmd_mine(args: argparse.Namespace) -> int:
    from .mine import MineConfig, mine_dataset

    config = MineConfig(
        min_line_height=args.min_line_height,
        max_chars_per_line=args.max_chars_per_line,
        image_format=args.image_format,
        use_hypothesis_align=args.use_hypothesis_align,
        hypothesis_cut_labels=args.hypothesis_cut_labels,
        boundary_weight=args.boundary_weight,
        min_line_coverage=args.min_coverage,
    )
    report = mine_dataset(
        args.source, args.out, dataset=args.dataset,
        splits=tuple(args.splits), limit=args.limit, config=config,
        hypotheses_dir=args.hypotheses_dir,
        require_hypotheses=args.only_hypotheses)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_decide_round2(args: argparse.Namespace) -> int:
    from .decide import decide, round2_metrics
    from .mine import MineConfig

    config = MineConfig(
        use_hypothesis_align=True,
        min_line_coverage=args.min_line_coverage,
        max_line_cer=args.max_line_cer,
        min_page_keep=args.min_page_keep,
    )
    diagnostics = args.diagnostics
    if diagnostics is None:
        for candidate in (Path(args.hypotheses_dir).parent /
                          "qaari-lines" / "page-diagnostics.jsonl",):
            if candidate.exists():
                diagnostics = str(candidate)
    from .decide import metrics_from_diagnostics

    if diagnostics and Path(diagnostics).exists():
        # Prefer the miner's own per-page numbers: they include the pages it
        # dropped, which recomputation cannot see.
        cer_path = Path(args.hypotheses_dir).parent / "page-cer.json"
        metrics = metrics_from_diagnostics(
            diagnostics, cer_path if cer_path.exists() else None,
            min_page_keep=config.min_page_keep, min_lines=config.min_lines)
    else:
        metrics = round2_metrics(
            args.page_root, args.hypotheses_dir, config=config,
            splits=tuple(args.splits), limit=args.limit)
    action, reason = decide(metrics)
    payload = {"action": action, "reason": reason, **metrics.to_dict()}
    bias = None
    if args.bias_check and diagnostics and Path(diagnostics).exists():
        from .decide import bias_check

        bias = bias_check(args.page_root, diagnostics, config=config,
                          splits=tuple(args.splits), limit=args.bias_limit)
        payload["selection_bias"] = bias
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(json.dumps(metrics.to_dict(), indent=2))
    print()
    labels = {"a": "TRAIN 1:1", "b": "TRAIN UTRSet-heavy",
              "c": "width-split fallback (never)", "d": "DO NOT TRAIN"}
    print(f"decision: ({action}) {labels.get(action, action)}")
    print(f"why     : {reason}")
    if bias is not None:
        print()
        print(f"selection bias: {bias['pages_kept']} kept vs "
              f"{bias['pages_dropped']} dropped pages")
        print(f"  median kept   : {bias['median_kept']}")
        print(f"  median dropped: {bias['median_dropped']}")
        if bias["selection_bias_detected"]:
            print("  !! the filter kept the easier half: "
                  + "; ".join(bias["selection_bias_flags"]))
        else:
            print("  no systematic geometry difference between kept and dropped")
    return 0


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
