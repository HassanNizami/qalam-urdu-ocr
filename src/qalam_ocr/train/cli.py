"""``qalam-train``: validate data, dry-run, SFT and (optional) GRPO.

``check`` and ``--dry-run`` never import torch, so the exact command that inspects a
dataset on a laptop is also the first command to run on the GPU box before a
multi-hour job.
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import TrainConfig
from .data import dataset_stats, validate_data_root

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qalam-train",
        description="Urdu OCR training: data checks, dry runs, LoRA SFT and GRPO.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="validate a data root and print split stats")
    check.add_argument("data_root", nargs="?", default=None,
                       help="shard root (or set --data-root / QALAM_DATA_ROOT)")
    check.add_argument("--data-root", dest="data_root_flag", default=None)
    check.add_argument("--max-chars", type=int, default=None,
                       help="drop labels longer than this many characters")
    check.set_defaults(handler=_cmd_check)

    for name, help_text in (
        ("sft", "LoRA supervised fine-tuning"),
        ("grpo", "optional GRPO reward tuning against CER"),
    ):
        train = sub.add_parser(name, help=help_text)
        train.add_argument("--config", default=None, help="JSON TrainConfig file")
        train.add_argument("--data-root", default=None)
        train.add_argument("--model-id", default=None)
        train.add_argument("--output-dir", default=None)
        train.add_argument("--epochs", type=float, default=None)
        train.add_argument("--lr", type=float, default=None)
        train.add_argument("--batch-size", type=int, default=None)
        train.add_argument("--grad-accum", type=int, default=None)
        train.add_argument("--lora-r", type=int, default=None)
        train.add_argument("--lora-r-llm", type=int, default=None)
        train.add_argument("--lora-r-vision", type=int, default=None)
        train.add_argument("--self-train-round", type=int, default=None,
                           help="self-training round (1 = width mining, 2 = hypothesis mining)")
        train.add_argument("--limit", type=int, default=None,
                           help="cap the number of training records")
        train.add_argument("--max-chars", type=int, default=None)
        train.add_argument("--real-repeat", type=int, default=None,
                           help="repeat real-page line crops in the train mix (default 3)")
        train.add_argument("--no-augment", dest="augment", action="store_false",
                           default=None, help="disable detector-margin augmentation")
        train.add_argument("--resume-from", default=None,
                           help="checkpoint/adapter directory to continue from")
        train.add_argument("--resume-state", default=None,
                           help="train_state.pt beside an adapter: restores optimizer "
                                "moments, GradScaler scale and the step counter")
        train.add_argument("--total-steps", type=int, default=None,
                           help="original cosine horizon when resuming, so the "
                                "schedule does not re-warm")
        train.add_argument("--loop", choices=("custom", "trainer"), default=None,
                           help="training loop (default custom: minimal PyTorch loop)")
        train.add_argument("--save-steps", type=int, default=None)
        train.add_argument("--log-steps", type=int, default=None)
        train.add_argument("--num-workers", type=int, default=None)
        train.add_argument("--scaler-init-scale", type=float, default=None)
        train.add_argument("--dry-run", action="store_true",
                           help="validate records and print counts without loading a model")
        train.add_argument("--authorization", default=None,
                           help="canonical signed training authorization envelope")
        train.add_argument("--run-id", default=None)
        train.add_argument("--local-base", default=None,
                           help="approved local no-symlink safetensors model tree")
        train.add_argument("--initializer-asset-id", default=None)
        train.add_argument("--asset-allowlist", default=None)
        train.add_argument("--registry", default=None)
        train.add_argument("--generation-card", default=None)
        train.add_argument("--correction-card", default=None)
        train.add_argument("--training-card", default=None)
        train.add_argument("--preflight-result", default=None)
        train.add_argument("--safe-resume", default=None,
                           help="optional signed safetensors+JSON resume tree (custom SFT only)")
        train.add_argument("--synth-root", default=None,
                           help="optional os.pathsep synthetic-root declaration")
        train.set_defaults(handler=_cmd_train, command_name=name)

    return parser


def _data_root(args: argparse.Namespace) -> str:
    root = getattr(args, "data_root", None) or getattr(args, "data_root_flag", None) \
        or os.environ.get("QALAM_DATA_ROOT")
    if not root:
        raise ValueError(
            "no data root given; pass --data-root DIR (or set QALAM_DATA_ROOT)")
    return str(root)


def _cmd_check(args: argparse.Namespace) -> int:
    root = validate_data_root(_data_root(args))
    stats = dataset_stats(root, max_chars=args.max_chars)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    empty = [split for split, data in stats["splits"].items() if not data["kept"]]
    if empty:
        print(f"qalam-train: warning: empty split(s): {', '.join(empty)}", file=sys.stderr)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    required = (
        'authorization', 'run_id', 'local_base', 'initializer_asset_id',
        'asset_allowlist', 'registry', 'generation_card', 'correction_card',
        'training_card', 'preflight_result',
    )
    if not args.dry_run:
        missing = [name for name in required if getattr(args, name, None) is None]
        if missing:
            raise ValueError('signed training inputs required: ' + ', '.join(missing))
    root = _data_root(args)
    config = TrainConfig.from_json(args.config) if args.config else TrainConfig()
    config = TrainConfig.from_args(args, base=config)
    validate_data_root(root)

    if args.dry_run:
        from .sft import run_dry

        run_dry(config, root)
        return 0

    from qalam_train_guard.runtime import GateRequest, authorize_training

    request = GateRequest(
        config=config.to_dict(),
        stage=args.command_name,
        data_root=root,
        local_base=args.local_base,
        authorization=args.authorization,
        run_id=args.run_id,
        initializer_asset_id=args.initializer_asset_id,
        asset_allowlist=args.asset_allowlist,
        registry=args.registry,
        generation_card=args.generation_card,
        correction_card=args.correction_card,
        training_card=args.training_card,
        preflight_result=args.preflight_result,
        base_dir=str(Path.cwd()),
        home_dir=pwd.getpwuid(os.getuid()).pw_dir,
        synth_root=args.synth_root,
        safe_resume=args.safe_resume,
    )
    grant = authorize_training(request)
    if args.command_name == "grpo":
        from .grpo import run_grpo

        summary = run_grpo(config, root, grant=grant)
    else:
        from .sft import run_sft

        summary = run_sft(config, root, grant=grant)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"qalam-train: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
