"""Read-only probe: UTRNet-Large block CER under layout and padding variants.

For a few newspaper blocks, score the same block under several layout and
padding settings to see which knob recovers lines the default pipeline drops.
Model, preprocessing and width rules come from utrnet_eval (imported as ue);
scoring uses the same block_cer as the benchmark. Only --out is written.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import utrnet_eval as ue
from PIL import Image

from qalam_ocr.bench.stitch import block_cer
from qalam_ocr.preprocess.layout_rtl import crop, detect_layout

CHUNK = 16

# name -> layout kwargs for detect_layout, padding mode for the forward pass.
VARIANTS = {
    "base": {"layout": {}, "padding": "block"},
    "gap08": {"layout": {"line_gap_ratio": 0.08}, "padding": "block"},
    "gap10": {"layout": {"line_gap_ratio": 0.10}, "padding": "block"},
    "colgap02": {"layout": {"min_gap_ratio": 0.02}, "padding": "block"},
    "gap08col02": {"layout": {"line_gap_ratio": 0.08, "min_gap_ratio": 0.02}, "padding": "block"},
    "thr15": {"layout": {"line_gap_ratio": 0.08, "line_threshold_ratio": 0.15}, "padding": "block"},
    "thr10": {"layout": {"line_gap_ratio": 0.08, "line_threshold_ratio": 0.10}, "padding": "block"},
    "base_batch1": {"layout": {}, "padding": "batch1"},
    "base_bucketed": {"layout": {}, "padding": "bucketed"},
}


def pieces_for(page, layout_kwargs):
    """Line crops in reading order, filtered exactly as utrnet_eval filters them."""
    layout = detect_layout(page, **layout_kwargs)
    pieces = []
    for region in layout.regions:
        if region.height <= 0 or region.width / region.height > 150:
            continue
        pieces.append(crop(page, region, pad=4))
    return pieces


def decode_chunk(model, converter, opt, device, pieces, width):
    """One forward pass at a fixed width; CTC greedy decode, as in utrnet_eval."""
    batch = torch.stack([ue.prepare_at(p, opt, width) for p in pieces]).to(device)
    with torch.no_grad():
        preds = model(batch)
    _, pred_index = preds.max(2)
    decoded = converter.decode(
        pred_index.data, torch.IntTensor([preds.size(1)] * len(pieces)))
    return [text.strip() for text in decoded]


def decode_block(model, converter, opt, device, pieces, padding):
    """Decode all line pieces of one block under the given padding mode."""
    if not pieces:
        return []
    if padding == "block":
        width = ue.block_width(pieces, opt)
        lines = []
        for start in range(0, len(pieces), CHUNK):
            chunk = pieces[start:start + CHUNK]
            lines.extend(decode_chunk(model, converter, opt, device, chunk, width))
        return lines
    if padding == "batch1":
        lines = []
        for piece in pieces:
            width = ue.block_width([piece], opt)
            lines.extend(decode_chunk(model, converter, opt, device, [piece], width))
        return lines
    if padding == "bucketed":
        widths = [ue.block_width([p], opt) for p in pieces]
        order = sorted(range(len(pieces)), key=lambda i: widths[i])
        lines = [""] * len(pieces)
        for start in range(0, len(order), CHUNK):
            index = order[start:start + CHUNK]
            chunk = [pieces[i] for i in index]
            width = ue.block_width(chunk, opt)
            texts = decode_chunk(model, converter, opt, device, chunk, width)
            for i, text in zip(index, texts, strict=True):
                lines[i] = text
        return lines
    raise ValueError(f"unknown padding mode: {padding}")


def score(reference, lines):
    result = block_cer(reference, lines)
    return {
        "cer": result["cer"],
        "len_ratio": result["len_ratio"],
        "ref_lines": sum(1 for line in reference.split("\n") if line.strip()),
        "hyp_lines": len(lines),
        "decoded_lines": sum(1 for line in lines if line.strip()),
    }


def load_uids(path):
    """Accept a bare JSON list or a {"uids": [...]} object (as stratified-60.json is)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data["uids"]
    return list(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description="UTRNet block CER under layout/padding variants")
    ap.add_argument("--references", type=Path,
                    default=Path("data/eval/unb-829/references.jsonl"))
    ap.add_argument("--uids", type=Path, default=None,
                    help="JSON list of uids to probe; otherwise the first --limit rows")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("logs/utrnet-seg-probe.json"))
    args = ap.parse_args(argv)

    started = time.time()
    device = torch.device(args.device)
    model, converter, opt = ue.load_model(device)

    root = args.references.parent
    rows = [json.loads(line) for line in
            args.references.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.uids is not None:
        wanted = set(load_uids(args.uids))
        rows = [r for r in rows if r["uid"] in wanted]
    rows = rows[: args.limit]
    print(f"blocks: {len(rows)} from {root} variants: {len(VARIANTS)} device: {device}",
          flush=True)

    records = []
    for row in rows:
        with Image.open(root / row["image"]) as handle:
            page = handle.convert("RGB")
        piece_cache = {}
        for name, spec in VARIANTS.items():
            key = json.dumps(spec["layout"], sort_keys=True)
            if key not in piece_cache:
                piece_cache[key] = pieces_for(page, spec["layout"])
            lines = decode_block(model, converter, opt, device,
                                 piece_cache[key], spec["padding"])
            scored = score(row["reference"], lines)
            records.append({"uid": row["uid"], "variant": name, **scored})
            print(f"{row['uid']} {name:<14} cer {100 * scored['cer']:6.2f}%  "
                  f"len_ratio {scored['len_ratio']:.3f}  ref {scored['ref_lines']:3d}  "
                  f"hyp {scored['hyp_lines']:3d}  decoded {scored['decoded_lines']:3d}",
                  flush=True)

    summary = {}
    for name in VARIANTS:
        rs = [r for r in records if r["variant"] == name]
        n = max(1, len(rs))
        summary[name] = {
            "blocks": len(rs),
            "macro_cer": round(sum(r["cer"] for r in rs) / n, 4),
            "mean_len_ratio": round(sum(r["len_ratio"] for r in rs) / n, 3),
            "sum_hyp_lines": sum(r["hyp_lines"] for r in rs),
        }
        print(f"SUMMARY {name:<14} macro CER {100 * summary[name]['macro_cer']:6.2f}%  "
              f"mean len_ratio {summary[name]['mean_len_ratio']:.3f}  "
              f"sum hyp_lines {summary[name]['sum_hyp_lines']}", flush=True)

    wall = round(time.time() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"records": records, "summary": summary,
                                    "blocks": [r["uid"] for r in rows],
                                    "wall_s": wall}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"wall {wall}s written {args.out}", flush=True)
    return records, summary


if __name__ == "__main__":
    main()
