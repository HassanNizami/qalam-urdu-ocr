# Quickstart

Get Urdu text out of a newspaper image, or score the UNB benchmark, in a few steps.
Python 3.10 or newer is required.

> **Licence warning.** The UTRNet-based research checkpoint is **CC BY-NC-SA 4.0**. It is for
> research and non-commercial use only, and it must keep the same terms if you redistribute it.
> Do not use it commercially. See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).

## 1. Install

From the repo root:

```bash
pip install -e .
pip install -e ".[mcp]"      # the MCP server needs mcp>=1.2
```

The UTRNet backend also needs PyTorch, which is not in the core dependencies. Install a build for
your platform (CUDA for a T4, or CPU).

## 2. Run the MCP server against a checkpoint

This repo does not ship the UTRNet code or the checkpoint. Get the UTRNet repository and the
fine-tuned checkpoint yourself (see the Hugging Face link in [README.md](README.md)). Then:

```bash
export QALAM_UTRNET_REPO=/path/to/UTRNet-repo
export QALAM_UTRNET_CKPT=/path/to/utrnet-ft-step1000.pt
qalam-urdu-ocr                       # stdio transport (default)
```

Use `qalam-urdu-ocr --transport streamable-http --port 8000` for HTTP. To check the server without
a model, run `qalam-urdu-ocr --echo-backend`.

### Model names

The `model` argument of the OCR tools (for example `urdu_ocr_image`) accepts:

| name | what it is for | status |
| --- | --- | --- |
| `newsprint` (default) | Scanned newspaper pages, research UTRNet checkpoint (`QALAM_UTRNET_CKPT` + `QALAM_UTRNET_REPO`). | Works. Research checkpoint, CC BY-NC-SA 4.0. |
| `docs` | Clean documents and renders. Set `QALAM_MODEL_DOCS` to the owned HRNet+BiLSTM+CTC checkpoint. | Works when configured. |
| `print` | Printed book/scan line crops (`QALAM_MODEL_PRINT`). | Owned specialist, uncertified. |
| `handwriting` | Urdu handwriting line crops (`QALAM_MODEL_HANDWRITING`). | Owned specialist, uncertified. |
| `newspaper` | Newspaper line crops (`QALAM_MODEL_NEWSPAPER`). | Owned specialist, uncertified. |
| `auto` | Heuristic image router: newspaper pages -> `newsprint`/`newspaper`, clean documents -> `docs`/`print`, wide sparse strips -> `handwriting`/`docs`; falls back to an installed model. | Works; returns `routed_by=router|fallback`. |

`urdu_models` lists every registered model with its purpose, licence, env var,
resolved path and whether it is installed. Set `QALAM_MODELS_DIR` to a directory
holding the standard filenames (`qalam-os-docs.pt`, `qalam-1-print-v5-replay-70m.pt`,
`qalam-2-handwriting-v2-70m.pt`, `qalam-3-newspaper-70m.pt`) to configure the owned
models in one variable; per-model `QALAM_MODEL_*` variables override it. The owned
models (`docs`, `print`, `handwriting`, `newspaper`) use adaptive line width up to
`QALAM_OWNED_MAXW` (default 800) with minimum width `QALAM_OWNED_IMGW` (default 160)
and read checkpoint `img_h`/`img_w` metadata when present.

## 3. Minimal Python client

The client starts the server over stdio and calls `urdu_ocr_image`. Install the `mcp` extra first.

```python
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def ocr(image_path: str) -> str:
    params = StdioServerParameters(
        command="qalam-urdu-ocr",
        args=[],
        env={**os.environ},  # passes QALAM_UTRNET_REPO and QALAM_UTRNET_CKPT through
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "urdu_ocr_image", {"image_source": image_path})
            data = result.structured_content
            if not data["ok"]:
                raise RuntimeError(data.get("error") or "OCR failed")
            return data["text"]


if __name__ == "__main__":
    print(asyncio.run(ocr(sys.argv[1])))
```

Run it with the venv active (the client launches `qalam-urdu-ocr` by name):
`python client.py page.png`. The response also carries `confidence`, `abstained`, and
`blocks`. Pass `abstain_threshold` to flag low-confidence pages for human review.

## 4. Score the UNB benchmark from the CLI

`kaggle/utrnet_eval.py` decodes the 829 UNB blocks and writes CER and WER. The benchmark data is
not redistributed. Place it under `data/eval/unb-829/` (see [CREDITS.md](CREDITS.md)). Run from the
repo root:

```bash
export QALAM_UTRNET_REPO=/path/to/UTRNet-repo
export QALAM_UTRNET_CKPT=/path/to/utrnet-ft-step1000.pt
export PYTHONPATH=src

# Smoke test on 10 blocks
python kaggle/utrnet_eval.py \
  --references data/eval/unb-829/references.jsonl \
  --limit 10 --batch 16 --device cpu \
  --beam-config data/lm/beam_params.json \
  --journal logs/smoke-journal.jsonl --out logs/smoke.json

# Full 829-block run on a GPU
python kaggle/utrnet_eval.py \
  --references data/eval/unb-829/references.jsonl \
  --limit 829 --batch 16 --device cuda \
  --beam-config data/lm/beam_params.json \
  --journal logs/utrnet-journal829.jsonl --out logs/utrnet-829.json
```

The run journals each block, so an interrupted run resumes on the next invocation. Omit
`--beam-config` for greedy decoding. Results and their meaning are in [docs/RESULTS.md](docs/RESULTS.md).
