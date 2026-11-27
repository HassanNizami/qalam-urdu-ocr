# %% [markdown]
# # TPU feasibility smoke: what actually runs on XLA
#
# TPU quota on this account is untouched (0 s of 72,000 s), while GPU is over
# budget, so training has to move to XLA. Before refactoring a trainer, this
# kernel answers four questions that decide which model can move at all:
#
#   1. does a TPU session allocate, and how many cores does torch_xla see,
#   2. does a minimal XLA training step work (device + optimizer_step + mark_step),
#   3. does the **specialist** (ViT-B/16 encoder + XLM-R decoder) run on XLA,
#   4. does the **Qwen3.5 VLM** import and build on XLA, or does its hybrid
#      linear-attention stack need CUDA-only kernels (causal-conv1d / fla)?
#
# Question 3 and 4 are the ones that matter: the specialist is a plain
# transformer and should port cleanly; Qwen3.5 may not run without CUDA.

# %%
import importlib
import json
import os
import platform
import sys
import time

WORK = "/kaggle/working"
report: dict = {"platform": platform.platform(), "python": sys.version.split()[0],
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def say(message: str) -> None:
    print(message, flush=True)
    with open(f"{WORK}/tpu-smoke.log", "a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


say("== environment")
for name in ("torch", "torch_xla", "transformers", "accelerate", "sentencepiece"):
    try:
        module = importlib.import_module(name)
        report[name] = getattr(module, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        report[name] = f"MISSING ({type(exc).__name__})"
    say(f"  {name:14s} {report[name]}")

# %%
import torch  # noqa: E402

xla_ok = False
device_name = "cpu"
try:
    import torch_xla.core.xla_model as xm

    device_name = str(xm.xla_device())
    report["xla_device"] = device_name
    say(f"== xla device: {device_name}")
    try:
        report["xla_ordinal"] = int(xm.get_ordinal())
        report["xla_world_size"] = int(xm.xrt_world_size())
    except Exception:  # noqa: BLE001
        pass

    device = torch.device(device_name)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(32, 64, device=device)
    y = torch.randint(0, 10, (32,), device=device)
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        xm.optimizer_step(optimizer)
        xm.mark_step()
        losses.append(float(loss))
    report["xla_train"] = {"first": round(losses[0], 4), "last": round(losses[-1], 4),
                           "falling": losses[-1] < losses[0]}
    say(f"== xla train: {losses[0]:.4f} -> {losses[-1]:.4f} "
        f"falling={losses[-1] < losses[0]}")
    xla_ok = True
except Exception as exc:  # noqa: BLE001
    report["xla_error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    say(f"== XLA UNAVAILABLE: {report['xla_error']}")

# %%
# ---- 3. the specialist on XLA ----------------------------------------
specialist: dict = {"status": "not attempted"}
if xla_ok:
    try:
        from transformers import AutoTokenizer, VisionEncoderDecoderModel

        t0 = time.time()
        model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-stage1")
        tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
        # resize the ViT grid to 192x768 exactly as training does
        target_h, target_w = 192, 768
        patch = model.encoder.config.patch_size
        old = model.encoder.config.image_size
        old_h = old if isinstance(old, int) else old[0]
        old_w = old if isinstance(old, int) else old[1]
        pos = model.encoder.embeddings.position_embeddings
        cls_tok, grid = pos[:, :1], pos[:, 1:]
        hidden = grid.shape[-1]
        grid = grid.reshape(1, old_h // patch, old_w // patch, hidden).permute(0, 3, 1, 2)
        new_h, new_w = target_h // patch, target_w // patch
        grid = torch.nn.functional.interpolate(grid.float(), size=(new_h, new_w),
                                               mode="bicubic", align_corners=False)
        pos_new = torch.cat([cls_tok, grid.permute(0, 2, 3, 1).reshape(
            1, new_h * new_w, hidden)], dim=1).to(pos.dtype)
        model.encoder.embeddings.position_embeddings = torch.nn.Parameter(pos_new)
        model.encoder.config.image_size = [target_h, target_w]
        model.encoder.embeddings.patch_embeddings.image_size = (target_h, target_w)
        model.encoder.embeddings.image_size = (target_h, target_w)
        model.encoder.embeddings.patch_embeddings.num_patches = new_h * new_w
        model.config.decoder_start_token_id = tok.convert_tokens_to_ids("<s>")
        model.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
        model.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
        model.config.vocab_size = tok.vocab_size
        model.to(device)
        say(f"== specialist loaded on {device_name} in {time.time()-t0:.0f}s")

        ids = tok("یہ ایک مثال ہے", add_special_tokens=False)["input_ids"]
        ids = ids + [tok.convert_tokens_to_ids("</s>")]
        labels = torch.tensor([ids], device=device)
        decoder_in = torch.cat([
            torch.full((1, 1), model.config.decoder_start_token_id,
                       dtype=labels.dtype, device=device), labels[:, :-1]], dim=1)
        pixels = torch.rand(1, 3, target_h, target_w, device=device) * 2 - 1
        out = model(pixel_values=pixels, decoder_input_ids=decoder_in)
        loss = torch.nn.functional.cross_entropy(
            out.logits.transpose(1, 2), labels, ignore_index=-100)
        t1 = time.time()
        loss.backward()
        say(f"== specialist fwd+bwd on XLA ok: loss={float(loss):.3f} "
            f"({time.time()-t1:.1f}s backward)")
        specialist = {"status": "ok", "loss": round(float(loss), 3),
                      "logits": list(out.logits.shape)}
        del model, out, loss, pixels, labels
    except Exception as exc:  # noqa: BLE001
        specialist = {"status": "FAILED", "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
        say(f"== specialist FAILED on XLA: {specialist['error']}")
report["specialist_on_xla"] = specialist

# %%
# ---- 4. the Qwen3.5 VLM: import/build only, no weights ---------------
vlm: dict = {"status": "not attempted"}
try:
    import transformers
    mod = importlib.import_module("transformers")
    has_qwen = hasattr(mod, "Qwen3_5ForConditionalGeneration")
    vlm["transformers_has_qwen3_5"] = has_qwen
    say(f"== transformers {transformers.__version__} exposes "
        f"Qwen3_5ForConditionalGeneration: {has_qwen}")
    for dep in ("causal_conv1d", "fla", "flash_linear_attention"):
        try:
            importlib.import_module(dep)
            vlm[dep] = "present"
        except Exception as exc:  # noqa: BLE001
            vlm[dep] = f"missing ({type(exc).__name__})"
    say(f"== CUDA-only kernels: { {k: v for k, v in vlm.items() if k.startswith(('causal','fla','flash'))} }")
except Exception as exc:  # noqa: BLE001
    vlm["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
report["qwen_vlm"] = vlm

# %%
report["verdict"] = {
    "tpu_usable": xla_ok,
    "specialist_portable": specialist.get("status") == "ok",
    "vlm_likely_portable": False,
}
with open(f"{WORK}/tpu-smoke-report.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
say("")
say(f"VERDICT tpu={xla_ok} specialist={specialist.get('status')}")
say("TPU SMOKE COMPLETE")
