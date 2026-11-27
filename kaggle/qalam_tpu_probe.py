# %% [markdown]
# # Can this account still run TPU kernels?
#
# GPU quota for this week is exhausted but TPU quota may be untouched, and a TPU
# would free the GPU budget entirely for the 9.3 h specialist run. Before porting
# anything, this probe answers three questions cheaply:
#   1. does a TPU kernel actually allocate on this account (quota, not just config),
#   2. which runtime is present (torch_xla? JAX? neither),
#   3. does a minimal PyTorch/XLA training step execute end to end.
#
# No project code is imported: this is a capability check only.

# %%
import importlib
import json
import os
import platform
import subprocess
import sys
import time

report: dict = {"platform": platform.platform(), "python": sys.version.split()[0]}

print("== environment")
for name in ("torch", "torch_xla", "jax", "jaxlib", "transformers"):
    try:
        module = importlib.import_module(name)
        report[name] = getattr(module, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        report[name] = f"MISSING ({type(exc).__name__})"
    print(f"  {name:12s} {report[name]}")

try:
    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                            timeout=20)
    report["nvidia_smi"] = (result.stdout or result.stderr).strip()[:120]
except Exception as exc:  # noqa: BLE001
    report["nvidia_smi"] = f"{type(exc).__name__}"

# %%
# ---- does XLA see an accelerator? -------------------------------------
xla_ok = False
try:
    import torch
    import torch_xla
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()
    report["xla_device"] = str(device)
    print(f"== xla device: {device}")

    # one real training step, tiny, on the TPU
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(32, 64, device=device)
    y = torch.randint(0, 10, (32,), device=device)
    losses = []
    for step in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        xm.optimizer_step(optimizer)
        xm.mark_step()
        losses.append(float(loss))
    report["xla_train"] = {"first": round(losses[0], 4), "last": round(losses[-1], 4),
                           "falling": losses[-1] < losses[0]}
    print(f"== xla train: loss {losses[0]:.4f} -> {losses[-1]:.4f} "
          f"(falling={losses[-1] < losses[0]})")
    xla_ok = True
except Exception as exc:  # noqa: BLE001
    report["xla_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    print(f"== xla unavailable: {report['xla_error']}")

# %%
report["torch_xla_works"] = xla_ok
open("/kaggle/working/tpu-report.json", "w").write(json.dumps(report, indent=2))
print("== VERDICT:", "TPU USABLE" if xla_ok else "TPU NOT USABLE for torch_xla")
print("TPU PROBE COMPLETE")
