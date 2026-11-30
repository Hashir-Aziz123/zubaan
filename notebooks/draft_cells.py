# ruff: noqa: E501
"""Cell code shared by the stage 5 notebooks from 19 on (drafter training and evaluation).

Only what is new lives here; cells proven in earlier notebooks are imported from their generators.
"""

# Notebook 18 found the T4 held at 300 to 400 MHz by its software power cap during plain vLLM
# decoding (docs/decisions.md). This cell records, in seconds and without a model, whether the
# Kaggle machine allows raising the power limit or locking the SM clock. It resets every change
# before it returns, so the rest of the notebook runs on the GPU as Kaggle set it.
GPU_PROBE = """
import json
from pathlib import Path

import torch

from zubaan.draft.speed import probe_gpu_limits

probes = [probe_gpu_limits(gpu=g, lock_mhz=585) for g in range(torch.cuda.device_count())]
Path("/kaggle/working/gpu_probe.json").write_text(json.dumps(probes, indent=1), encoding="utf-8")
for p in probes:
    print(f"GPU {p['gpu']}: limits {p['before']}")
    print(f"  allowed: {p['allowed']}")
    for step in ("power_limit", "clock_lock"):
        if step in p:
            print(f"  {step}: {json.dumps(p[step])[:300]}")
"""
