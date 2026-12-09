"""Small helpers for the Kaggle notebooks: isolated virtualenvs and live subprocess logs.

vLLM and Unsloth pin different torch versions, so each lives in its own venv
(/tmp/venv_vllm, /tmp/venv_unsloth). Notebooks only orchestrate; heavy work runs in
subprocesses, which also frees the GPU memory when each step ends.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle").exists()
LOCAL_TEST = os.environ.get("HW4_LOCAL_TEST") == "1" or not ON_KAGGLE
if LOCAL_TEST:
    os.environ.setdefault("LLM_BACKEND", "dummy")  # CPU test of the whole pipeline with a fake model

PACKAGES = {
    "vllm": os.environ.get("VLLM_SPEC", "vllm") + " accelerate pandas",
    "unsloth": os.environ.get("UNSLOTH_SPEC", "unsloth") + " torchvision pandas",
}


def run(cmd: str, env: dict | None = None, check: bool = True):
    """Run a shell command and stream its output into the notebook."""
    e = dict(os.environ)
    if env:
        e.update({k: str(v) for k, v in env.items()})
    print("$", cmd, flush=True)
    t = time.time()
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e,
                         bufsize=1)
    last_bar = 0.0
    for line in p.stdout:
        # progress bars redraw many times: show at most one bar line per minute
        if "%|" in line or "it/s]" in line or "s/it]" in line:
            if time.time() - last_bar < 60 and "100%" not in line:
                continue
            last_bar = time.time()
        print(line, end="", flush=True)
    p.wait()
    print(f"[exit {p.returncode}, {time.time() - t:.0f}s]", flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}")
    return None if check else p.returncode


def venv_python(name: str) -> str:
    if LOCAL_TEST:
        return sys.executable
    return f"/tmp/venv_{name}/bin/python"


def setup_venv(name: str):
    if LOCAL_TEST:
        print(f"[local test] skip venv {name}")
        return
    py = venv_python(name)
    if not Path(py).exists():
        run("pip install -q uv")
        run(f"uv venv -q --python {sys.executable} /tmp/venv_{name}")
        run(f"uv pip install -q --python {py} {PACKAGES[name]}")
    run(f'{py} -c "import torch; print(\'torch\', torch.__version__, \'| cuda:\', torch.cuda.is_available(), torch.cuda.device_count())"')
