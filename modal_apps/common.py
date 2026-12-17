"""Shared Modal pieces: images, volumes, environment capture, result writing."""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent

# Target hardware for every headline number in this repo.
GPU = "RTX-PRO-6000"

hf_cache = modal.Volume.from_name("angles-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("angles-data", create_if_missing=True)
HF_HOME = "/hf"
DATA = "/data"
VOLUMES = {HF_HOME: hf_cache, DATA: data_vol}
hf_secret = modal.Secret.from_name("huggingface")

# Blackwell sm_120 needs CUDA >= 12.8; torch wheels from PyPI ship a matching runtime.
base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch", "torchvision",
        "diffusers @ git+https://github.com/huggingface/diffusers",
        "transformers", "accelerate", "peft", "safetensors", "sentencepiece",
        "huggingface_hub[hf_transfer]", "pillow", "numpy", "lpips", "cache-dit",
    )
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
)


# CUDA devel image with SageAttention 2 (+3) built from source for sm_120, plus the pipeline stack.
SAGE_COMMIT_NOTE = "thu-ml/SageAttention main @ build time (setup.py patched to C++20 for torch 2.15 headers)"
sage = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "numpy", "packaging", "wheel", "setuptools", "ninja", "triton")
    .env({"TORCH_CUDA_ARCH_LIST": "12.0", "CC": "gcc", "CXX": "g++", "MAX_JOBS": "16", "EXT_PARALLEL": "4",
          "NVCC_APPEND_FLAGS": "--threads 4"})
    .run_commands(
        "git clone --depth 1 https://github.com/thu-ml/SageAttention /opt/sage",
        "cd /opt/sage && sed -i s/c++17/c++20/g setup.py && pip install --no-build-isolation .",
        "cd /opt/sage/sageattention3_blackwell && (pip install --no-build-isolation . || echo SAGE3_BUILD_FAILED)",
        gpu=GPU,
    )
    .pip_install(
        "diffusers @ git+https://github.com/huggingface/diffusers",
        "transformers", "accelerate", "peft", "safetensors", "sentencepiece",
        "huggingface_hub[hf_transfer]", "pillow", "lpips", "cache-dit",
    )
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1",
          # BF16 + FP8 weight copies (~60 GB) leave little headroom: avoid allocator OOM-retry stalls
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)


def with_repo(img: modal.Image) -> modal.Image:
    """Mount the repo's Python sources (must be the last image step)."""
    return (img.add_local_dir(REPO / "engine", "/root/repo/engine")
            .add_local_dir(REPO / "bench", "/root/repo/bench")
            .add_local_file(Path(__file__).resolve(), "/root/common.py"))


def remote_env() -> dict:
    """Runs inside the container: GPU, driver, CUDA, library versions."""
    env: dict = {"captured_at_utc": _dt.datetime.utcnow().isoformat() + "Z"}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        env["nvidia_smi"] = q
        env["gpu_name"] = q.split(",")[0].strip() if q else None
    except Exception as e:  # noqa: BLE001
        env["nvidia_smi_error"] = repr(e)
    for mod in ("torch", "diffusers", "transformers", "triton", "peft"):
        try:
            m = __import__(mod)
            env[f"{mod}_version"] = getattr(m, "__version__", None)
            if mod == "torch":
                env["torch_cuda"] = m.version.cuda
                env["device_capability"] = m.cuda.get_device_capability() if m.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            pass
    return env


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def write_result(name: str, payload: dict) -> Path:
    out = REPO / "results" / f"{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=str))
    return out


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t0
