"""Competitor: SGLang Diffusion (`sglang serve`, native multimodal_gen backend) serving Qwen-Image-Edit-2511 + the
fal Multiple Angles LoRA on one RTX PRO 6000, per docs/BENCH_PROTOCOL.md.

The server runs in the GPU container; the client (same container) posts each request to the OpenAI-compatible
`/v1/images/edits` endpoint on localhost and times it end to end (PNG in -> decoded PIL image out).

  modal run modal_apps/comp_sglang.py::probe --cmd "sglang serve --model-type diffusion --help"   # CPU
  modal run modal_apps/comp_sglang.py::main --preset fal --variant stock --set smoke
  modal run modal_apps/comp_sglang.py::main --preset fal --variant best --set std \
      --flags "--enable-torch-compile --attention-backend fa"
  modal run modal_apps/baseline.py::gate --ref fal_std --cand sglang_fal_stock_std
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402

SGLANG_VERSION = "1.0.0"   # latest PyPI release at time of writing (torch 2.14.1 / CUDA 13 wheels)
PORT = 30000

app = modal.App("angles-comp-sglang")
image = with_repo(
    # CUDA devel base: sglang imports deep_gemm, which asserts a CUDA_HOME (nvcc) at import time on sm_120.
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg", "curl", "build-essential")
    .pip_install(f"sglang[diffusion]=={SGLANG_VERSION}", "requests", "pillow", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "CUDA_HOME": "/usr/local/cuda"})
)

SETS = {"mini": (1, 2), "smoke": (2, 3), "std": (6, 4), "x72": (6, 12)}   # mini: config search only


@app.function(image=image, volumes=VOLUMES, timeout=900, cpu=2, memory=8192)
def explore(cmd: str = "") -> str:
    import subprocess
    cmd = cmd or "pip list 2>/dev/null | grep -iE '^(torch|sglang|diffusers|cache.dit|flashinfer) '"
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (r.stdout + r.stderr)[-60000:]


def _gpu_mem_poller(stop, peak: dict):
    import subprocess
    import time
    while not stop.is_set():
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
            peak["mib"] = max(peak.get("mib", 0), int(q.splitlines()[0]))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=2 * 3600)
def bench(preset: str, variant: str, set_name: str, flags: str = "", env: str = "", merge_mode: str = "",
          extra_form: str = "", out_tag: str = "", raw_lora: bool = False) -> dict:
    sys.path.insert(0, "/root/repo")
    import base64
    import io
    import json
    import os
    import shlex
    import subprocess
    import threading
    import time

    import requests
    from huggingface_hub import hf_hub_download
    from PIL import Image

    from bench.inputs import SUBJECTS
    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt

    p = ref.PRESETS[preset]
    n_inputs, n_poses = SETS[set_name]
    out: dict = {"env": remote_env(), "system": "sglang", "preset": preset, "variant": variant, "set": set_name,
                 "raw_lora": raw_lora}
    out["env"]["sglang_version"] = subprocess.run(["pip", "show", "sglang"], capture_output=True,
                                                  text=True).stdout.split("Version:")[1].split()[0]
    for mod in ("cache_dit", "flashinfer"):
        try:
            out["env"][f"{mod}_version"] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass

    def strip_prefix(path: str, tag: str) -> str:
        # sglang 1.0.0 maps LoRA keys against DiT names like `transformer_blocks.0.attn.to_q`; diffusers-format
        # LoRAs (fal's, saved with `transformer.` prefixes) otherwise match 0 layers with only a warning.
        # Rewriting the key prefix is a pure rename; the tensors are unchanged.
        from safetensors.torch import load_file, save_file
        sd = load_file(path)
        keys = list(sd)
        out["lora_keys_" + tag] = {"n": len(keys), "sample": keys[:3]}
        if not any(k.startswith("transformer.") for k in keys):
            return path
        dst = f"/tmp/{tag}_lora.safetensors"
        save_file({k.removeprefix("transformer."): v.contiguous() for k, v in sd.items()}, dst)
        return dst

    angles = hf_hub_download(ref.LORA_ID, ref.LORA_FILE, revision=ref.LORA_REV)
    lightning = (hf_hub_download(ref.LIGHTNING_ID, "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
                 if p.lightning else None)
    if not raw_lora:
        angles = strip_prefix(angles, "angles")
        lightning = strip_prefix(lightning, "lightning") if lightning else None

    cmd = ["sglang", "serve", "--model-type", "diffusion", "--model-path", ref.BASE_ID, "--port", str(PORT), "--host", "127.0.0.1",
           "--output-path", "", "--input-save-path", "", "--log-level", "info"]
    cmd += shlex.split(flags)
    senv = dict(os.environ)
    for kv in filter(None, env.split(",")):
        k, v = kv.split("=", 1)
        senv[k] = v
    out["server_cmd"] = shlex.join(cmd)
    out["server_env"] = env
    print("server:", out["server_cmd"], "| env:", env)

    log_path = "/tmp/server.log"
    logf = open(log_path, "w")
    stop, peak = threading.Event(), {}
    threading.Thread(target=_gpu_mem_poller, args=(stop, peak), daemon=True).start()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=senv)
    base_url = f"http://127.0.0.1:{PORT}"

    def tail(n=80):
        logf.flush()
        return "".join(open(log_path, errors="replace").readlines()[-n:])

    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited rc={proc.returncode}\n{tail(150)}")
            try:
                if requests.get(f"{base_url}/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if time.perf_counter() - t0 > 3000:
                raise RuntimeError(f"server not ready after 3000 s\n{tail(150)}")
            time.sleep(3)
        out["server_ready_s"] = round(time.perf_counter() - t0, 1)
        print(f"server ready in {out['server_ready_s']} s")

        # LoRA(s): one /v1/set_lora call with every adapter at strength 1.0 (sglang's multi-LoRA path).
        names, paths = ["angles"], [angles]
        if lightning:
            names.append("lightning")
            paths.append(lightning)
        body = {"lora_nickname": names, "lora_path": paths, "strength": [p.lora_scale] + [1.0] * (len(names) - 1),
                "target": ["all"] * len(names)}
        if merge_mode:
            body["merge_mode"] = merge_mode
        t1 = time.perf_counter()
        r = requests.post(f"{base_url}/v1/set_lora", json=body, timeout=1800)
        out["set_lora"] = {"status": r.status_code, "resp": r.text[:500], "s": round(time.perf_counter() - t1, 1),
                           "body": body}
        print("set_lora:", out["set_lora"])
        if r.status_code != 200:
            raise RuntimeError(f"set_lora failed: {r.text}\n{tail()}")
        time.sleep(1)
        applied = [ln.strip()[-300:] for ln in tail(400).splitlines() if "applied to" in ln and "layers" in ln]
        out["lora_applied_log"] = applied
        print("lora applied:", applied)
        if any(" applied to 0 layers" in a for a in applied) and not raw_lora:
            raise RuntimeError(f"a LoRA matched 0 layers: {applied}")
        try:
            out["list_loras"] = requests.get(f"{base_url}/v1/list_loras", timeout=30).json()
        except Exception as e:  # noqa: BLE001
            out["list_loras"] = repr(e)

        def gen(img_png: bytes, prompt: str, seed: int):
            form = {"prompt": prompt, "negative_prompt": " ", "true_cfg_scale": str(p.true_cfg),
                    "guidance_scale": str(p.true_cfg), "num_inference_steps": str(p.steps), "seed": str(seed),
                    "size": "1024x1024", "n": "1", "response_format": "b64_json", "output_format": "png",
                    "generator_device": "cuda"}
            form.update(json.loads(extra_form) if extra_form else {})
            ts = time.perf_counter()
            resp = requests.post(f"{base_url}/v1/images/edits", data=form,
                                 files={"image": ("input.png", img_png, "image/png")}, timeout=1800)
            if resp.status_code != 200:
                raise RuntimeError(f"edit failed {resp.status_code}: {resp.text[:2000]}\n{tail()}")
            im = Image.open(io.BytesIO(base64.b64decode(resp.json()["data"][0]["b64_json"]))).convert("RGB")
            return im, round(time.perf_counter() - ts, 3)

        subj = [s for s, _ in SUBJECTS[:n_inputs]]
        pngs = {}
        for s in subj:   # the request carries the PNG bytes; encoding is outside the timed region (like ref)
            buf = io.BytesIO()
            Image.open(f"{DATA}/inputs/{s}.png").convert("RGB").save(buf, format="PNG")
            pngs[s] = buf.getvalue()

        out["warmup"] = []
        for i in range(3):
            _, w = gen(pngs[subj[0]], pose_prompt(*BENCH_POSES[0]), seed=0)
            out["warmup"].append(w)
            print(f"warmup {i}: {w:.2f}s")
        out["warmup_s"] = round(out["server_ready_s"] + out["set_lora"]["s"] + sum(out["warmup"]), 1)

        odir = f"{DATA}/out/sglang_{preset}_{out_tag or variant}_{set_name}"
        os.makedirs(odir, exist_ok=True)
        runs = []
        for s in subj:
            for k, pose in enumerate(BENCH_POSES[:n_poses]):
                prompt = pose_prompt(*pose)
                im, wall = gen(pngs[s], prompt, seed=k)
                im.save(f"{odir}/{s}_{k:02d}.png")
                runs.append({"subject": s, "pose": pose, "prompt": prompt, "seed": k, "wall_s": wall,
                             "size": list(im.size)})
                print(f"{s} {prompt}: {wall:.2f}s")
        VOLUMES[DATA].commit()
    finally:
        stop.set()
        log = tail(100000)
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    keys = ("attention", "backend", "lora", "LoRA", "compile", "scheduler", "Scheduler", "cache", "Cache",
            "warmup", "performance", "mode", "WARNING", "Error", "error", "shift", "(with warmup excluded)")
    out["server_log_highlights"] = [ln.rstrip()[:400] for ln in log.splitlines()
                                    if any(k in ln for k in keys)][-150:]
    out["runs"] = runs
    walls = sorted(r["wall_s"] for r in runs)
    out["median_wall_s"] = walls[len(walls) // 2]
    out["p90_wall_s"] = walls[min(len(walls) - 1, int(round(0.9 * (len(walls) - 1))))]
    out["peak_gpu_mem_used_gb_nvidia_smi"] = round(peak.get("mib", 0) / 1024, 2)
    out["out_dir"] = odir
    out["preset_cfg"] = {"steps": p.steps, "true_cfg": p.true_cfg, "lora_scale": p.lora_scale,
                         "lightning": p.lightning, "negative_prompt": " ", "size": "1024x1024"}
    return out


@app.local_entrypoint()
def probe(cmd: str = ""):
    with Timer() as t:
        print(explore.remote(cmd))


@app.local_entrypoint()
def main(preset: str = "fal", variant: str = "stock", set: str = "smoke", flags: str = "", env: str = "",
         merge_mode: str = "", extra_form: str = "", out_tag: str = "", raw_lora: bool = False):
    with Timer() as t:
        r = bench.remote(preset, variant, set, flags, env, merge_mode, extra_form, out_tag, raw_lora)
    r["git"] = git_state()
    r["wall_clock_container_s"] = round(t.s, 1)
    for ln in r.get("server_log_highlights", [])[-40:]:
        print("  |", ln)
    print("warmup:", r["warmup"], "server_ready_s:", r["server_ready_s"])
    print("median:", r["median_wall_s"], "p90:", r["p90_wall_s"], "peak GB:", r["peak_gpu_mem_used_gb_nvidia_smi"])
    print(write_result(f"sglang_{preset}_{out_tag or variant}_RTXPRO6000_{set}", r))
