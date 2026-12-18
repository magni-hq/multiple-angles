"""Competitor: vLLM-Omni serving Qwen-Image-Edit-2511 + fal Multiple-Angles LoRA (docs/BENCH_PROTOCOL.md).

vLLM-Omni's PEFT LoRA backend wants an adapter *directory* (adapter_config.json + adapter_model.safetensors) whose
module names match its fused layers (``to_out`` not ``to_out.0``); ``prep_adapters`` converts fal's single-file
diffusers LoRA (r=16, alpha=16) into that layout on /data/vllm_omni/lora/. For lightning4 the angles and lightx2v
LoRAs are concatenated along the rank dim into one adapter (exactly B1A1 + B2A2), and the Lightning scheduler config
of engine/ref.py is supplied through a model dir (container-local) whose other components symlink the HF snapshot.
vLLM-Omni's own "merged" LoRA mode OOMs at init on 96 GB (fp32 dense bank), so the fast rows use a transformer
fused offline with diffusers exactly like engine/ref.py (``fuse_main``), saved to /data/fused/<name>/transformer.

  modal run modal_apps/comp_vllm_omni.py::probe_main                  # versions, API surface, LoRA keys (CPU)
  modal run modal_apps/comp_vllm_omni.py::main --variant stock --preset fal --tag smoke --n-inputs 2 --n-poses 3
  modal run modal_apps/comp_vllm_omni.py::main --variant stock --preset fal --tag std  --n-inputs 6 --n-poses 4
Variants: see VARIANTS below.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, HF_HOME, VOLUMES, Timer, git_state, hf_secret, remote_env, write_result  # noqa: E402

VLLM_VERSION = "0.34.0"
OMNI_VERSION = "0.34.0"

app = modal.App("angles-comp-vllm-omni")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(f"vllm=={VLLM_VERSION}", f"vllm-omni=={OMNI_VERSION}", "huggingface_hub[hf_transfer]", "pillow",
                 "numpy", "peft")
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
)
REPO = Path(__file__).resolve().parent.parent
# vllm-omni[fa4] extra: CuTe FlashAttention-4, the only FLASH_ATTN path vLLM-Omni accepts on Blackwell.
image_fa4 = image.pip_install("flash-attn-4[cu13]==4.0.0b18")


def _with_repo(img: modal.Image) -> modal.Image:
    return (img.add_local_dir(REPO / "engine", "/root/repo/engine")
            .add_local_dir(REPO / "bench", "/root/repo/bench")
            .add_local_file(Path(__file__).resolve().parent / "common.py", "/root/common.py"))


image, image_fa4 = _with_repo(image), _with_repo(image_fa4)


# Omni(...) kwargs / env / LoRA mode per variant. "runtime" = per-request LoRARequest (vLLM-Omni default),
# "merged" = --lora-application merged (adapter folded into the dense weights once at startup).
VARIANTS: dict[str, dict] = {
    "stock": {"lora": "runtime", "omni": {}, "env": {}},
    "eager": {"lora": "runtime", "omni": {"enforce_eager": True}, "env": {}},
    "merged": {"lora": "merged", "omni": {}, "env": {}},
    "merged_cudnn": {"lora": "merged", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "CUDNN_ATTN"}},
    "merged_fa": {"lora": "merged", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "FLASH_ATTN"}},
    "merged_sdpa": {"lora": "merged", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA"}},
    "merged_cfgbatch": {"lora": "merged", "omni": {"enable_cfg_batching": True}, "env": {}},
    "merged_full": {"lora": "merged", "omni": {"diffusion_compile_granularity": "full"}, "env": {}},
    "merged_graph": {"lora": "merged", "omni": {"diffusion_use_graph": True}, "env": {}},
    # LoRA fused offline with diffusers (same calls as engine/ref.py) into a full model dir; see fuse().
    "fused": {"lora": "fused", "omni": {}, "env": {}},
    "fused_cudnn": {"lora": "fused", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "CUDNN_ATTN"}},
    "fused_sdpa": {"lora": "fused", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA"}},
    "fused_flashinfer": {"lora": "fused", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "FLASHINFER_ATTN"}},
    "fused_cfgbatch": {"lora": "fused", "omni": {"enable_cfg_batching": True}, "env": {}},
    "fused_full": {"lora": "fused", "omni": {"diffusion_compile_granularity": "full"}, "env": {}},
    "fused_graph": {"lora": "fused", "omni": {"diffusion_use_graph": True}, "env": {}},
    "fused_fa4": {"lora": "fused", "omni": {}, "env": {"DIFFUSION_ATTENTION_BACKEND": "FLASH_ATTN"}},
    "fused_eager": {"lora": "fused", "omni": {"enforce_eager": True}, "env": {}},
    "fused_graph_cfgbatch": {"lora": "fused", "omni": {"diffusion_use_graph": True, "enable_cfg_batching": True},
                             "env": {}},
    "cachedit": {"lora": "fused", "omni": {"cache_backend": "cache_dit", "cache_config": {
        "Fn_compute_blocks": 1, "Bn_compute_blocks": 0, "max_warmup_steps": 4, "residual_diff_threshold": 0.24,
        "max_continuous_cached_steps": 3, "enable_taylorseer": False, "taylorseer_order": 1,
        "scm_steps_mask_policy": None, "scm_steps_policy": "dynamic"}}, "env": {}},
    "teacache": {"lora": "fused", "omni": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.2}},
                 "env": {}},
}

# Fastest exact config from the fal sweep (1 subject x 2 poses, RTX PRO 6000): fused 28.72 s, +CUDA graph 28.29,
# +cfg batching 28.69, graph+cfg batching 29.03, full-graph compile 28.86, eager 29.09, TORCH_SDPA 29.40;
# FLASH_ATTN needs FA4 on Blackwell, FLASHINFER_ATTN needs nvcc (JIT) -> both refuse to start.
VARIANTS["best"] = VARIANTS["fused_graph"]

LORA_ROOT = f"{DATA}/vllm_omni/lora"


def _load_lora_sd(path: str) -> tuple[dict, int]:
    """Single-file LoRA -> {module: (A, B*alpha/r)} with diffusers module names, plus rank."""
    from safetensors.torch import load_file
    sd = load_file(path)
    mods: dict[str, dict] = {}
    for k, v in sd.items():
        n = k
        for pre in ("base_model.model.", "transformer.", "diffusion_model.", "model."):
            n = n.removeprefix(pre)
        n = n.replace(".default.", ".")
        for a, b in ((".lora_down.weight", ".lora_A.weight"), (".lora_up.weight", ".lora_B.weight")):
            n = n.replace(a, b)
        if n.endswith(".lora_A.weight"):
            mods.setdefault(n[: -len(".lora_A.weight")], {})["A"] = v
        elif n.endswith(".lora_B.weight"):
            mods.setdefault(n[: -len(".lora_B.weight")], {})["B"] = v
        elif n.endswith(".alpha"):
            mods.setdefault(n[: -len(".alpha")], {})["alpha"] = float(v)
        else:
            raise ValueError(f"unexpected LoRA key {k}")
    out, ranks = {}, set()
    for m, d in mods.items():
        r = d["A"].shape[0]
        ranks.add(r)
        scale = d.get("alpha", r) / r
        out[m] = (d["A"].float(), d["B"].float() * scale)
    return out, max(ranks)


def _write_peft(dirname: str, parts: list[tuple[dict, float]]) -> dict:
    """Concatenate LoRAs along rank (zero-padded per module) into one PEFT adapter with alpha == r."""
    import json
    import os

    import torch
    from safetensors.torch import save_file
    modules = sorted(set().union(*[p.keys() for p, _ in parts]))
    r_tot = 0
    for p, _ in parts:
        r_tot += max(a.shape[0] for a, _b in p.values())
    tensors = {}
    for m in modules:
        As, Bs, ref = [], [], next(p[m] for p, _ in parts if m in p)
        for p, w in parts:
            rp = max(a.shape[0] for a, _b in p.values())
            if m in p:
                a, b = p[m]
                a = torch.nn.functional.pad(a, (0, 0, 0, rp - a.shape[0]))
                b = torch.nn.functional.pad(b * w, (0, rp - b.shape[1]))
            else:
                a = torch.zeros(rp, ref[0].shape[1])
                b = torch.zeros(ref[1].shape[0], rp)
            As.append(a)
            Bs.append(b)
        vm = m.replace(".to_out.0", ".to_out")   # vLLM-Omni's RowParallelLinear is named to_out
        tensors[f"base_model.model.transformer.{vm}.lora_A.weight"] = torch.cat(As, 0).to(torch.bfloat16).contiguous()
        tensors[f"base_model.model.transformer.{vm}.lora_B.weight"] = torch.cat(Bs, 1).to(torch.bfloat16).contiguous()
    def _target(m: str) -> str:
        parts = m.replace(".to_out.0", ".to_out").split(".")
        return ".".join(parts[2:]) if parts[0] == "transformer_blocks" else ".".join(parts)
    targets = sorted({_target(m) for m in modules})
    os.makedirs(dirname, exist_ok=True)
    save_file(tensors, f"{dirname}/adapter_model.safetensors")
    cfg = {"peft_type": "LORA", "r": r_tot, "lora_alpha": r_tot, "target_modules": targets, "bias": "none",
           "lora_dropout": 0.0, "use_rslora": False, "use_dora": False, "fan_in_fan_out": False,
           "modules_to_save": None, "task_type": None}
    with open(f"{dirname}/adapter_config.json", "w") as f:
        json.dump(cfg, f, indent=1)
    return {"dir": dirname, "n_modules": len(modules), "r": r_tot, "targets": targets}


LIGHTNING_SCHED = {  # ModelTC/Qwen-Image-Lightning generate_with_diffusers.py (same as engine/ref.py)
    "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256, "base_shift": 1.0986122886681098,
    "invert_sigmas": False, "max_image_seq_len": 8192, "max_shift": 1.0986122886681098, "num_train_timesteps": 1000,
    "shift": 1.0, "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
    "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False,
    "use_karras_sigmas": False}


def local_model_dir(name: str, transformer_dir: str | None, lightning: bool) -> str:
    """Model dir on container-local disk: symlinks to the HF snapshot, optionally a replaced transformer and the
    Lightning scheduler config."""
    import json
    import os

    from huggingface_hub import snapshot_download

    from engine.ref import BASE_ID
    snap = snapshot_download(BASE_ID, local_files_only=True)
    mdir = f"/tmp/models/{name}"
    os.makedirs(mdir, exist_ok=True)
    for e in os.listdir(snap):
        if (e == "transformer" and transformer_dir) or (e == "scheduler" and lightning):
            continue
        os.symlink(os.path.join(snap, e), f"{mdir}/{e}")
    if transformer_dir:
        os.symlink(transformer_dir, f"{mdir}/transformer")
    if lightning:
        os.makedirs(f"{mdir}/scheduler")
        with open(f"{mdir}/scheduler/scheduler_config.json", "w") as f:
            json.dump(LIGHTNING_SCHED, f, indent=1)
    return mdir


def prep_adapters() -> dict:
    """Idempotent: PEFT adapter dirs + lightning model dir on the data volume."""
    import os

    from huggingface_hub import hf_hub_download, snapshot_download

    from engine.ref import BASE_ID, LIGHTNING_ID, LORA_FILE, LORA_ID, LORA_REV
    info = {}
    angles_dir, l4_dir = f"{LORA_ROOT}/angles", f"{LORA_ROOT}/angles_lightning4"
    angles, _ = _load_lora_sd(hf_hub_download(LORA_ID, LORA_FILE, revision=LORA_REV))
    if not os.path.exists(f"{angles_dir}/adapter_config.json"):
        info["angles"] = _write_peft(angles_dir, [(angles, 1.0)])
    if not os.path.exists(f"{l4_dir}/adapter_config.json"):
        light, r = _load_lora_sd(hf_hub_download(
            LIGHTNING_ID, "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"))
        info["lightning_rank"] = r
        info["lightning_modules_not_in_angles"] = sorted(set(light) - set(angles))[:10]
        info["angles_lightning4"] = _write_peft(l4_dir, [(angles, 1.0), (light, 1.0)])
    snap = snapshot_download(BASE_ID, local_files_only=True)
    info["snapshot"] = snap
    VOLUMES[DATA].commit()
    return info


FUSED_ROOT = f"{DATA}/fused"


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600, memory=65536)
def fuse(preset: str = "fal") -> dict:
    """Fuse the LoRA(s) into the transformer with diffusers exactly as engine/ref.py does, save a full model dir
    (fused transformer + symlinks to the HF snapshot's other components; lightning4 also gets its scheduler)."""
    import os
    import shutil
    import time

    sys.path.insert(0, "/root/repo")
    import torch
    from diffusers import QwenImageTransformer2DModel
    from huggingface_hub import snapshot_download

    from engine import ref
    p = ref.PRESETS[preset]
    prep = prep_adapters()
    t0 = time.perf_counter()
    name = "qie2511_angles_lightning4" if p.lightning else "qie2511_angles"
    mdir = f"{FUSED_ROOT}/{name}"
    snap = snapshot_download(ref.BASE_ID, local_files_only=True)
    assert os.path.exists(f"{snap}/model_index.json")
    tr = QwenImageTransformer2DModel.from_pretrained(snap, subfolder="transformer", torch_dtype=torch.bfloat16)
    tr.to("cuda")
    # Pipeline-level lora_state_dict converts non-diffusers layouts (the lightx2v file) like pipe.load_lora_weights.
    from diffusers import QwenImageEditPlusPipeline as P
    loaded = {}

    def _load(name, repo, **kw):
        sd = P.lora_state_dict(repo, **kw)
        sd = sd[0] if isinstance(sd, tuple) else sd
        before = sum(1 for n, _ in tr.named_parameters() if "lora_" in n)
        tr.load_lora_adapter(sd, adapter_name=name, prefix="transformer")
        loaded[name] = {"keys": len(sd), "lora_params_added":
                        sum(1 for n, _ in tr.named_parameters() if "lora_" in n) - before}
        assert loaded[name]["lora_params_added"] > 0, f"LoRA {name} did not bind"
    _load("angles", ref.LORA_ID, weight_name=ref.LORA_FILE, revision=ref.LORA_REV)
    names, scales = ["angles"], [p.lora_scale]
    if p.lightning:
        _load("lightning", ref.LIGHTNING_ID, weight_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
        names.append("lightning")
        scales.append(1.0)
    tr.set_adapters(names, weights=scales)
    tr.fuse_lora(lora_scale=1.0, adapter_names=names)
    tr.unload_lora()
    n_lora_params = sum(1 for n, _ in tr.named_parameters() if "lora" in n)
    if os.path.exists(mdir):
        shutil.rmtree(mdir)
    os.makedirs(mdir)
    tr.save_pretrained(f"{mdir}/transformer", max_shard_size="10GB", safe_serialization=True)
    VOLUMES[DATA].commit()
    return {"model_dir": mdir, "adapters": names, "scales": scales, "leftover_lora_params": n_lora_params, "loaded": loaded,
            "seconds": round(time.perf_counter() - t0, 1),
            "transformer_files": sorted(os.listdir(f"{mdir}/transformer")), "prep": prep,
            "diffusers": __import__("diffusers").__version__}


@app.local_entrypoint()
def fuse_main(preset: str = "fal"):
    with Timer() as t:
        r = fuse.remote(preset)
    print(r)
    print(write_result(f"vllmomni_fuse_{preset}", r))


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=2 * 3600)
def bench(variant: str = "stock", preset: str = "fal", n_inputs: int = 2, n_poses: int = 3, tag: str = "smoke",
          n_warmup: int = 2) -> dict:
    return _bench(variant, preset, n_inputs, n_poses, tag, n_warmup)


@app.function(image=image_fa4, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=2 * 3600)
def bench_fa4(variant: str = "fused_fa4", preset: str = "fal", n_inputs: int = 2, n_poses: int = 3,
              tag: str = "smoke", n_warmup: int = 2) -> dict:
    return _bench(variant, preset, n_inputs, n_poses, tag, n_warmup)


def heldout_records() -> list[str]:
    """Same split as heldout.py / distill_train.py: every 20th distillation subject."""
    import glob
    files = sorted(glob.glob(f"{DATA}/distill/teacher/*.pt"))
    held = set(sorted({Path(f).name.split("_")[0] for f in files})[::20])
    return [f for f in files if Path(f).name.split("_")[0] in held]


def _bench(variant: str, preset: str, n_inputs: int, n_poses: int, tag: str, n_warmup: int) -> dict:
    import os
    import time

    sys.path.insert(0, "/root/repo")
    v = VARIANTS[variant]
    os.environ.update(v["env"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t_start = time.perf_counter()
    prep = prep_adapters()
    import torch
    from PIL import Image

    from bench.inputs import SUBJECTS
    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.lora.request import LoRARequest
    from vllm_omni.model_extras import build_image_to_image_prompt

    p = ref.PRESETS[preset]
    lora_dir = f"{LORA_ROOT}/{'angles_lightning4' if p.lightning else 'angles'}"
    model = local_model_dir("lightning_sched", None, True) if p.lightning else ref.BASE_ID
    if v["lora"] == "fused":
        tdir = f"{FUSED_ROOT}/{'qie2511_angles_lightning4' if p.lightning else 'qie2511_angles'}/transformer"
        assert os.path.exists(f"{tdir}/config.json"), f"run ::fuse_main first ({tdir})"
        model = local_model_dir("fused", tdir, p.lightning)
        lora_dir = None
    kw = dict(v["omni"])
    if v["lora"] == "merged":
        kw.update(lora_path=lora_dir, lora_backend="peft", lora_application="merged")
    out = {"env": remote_env(), "variant": variant, "preset": preset, "omni_kwargs": kw, "env_vars": v["env"],
           "lora_mode": v["lora"], "lora_dir": lora_dir, "model": model, "prep": prep}
    import importlib.metadata as md
    out["versions"] = {k: md.version(k) for k in ("vllm", "vllm-omni", "torch", "diffusers", "cache-dit",
                                                   "transformers")}
    t0 = time.perf_counter()
    omni = Omni(model=model, **kw)
    out["load_s"] = round(time.perf_counter() - t0, 1)
    lreq = LoRARequest(lora_name="angles", lora_int_id=1, lora_path=lora_dir) if v["lora"] == "runtime" else None

    def gen(img, prompt, seed):
        sp = OmniDiffusionSamplingParams(
            generator=torch.Generator(device="cuda").manual_seed(seed), seed=seed, true_cfg_scale=p.true_cfg,
            guidance_scale=1.0, num_inference_steps=p.steps, num_outputs_per_prompt=1)
        if lreq is not None:
            sp.lora_request, sp.lora_scale = lreq, p.lora_scale
        pd = build_image_to_image_prompt(model_class_name="QwenImageEditPlusPipeline", prompt=prompt,
                                         negative_prompt=" ", input_image=img)
        t = time.perf_counter()
        res = omni.generate(pd, sampling_params_list=[sp], use_tqdm=False)
        images = None
        for o in res:
            images = getattr(o, "images", None) or getattr(getattr(o, "request_output", None), "images", None)
            if images:
                break
        if not images:
            from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
            images = extract_images_from_outputs(res)
        return images[0], time.perf_counter() - t

    subj = [s for s, _ in SUBJECTS[:n_inputs]]
    imgs = {s: Image.open(f"{DATA}/inputs/{s}.png").convert("RGB") for s in subj}
    out["warmup"] = []
    for i in range(n_warmup):
        _, w = gen(imgs[subj[i % len(subj)]], pose_prompt(*BENCH_POSES[i % 2]), seed=0)
        out["warmup"].append(round(w, 3))
        print(f"warmup {i}: {w:.2f}s", flush=True)
    out["warmup_s"] = round(sum(out["warmup"]), 2)
    odir = f"{DATA}/out/vllmomni_{preset}_{variant}_{tag}"
    os.makedirs(odir, exist_ok=True)
    runs = []
    if tag == "confirm":                    # the confirmation set of modal_apps/heldout.py
        import glob
        import json
        jobs = []
        for f in sorted(glob.glob(f"{DATA}/distill/confirm/*.json")):
            rec = json.load(open(f))
            src_img = Image.open(f"{DATA}/distill/subjects/{rec['subject']}.png").convert("RGB")
            jobs.append((rec["subject"], src_img, rec["pose"], rec["prompt"], rec["seed"], Path(f).stem))
    elif tag == "heldout":                  # the 90 held-out pairs of modal_apps/heldout.py instead of the bench set
        jobs = []
        for f in heldout_records():
            rec = torch.load(f, weights_only=False)
            src_img = Image.open(f"{DATA}/distill/subjects/{rec['subject']}.png").convert("RGB")
            jobs.append((rec["subject"], src_img, rec["pose"], rec["prompt"], rec["seed"],
                         Path(f).name[:-3].replace(".", "p")))
    else:
        jobs = [(s, imgs[s], pose, pose_prompt(*pose), k, f"{s}_{k:02d}")
                for s in subj for k, pose in enumerate(BENCH_POSES[:n_poses])]
    for s, src_img, pose, prompt, seed, fname in jobs:
        img, w = gen(src_img, prompt, seed=seed)
        img.save(f"{odir}/{fname}.png")
        runs.append({"subject": s, "pose": pose, "prompt": prompt, "seed": seed, "wall_s": round(w, 3),
                     "size": list(img.size)})
        print(f"{s} {prompt}: {w:.2f}s", flush=True)
    VOLUMES[DATA].commit()
    walls = sorted(r["wall_s"] for r in runs)
    out.update(runs=runs, out_dir=odir, median_wall_s=walls[len(walls) // 2],
               p90_wall_s=walls[min(len(walls) - 1, int(round(0.9 * (len(walls) - 1))))],
               mean_wall_s=round(sum(walls) / len(walls), 3), container_s=round(time.perf_counter() - t_start, 1))
    try:
        q = __import__("subprocess").run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip()
        out["nvidia_smi_mem_used"] = q
    except Exception:  # noqa: BLE001
        pass
    try:
        omni.close()
    except Exception:  # noqa: BLE001
        pass
    return out


@app.local_entrypoint()
def main(variant: str = "stock", preset: str = "fal", n_inputs: int = 2, n_poses: int = 3, tag: str = "smoke",
         n_warmup: int = 2):
    with Timer() as t:
        fn = bench_fa4 if "fa4" in variant else bench
        r = fn.remote(variant, preset, n_inputs, n_poses, tag, n_warmup)
    r["git"] = git_state()
    r["wall_clock_local_s"] = round(t.s, 1)
    name = f"vllmomni_{preset}_{variant}_RTXPRO6000_{tag}"
    print("median", r["median_wall_s"], "p90", r["p90_wall_s"], "warmup", r["warmup"], "load_s", r["load_s"],
          "->", write_result(name, r))


@app.function(image=image, volumes=VOLUMES, secrets=[hf_secret], timeout=1800, cpu=4, memory=16384)
def probe() -> dict:
    import importlib.metadata as md
    import inspect
    import subprocess

    sys.path.insert(0, "/root/repo")
    out = {}
    for p in ("vllm", "vllm-omni", "torch", "diffusers", "transformers", "cache-dit", "flashinfer-python",
              "nvidia-cudnn-cu13", "nvidia-cudnn-cu12", "flash-attn", "triton"):
        try:
            out[p] = md.version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    import vllm_omni
    root = Path(vllm_omni.__file__).parent
    out["omni_root"] = str(root)
    g = lambda pat: subprocess.run(["grep", "-rn", "--include=*.py", "-E", pat, str(root)],  # noqa: E731
                                   capture_output=True, text=True).stdout[:6000]
    out["grep_editplus"] = g("QwenImageEditPlus")
    out["grep_lora_app"] = g("lora_application|lora_backend|lora_path")
    out["grep_attn_kw"] = g("diffusion_attention_backend|DIFFUSION_ATTENTION_BACKEND")
    out["grep_compile"] = g("enforce_eager|torch.compile\\(")
    try:
        from vllm_omni.diffusion.data import OmniDiffusionConfig
        out["omni_diff_cfg_fields"] = list(getattr(OmniDiffusionConfig, "__dataclass_fields__", {}).keys())
    except Exception as e:  # noqa: BLE001
        out["omni_diff_cfg_err"] = repr(e)
    try:
        from vllm_omni import Omni
        out["omni_init_sig"] = str(inspect.signature(Omni.__init__))
        out["omni_generate_sig"] = str(inspect.signature(Omni.generate))
    except Exception as e:  # noqa: BLE001
        out["omni_err"] = repr(e)
    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        out["sp_fields"] = list(getattr(OmniDiffusionSamplingParams, "__dataclass_fields__", {}).keys())
    except Exception as e:  # noqa: BLE001
        out["sp_err"] = repr(e)
    # LoRA key layout
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    from engine.ref import LORA_FILE, LORA_ID, LORA_REV
    f = hf_hub_download(LORA_ID, LORA_FILE, revision=LORA_REV)
    with safe_open(f, "pt") as s:
        ks = list(s.keys())
        out["lora_n_keys"] = len(ks)
        out["lora_keys_head"] = ks[:12]
        out["lora_shape0"] = [list(s.get_slice(k).get_shape()) for k in ks[:4]]
        out["lora_meta"] = s.metadata()
    return out


@app.local_entrypoint()
def probe_main():
    import json
    with Timer() as t:
        r = probe.remote()
    print(json.dumps(r, indent=1))
    print(write_result("vllmomni_probe", r))


@app.function(image=image, timeout=600, cpu=2, memory=4096)
def src(paths: str) -> dict:
    """Return vllm_omni source files (relative to the package root, comma-separated; dirs list *.py)."""
    import vllm_omni
    root = Path(vllm_omni.__file__).parent
    out = {}
    for p in paths.split(","):
        q = root / p
        if q.is_dir():
            out[p] = "\n".join(str(x.relative_to(root)) for x in sorted(q.rglob("*.py")))
        elif q.exists():
            out[p] = q.read_text()
    return out


@app.local_entrypoint()
def src_main(paths: str, dest: str):
    r = src.remote(paths)
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    for k, v in r.items():
        f = d / (k.replace("/", "__") + ("" if k.endswith(".py") else ".lst"))
        f.write_text(v, encoding="utf-8")
        print(f, len(v))
