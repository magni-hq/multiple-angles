"""Serving wrapper: one RTX PRO 6000 container per mode, engine loaded and pre-warmed at container start.

  modal run modal_apps/serve.py::main --mode turbo-max       # smoke: load, pre-warm, 4 timed requests, save outputs
  modal deploy modal_apps/serve.py                       # (not done by default) exposes one POST endpoint

POST <url>?mode=turbo-max (multipart): image=<file>, azimuth, elevation, distance, seed -> image/png
"""


import io
import sys
from pathlib import Path

import modal

try:                                   # present in the container image; optional locally
    import fastapi
except ImportError:  # pragma: no cover
    fastapi = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-serve")
# Inductor's compile-worker subprocess pool would block the memory snapshot (live child processes).
image = with_repo(sage.pip_install("fastapi[standard]", "python-multipart")
                  .env({"TORCHINDUCTOR_COMPILE_THREADS": "1"}))


# Memory snapshot incl. GPU memory: once a deployed container has loaded, compiled and pre-warmed the engine, Modal
# snapshots it and later cold starts restore the warmed engine (~12 s instead of ~4 min; modal_apps/snapshot_probe.py).
# Snapshots apply to deployed apps; `modal run` (the smoke below) always builds from scratch.
@app.cls(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600, scaledown_window=300,
         enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
class AnglesEngine:
    mode: str = modal.parameter(default="turbo-max")

    @modal.enter(snap=True)
    def start(self):
        sys.path.insert(0, "/root/repo")
        from engine.api import Engine
        self.eng = Engine(self.mode)

    @modal.method()
    def info(self) -> dict:
        return {"mode": self.eng.mode, "load_s": round(self.eng.load_s, 1), "warm_s": round(self.eng.warm_s, 1),
                "env": remote_env()}

    @modal.method()
    def generate(self, png: bytes, azimuth: int = 0, elevation: int = 0, distance: float = 1.0, seed: int = 0) -> dict:
        import time

        import torch
        from PIL import Image
        img = Image.open(io.BytesIO(png))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.eng.generate(img, azimuth, elevation, distance, seed)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return {"png": buf.getvalue(), "seconds": dt}

    @modal.fastapi_endpoint(method="POST")
    async def web(self, request: "fastapi.Request"):
        from fastapi.responses import Response
        form = await request.form()
        png = await form["image"].read()
        r = self.generate.local(png, int(form.get("azimuth", 0)), int(form.get("elevation", 0)),
                                float(form.get("distance", 1.0)), int(form.get("seed", 0)))
        return Response(r["png"], media_type="image/png", headers={"x-gen-seconds": f"{r['seconds']:.3f}"})


@app.local_entrypoint()
def main(mode: str = "turbo-max"):
    from engine.prompts import BENCH_POSES
    with Timer() as t:
        e = AnglesEngine(mode=mode)
        info = e.info.remote()
        vol = modal.Volume.from_name("angles-data")
        png = b"".join(vol.read_file("inputs/robot.png"))
        runs = []
        Path("outputs/serve").mkdir(parents=True, exist_ok=True)
        for k, pose in enumerate(BENCH_POSES[:4]):
            r = e.generate.remote(png, *pose, seed=k)
            Path(f"outputs/serve/{mode}_robot_{k:02d}.png").write_bytes(r["png"])
            runs.append({"pose": pose, "seconds": round(r["seconds"], 3)})
            print(pose, round(r["seconds"], 3))
    print(info["load_s"], info["warm_s"])
    print(write_result(f"serve_{mode}_RTXPRO6000_smoke", {"info": info, "runs": runs, "git": git_state()}))


@app.local_entrypoint()
def grammar(mode: str = "turbo"):
    """Every one of the 96 poses once through a warmed container: checks that no request recompiles."""
    from engine.prompts import all_poses
    with Timer() as t:
        e = AnglesEngine(mode=mode)
        info = e.info.remote()
        vol = modal.Volume.from_name("angles-data")
        png = b"".join(vol.read_file("inputs/chair.png"))
        secs = [round(e.generate.remote(png, *pose, seed=k)["seconds"], 3) for k, pose in enumerate(all_poses())]
    s = sorted(secs)
    print("n", len(s), "min", s[0], "median", s[len(s) // 2], "p99", s[int(0.99 * len(s)) - 1], "max", s[-1])
    print(write_result(f"serve_grammar_{mode}_RTXPRO6000", {"info": info, "seconds": secs, "git": git_state()}))
