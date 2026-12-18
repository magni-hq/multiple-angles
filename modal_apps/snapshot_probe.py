"""Cold-start probe: the engine loaded, compiled and pre-warmed inside a Modal memory snapshot (CPU + GPU memory),
so later containers restore it instead of rebuilding it. No web endpoint (SDK calls only).

  modal deploy modal_apps/snapshot_probe.py
  python modal_apps/snapshot_probe.py --mode turbo --rounds 4     # forces cold starts, times them
  modal app stop angles-snap-probe
"""


import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU, VOLUMES, hf_secret, remote_env, sage, with_repo  # noqa: E402

app = modal.App("angles-snap-probe")
# compile workers run as a subprocess pool by default; a memory snapshot cannot capture live child processes
image = with_repo(sage.env({"TORCHINDUCTOR_COMPILE_THREADS": "1"}))


@app.cls(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600, scaledown_window=10,
         enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
class SnapEngine:
    mode: str = modal.parameter(default="turbo")

    @modal.enter(snap=True)
    def build(self):
        import time
        t0 = time.time()
        sys.path.insert(0, "/root/repo")
        from engine.api import Engine
        self.eng = Engine(self.mode)
        self.build_s = time.time() - t0
        self.build_end = time.time()
        self.restored_from_snapshot = False

    @modal.enter(snap=False)
    def after_restore(self):
        import time
        self.ready_at = time.time()
        # on a restore, build() ran in the snapshotting container long before this point
        self.restored_from_snapshot = self.ready_at - self.build_end > 30

    @modal.method()
    def gen(self, png: bytes, seed: int = 0) -> dict:
        import io
        import time

        import torch
        from PIL import Image
        img = Image.open(io.BytesIO(png))
        import hashlib

        import numpy as np
        out, digests = [], []
        for k in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            o = self.eng.generate(img, 90, 30, 1.0, k)          # fixed seeds: outputs comparable across containers
            torch.cuda.synchronize()
            out.append(round(time.perf_counter() - t, 3))
            digests.append(hashlib.md5(np.asarray(o).tobytes()).hexdigest()[:12])
        return {"gen_s": out, "md5": digests, "restored": self.restored_from_snapshot, "build_s": round(self.build_s, 1), "ready_at": self.ready_at,
                "env": remote_env()["nvidia_smi"]}


if __name__ == "__main__":
    import argparse
    import json
    import time

    from common import git_state, write_result
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="turbo")
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    cls = modal.Cls.from_name("angles-snap-probe", "SnapEngine")
    png = b"".join(modal.Volume.from_name("angles-data").read_file("inputs/robot.png"))
    rows = []
    t_all = time.time()
    for r in range(a.rounds):
        t0 = time.time()
        res = cls(mode=a.mode).gen.remote(png, seed=r)
        wall = time.time() - t0
        row = {"round": r, "call_wall_s": round(wall, 1), "ready_after_s": round(res["ready_at"] - t0, 1), **res}
        rows.append(row)
        print(json.dumps(row), flush=True)
        time.sleep(40)                           # > scaledown_window: next call is a cold start
    print(write_result(f"snapshot_{a.mode}_RTXPRO6000", {"rows": rows, "git": git_state()}))
