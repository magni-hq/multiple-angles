# Running it

Everything here was written for one RTX PRO 6000 Blackwell (96 GB). `turbo-max` peaks at 72 GB of GPU memory.

## On Modal

The scripts in `modal_apps/` run on [Modal](https://modal.com) and keep weights, inputs and images in two Modal volumes that they create
themselves (`angles-hf-cache` and `angles-data`). They expect a Modal secret called `huggingface` with your Hugging Face token.

```bash
pip install modal
modal setup
modal secret create huggingface HF_TOKEN=<your token>
modal run modal_apps/baseline.py::download     # the base model, the angles LoRA and the Lightning LoRA
modal run modal_apps/baseline.py::inputs       # the six test pictures
```

All 96 angles of the test pictures:

```bash
modal run modal_apps/all_angles.py --subjects robot,sneaker,car --mode turbo-max
```

The images land in `outputs/all_angles/`, one folder per picture, and the timings in `results/`. For your own picture, put it in the volume
as a PNG first and use its name:

```bash
modal volume put angles-data my_photo.png inputs/my_photo.png
modal run modal_apps/all_angles.py --subjects my_photo --mode turbo-max
```

A quick check of one mode, and an HTTP endpoint:

```bash
modal run modal_apps/serve.py::main --mode turbo-max     # load, warm up, 4 timed images in outputs/serve/
modal deploy modal_apps/serve.py                         # an HTTP endpoint, open to anyone with the URL
```

The endpoint takes a POST form with `image`, `azimuth`, `elevation`, `distance` and `seed`, and returns a PNG. The mode is a parameter of the
Modal class, so it goes in the URL: `?mode=turbo-max`. The default is `turbo-max`, which uses public weights. Only select `fast` or `fast-max` after training your own adapter.

## On your own machine

This is the setup of the second machine in [DECISIONS.md](DECISIONS.md): Ubuntu 24.04, Python 3.12, the CUDA 13.0 toolkit and gcc.
SageAttention has to be built from source, and its setup file needs C++20 for these PyTorch headers.

```bash
sudo apt-get install -y git build-essential ninja-build libgl1 libglib2.0-0 python3.12-venv python3.12-dev
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/thu-ml/SageAttention ../SageAttention
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH
export TORCH_CUDA_ARCH_LIST=12.0 CC=gcc CXX=g++
(cd ../SageAttention && git checkout eed55afe8c3213a2e32a7d6aec150fd79d6e49f5 \
  && sed -i s/c++17/c++20/g setup.py && pip install --no-build-isolation .)
```

Then, from the root of this repository:

```python
from PIL import Image
from engine.api import Engine

engine = Engine("turbo-max")
image = Image.open("photo.png")
engine.generate(image, azimuth=90, elevation=30, distance=1.0, seed=0).save("right_side.png")
```

The poses are a fixed grid. `azimuth` is 0, 45, 90, ... 315 degrees, `elevation` is -30, 0, 30 or 60, and `distance` is 0.6 (close-up), 1.0 or
1.8 (wide). Inputs are resized to about 1 megapixel with their shape kept, and the engine is warmed for square pictures by default. Pass
`warm_sizes=(image.size,)` for another shape, or the first request in it compiles for minutes.

Use one `Engine` per process.

## Reproducing the benchmark

The 28-step reference images, then `fast` on the 72-image set, then the judges. `fast` needs the LoRA trained here (below).

```bash
modal run modal_apps/baseline.py::main --preset fal --n-inputs 6 --n-poses 12 --tag x72   # BF16 reference -> fal_x72
modal run modal_apps/baseline.py::main --engine fast --preset hybrid-h4r64-step3000-h6j2.4.4.4.4.4 \
    --n-inputs 6 --n-poses 12 --tag x72_h6 \
    --fast-cfg fused=1,qkv_kernel=1,gelu_epi=1,vae_compile=1,vae2d=1,te_compile=1,te_static=1,late_attn=sage2,fp8_from_step=6,ckv=7 --ref-dir fal_x72   # = Engine("fast")
modal run modal_apps/judge.py::score --ref fal_x72 --cands fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_x72_h6
modal run modal_apps/judge.py::defects --cands fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_x72_h6
```

The same for `turbo-max` against the 4-step reference, with public weights only:

```bash
modal run modal_apps/baseline.py::main --preset lightning4 --n-inputs 6 --n-poses 12 --tag x72
modal run modal_apps/baseline.py::main --engine fast --preset lightning4 --n-inputs 6 --n-poses 12 --tag x72_turbo_max \
    --fast-cfg fused=1,qkv_kernel=1,gelu_epi=1,vae_compile=1,vae2d=1,te_compile=1,te_static=1,late_attn=sage2,fp8_from_step=1,ckv=2,early8=mlp_up.mlp_down --ref-dir lightning4_x72
modal run modal_apps/judge.py::score --ref lightning4_x72 --cands fast_lightning4_x72_turbo_max
```

The other engines run from `modal_apps/comp_vllm_omni.py`, `comp_sglang.py` and `comp_diffusers_eco.py`, each with its commands at the top.
The paired intervals come from the result files in this repository and need no GPU:

```bash
python scripts/paired_compare.py fast_lightning4_x72_turbo_ckv2e8 vllmomni_lightning4_fused_x72 --ref lightning4_x72
python scripts/paired_compare.py fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_x72_h6 vllmomni_fal_cachedit_x72
```

## Training the LoRA of `fast` and `fast-max`

`modal_apps/distill_data.py` makes the training subjects and the 28-step trajectories, and `modal_apps/distill_train.py` trains on them. Both
have their commands at the top of the file. The engine looks for the result in `$ANGLES_DISTILL_DIR/h4r64/step3000`.
