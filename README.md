# multiple-angles

**One photo into 96 camera angles in two minutes, on one GPU.**

Give it one photo and it draws the same subject from anywhere around it: 8 directions, 4 camera heights and 3 distances. The model is
[Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with fal's
[Multiple Angles LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA), and this is an engine that runs it on one
RTX PRO 6000 at 1.26 s per 1024x1024 image.

![One photo of a car and 24 of the 96 camera angles generated from it](docs/demo.jpg)

## Results

All 96 angles of one real photo, one after the other, in the fastest mode (`turbo-max`):

| Photo | Run 1 | Run 2 | One angle (median) |
|---|---:|---:|---:|
| Car | 121.7 s | 120.5 s | 1.26 s |
| Astronaut | 121.3 s | 121.5 s | 1.27 s |
| Old sneakers | 120.8 s | 120.6 s | 1.26 s |
| Dog | 120.3 s | 120.7 s | 1.26 s |

The clock starts at the first request. Before that the engine needs 206 to 254 s to load, compile and warm up, once per start.

The model can run in two settings, and they don't give the same images, so each table below has its own reference and the times
shouldn't be compared between them.

**4 steps**, with the [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning):

| Engine | Time per image | Same angle as Diffusers | Difference from Diffusers (LPIPS) |
|---|---:|---:|---:|
| Diffusers | 2.90 s | reference | 0 |
| vLLM-Omni 0.34.0 | 2.27 s | 100% | 0.031 |
| Diffusers + torchao FP8 | 1.87 s | 98.6% | 0.060 |
| **`turbo`** | **1.47 s** | 98.6% | 0.037 |
| **`turbo-max`** | **1.26 s** | 100% | 0.045 |

**28 steps**, the defaults of fal's hosted version:

| Engine | Time per image | Same angle as Diffusers | Difference from Diffusers (LPIPS) |
|---|---:|---:|---:|
| Diffusers | 36.71 s | reference | 0 |
| vLLM-Omni 0.34.0 | 28.69 s | 97.2% | 0.039 |
| **`exact`** | **27.70 s** | 97.2% | 0.036 |
| cache-dit 1.5.10 | 17.66 s | 93.1% | 0.045 |
| **`quality`** | **13.12 s** | 97.2% | 0.045 |
| SGLang Diffusion 1.0.0 + cache-dit | 11.98 s | 86.1% | 0.107 |
| vLLM-Omni 0.34.0 + cache-dit | 11.85 s | 97.2% | 0.062 |
| **`balanced`** | **9.09 s** | 95.8% | 0.049 |
| **`fast`** | **7.44 s** | 95.8% | 0.062 |
| **`fast-max`** | **6.42 s** | 91.7% | 0.066 |

A lower LPIPS is closer to what Diffusers draws. One image is 1.4 points in the angle column, so a few points there are noise.

### How we measured

- Every engine ran on the same type of GPU, an RTX PRO 6000 Blackwell Server Edition, with the same pictures, prompts and seeds, one
  request at a time. Times are the median over 72 images (6 pictures from 12 angles each), from the request to the decoded image, after
  warm-up.
- "Same angle" is a vision model (Qwen3-VL-8B) comparing each image with the one Diffusers makes for the same request.
- Those 72 images start from AI-generated pictures. The 96-angle runs start from real photos, two runs each with different seeds, at
  1024x1024 or 1248x832. [docs/photos.md](docs/photos.md) lists where they come from.

The confidence intervals, a check for visible damage and a test on 48 kinds of object that `fast` was never trained or tuned on are in
[docs/results.md](docs/results.md), and every raw run is in [`results`](results).

## Run it

You need an RTX PRO 6000, or a [Modal](https://modal.com) account, which is how we ran it:

```bash
git clone https://github.com/magni-hq/multiple-angles && cd multiple-angles
pip install modal && modal setup
modal secret create huggingface HF_TOKEN=<your token>
modal run modal_apps/baseline.py::download      # the weights
modal run modal_apps/baseline.py::inputs        # the test pictures
modal run modal_apps/all_angles.py --subjects robot --mode turbo-max
```

The 96 images land in `outputs/all_angles/`. For your own picture, upload it as a PNG and pass its name:

```bash
modal volume put angles-data my_photo.png inputs/my_photo.png
modal run modal_apps/all_angles.py --subjects my_photo --mode turbo-max
```

On your own card, once the [setup](docs/running.md#on-your-own-machine) is done:

```python
from PIL import Image
from engine.api import Engine

engine = Engine("turbo-max")
image = engine.generate(Image.open("photo.png"), azimuth=90, elevation=30, distance=1.0)
```

The Python API and Modal service default to `turbo-max` with public weights. The optional training experiments `fast` and `fast-max` need a LoRA we trained, and its weights are not published. The training scripts are in
[`modal_apps`](modal_apps). The other modes only need public weights.

## How it works

The faster modes use most of these, and `exact` only the last two.

- **The input picture is read once.** Half of what the model processes at every step is the picture you gave it, which hardly changes. We keep
  its attention keys and values from the early steps and skip that half in the later ones.
- **Precision goes where the angle is decided.** The first steps settle which side of the subject you see, so most of their math stays in BF16.
  The later steps run in FP8, and the fastest modes use [SageAttention](https://github.com/thu-ml/SageAttention) there.
- **Fewer kernels per layer.** One Triton kernel does the normalization, position encoding and joining of the image and text streams that took
  about five, and the video VAE runs as a plain 2D one, because there is only one frame.
- **No compile while you wait.** All 96 prompts are warmed up at the start, so a request never stops to compile.

[docs/engine.md](docs/engine.md) goes through all of it, with what didn't work, and [docs/DECISIONS.md](docs/DECISIONS.md) is the full log.

## Limits

- **It imagines the sides it can't see.** The back of your subject is a guess.
- **It isn't a 3D model.** Every angle is a separate image, so small details, lettering and the background change from one to the next.
- **Some angles come out wrong in the fastest mode.** With one sneaker as input, half of the front views showed a pair. Some views had lettering
  that isn't on the shoe, and a few faced the wrong way.
- **The fast modes trade some accuracy for speed.** `turbo-max` is measurably further from the Diffusers images than vLLM-Omni is. With 28 steps,
  every engine that takes shortcuts damages some images that the full run draws cleanly, ours included, so use `exact` if that matters most.
- **One GPU type.** We only measured the RTX PRO 6000 Blackwell, and `turbo-max` uses 72 GB of its memory.

## License

Our code is under [Apache-2.0](LICENSE). The weights are downloaded from Hugging Face and are Apache-2.0 too: the
[base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) by Qwen, the
[Multiple Angles LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) by fal and the
[Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) by lightx2v. Parts of the engine are adapted from
[Diffusers](https://github.com/huggingface/diffusers), and [NOTICE](NOTICE) says which. Built at [Magni](https://magnihq.com).
