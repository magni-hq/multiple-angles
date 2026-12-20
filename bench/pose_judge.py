"""Pose-agreement judge: does a candidate image show the object from the same camera viewpoint as the reference
output (same subject, pose prompt and seed)? Pixel metrics (LPIPS/DINO) cannot tell a harmless detail change from a
wrong camera angle, and the angle is the product here.

A vision-language model sees [reference, candidate] and answers yes/no; the score is P(yes) from the next-token
logits. Reliability is measured with controls on reference images only (see `controls`):
  * positive control: same subject, same pose, reference vs an exact-math rerun (kernel change only);
  * negative control: same subject, reference pose k vs reference pose j != k (different azimuth/elevation).
"""

from __future__ import annotations

import os

JUDGE_MODELS = ("Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct")

QUESTION = ("The two images show the same object. Ignore small differences in details, lighting, color and "
            "framing. Is the camera viewpoint the same in both images, i.e. is the same side of the object facing "
            "the camera and is the camera at the same height (looking up / level / looking down)? "
            "Answer with one word: yes or no.")


def fit(img, side: int):
    """Resize to about side x side pixels, keeping the aspect ratio."""
    r = (img.width / img.height) ** 0.5
    return img.resize((round(side * r), round(side / r)))


class Judge:
    def __init__(self, device: str = "cuda", models: tuple = JUDGE_MODELS):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        last = None
        for mid in models:
            try:
                self.proc = AutoProcessor.from_pretrained(mid)
                self.model = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device)
                self.model_id = mid
                break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            raise RuntimeError(f"no judge model loaded: {last!r}")
        self.model.eval()
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
        self.device = device

    def p_same(self, a, b) -> float:
        import torch
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "Image 1:"}, {"type": "image", "image": fit(a, 512)},
            {"type": "text", "text": "Image 2:"}, {"type": "image", "image": fit(b, 512)},
            {"type": "text", "text": QUESTION}]}]
        inputs = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        py = torch.logsumexp(logits[self.yes], 0)
        pn = torch.logsumexp(logits[self.no], 0)
        return float(torch.sigmoid(py - pn))


def score_dirs(judge: Judge, ref_dir: str, cand_dir: str, thr: float = 0.5) -> dict:
    from PIL import Image
    rows = []
    for f in sorted(os.listdir(cand_dir)):
        rp = os.path.join(ref_dir, f)
        if not f.endswith(".png") or not os.path.exists(rp):
            continue
        p = judge.p_same(Image.open(rp).convert("RGB"), Image.open(os.path.join(cand_dir, f)).convert("RGB"))
        rows.append({"file": f, "p_same": round(p, 4)})
    n = len(rows)
    return {"n": n, "agree_rate": round(sum(r["p_same"] >= thr for r in rows) / max(n, 1), 4),
            "p_same_mean": round(sum(r["p_same"] for r in rows) / max(n, 1), 4), "rows": rows,
            "judge": judge.model_id}


def controls(judge: Judge, ref_dir: str, rerun_dir: str, thr: float = 0.5) -> dict:
    """Positive: ref vs exact rerun (same file). Negative: ref pose k vs ref pose (k+1) % P of the same subject."""
    from PIL import Image
    files = sorted(f for f in os.listdir(ref_dir) if f.endswith(".png"))
    subj = sorted({f.rsplit("_", 1)[0] for f in files})
    pos, neg = [], []
    for s in subj:
        ks = sorted(f for f in files if f.startswith(s + "_"))
        for i, f in enumerate(ks):
            a = Image.open(os.path.join(ref_dir, f)).convert("RGB")
            if os.path.exists(os.path.join(rerun_dir, f)):
                pos.append(judge.p_same(a, Image.open(os.path.join(rerun_dir, f)).convert("RGB")))
            g = ks[(i + 1) % len(ks)]
            neg.append(judge.p_same(a, Image.open(os.path.join(ref_dir, g)).convert("RGB")))
    return {"judge": judge.model_id, "positive_n": len(pos), "true_positive_rate": round(sum(p >= thr for p in pos) / max(len(pos), 1), 4),
            "negative_n": len(neg), "true_negative_rate": round(sum(p < thr for p in neg) / max(len(neg), 1), 4),
            "pos_p": [round(p, 3) for p in pos], "neg_p": [round(p, 3) for p in neg]}


AZ_OPTIONS = [("A", 0, "front (same side as in image 1)"), ("B", 45, "front-right"), ("C", 90, "right side"),
              ("D", 135, "back-right"), ("E", 180, "back"), ("F", 225, "back-left"), ("G", 270, "left side"),
              ("H", 315, "front-left")]
AZ_QUESTION = ("Image 1 shows an object from the front. Image 2 shows the same object after the camera moved around "
               "it. From which side is the camera looking at the object in image 2, relative to image 1? Left/right "
               "are from the viewer's perspective of image 1. Options: " +
               "; ".join(f"{k}) {d}" for k, _, d in AZ_OPTIONS) + ". Answer with one letter.")


def azimuth_probs(judge: "Judge", front, view) -> dict:
    import torch
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "Image 1:"}, {"type": "image", "image": front.resize((512, 512))},
        {"type": "text", "text": "Image 2:"}, {"type": "image", "image": view.resize((512, 512))},
        {"type": "text", "text": AZ_QUESTION}]}]
    inputs = judge.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors="pt").to(judge.device)
    tok = judge.proc.tokenizer
    ids = [tok.encode(k, add_special_tokens=False)[0] for k, _, _ in AZ_OPTIONS]
    with torch.no_grad():
        lg = judge.model(**inputs).logits[0, -1].float()[ids]
    pr = torch.softmax(lg, 0).tolist()
    return {az: p for (_, az, _), p in zip(AZ_OPTIONS, pr)}


def azimuth_accuracy(judge: "Judge", inputs_dir: str, cand_dir: str, poses: list) -> dict:
    """Fraction of outputs whose judged azimuth (argmax of 8 options) equals the requested one; also within 45 deg.
    File <subject>_<k>.png was generated with pose `poses[k]` (azimuth first)."""
    from PIL import Image
    rows = []
    for f in sorted(os.listdir(cand_dir)):
        if not f.endswith(".png"):
            continue
        subj, k = f[:-4].rsplit("_", 1)
        az_req = poses[int(k)][0]
        pr = azimuth_probs(judge, Image.open(os.path.join(inputs_dir, f"{subj}.png")).convert("RGB"),
                           Image.open(os.path.join(cand_dir, f)).convert("RGB"))
        az_hat = max(pr, key=pr.get)
        d = min(abs(az_hat - az_req), 360 - abs(az_hat - az_req))
        rows.append({"file": f, "requested": az_req, "judged": az_hat, "p_requested": round(pr[az_req], 3),
                     "err_deg": d})
    n = len(rows)
    return {"n": n, "exact_acc": round(sum(r["err_deg"] == 0 for r in rows) / max(n, 1), 4),
            "within45_acc": round(sum(r["err_deg"] <= 45 for r in rows) / max(n, 1), 4),
            "p_requested_mean": round(sum(r["p_requested"] for r in rows) / max(n, 1), 4), "rows": rows}


AZ_WORDS = {0: "from the front, the same side as in the input image", 45: "from the front-right", 90: "from its right side",
            135: "from the back-right", 180: "from behind", 225: "from the back-left", 270: "from its left side",
            315: "from the front-left"}
EL_WORDS = {-30: "from a low camera looking up", 0: "from a camera at the object's own height",
            30: "from a slightly raised camera looking down", 60: "from a high camera looking steeply down"}
DIST_WORDS = {0.6: "as a close-up", 1.0: "at a medium distance", 1.8: "as a wide shot from far away"}


def pose_of(file: str) -> tuple[int, int, float]:
    """s000_90_-30_0p6.png -> (90, -30, 0.6)"""
    _, az, el, dist = file[:-4].split("_")
    return int(az), int(el), float(dist.replace("p", "."))


def p_better(judge: "Judge", front, a, b, pose: tuple) -> float:
    """P(image b shows the requested pose better than image a), averaged over both orders to cancel position bias."""
    import torch
    az, el, dist = pose
    text = (f"The input image shows an object from the front. The requested new photo shows it {AZ_WORDS[az]}, "
            f"{EL_WORDS[el]}, {DIST_WORDS[dist]}. Left and right are from the viewer's perspective of the input image. "
            "Ignore image quality and small details. Which candidate matches the requested camera position better? "
            "Answer with one letter: A or B.")
    tok = judge.proc.tokenizer
    ids = [tok.encode(k, add_special_tokens=False)[0] for k in ("A", "B")]
    out = []
    for x, y in ((a, b), (b, a)):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "Input image:"}, {"type": "image", "image": fit(front, 640)},
            {"type": "text", "text": "Candidate A:"}, {"type": "image", "image": fit(x, 640)},
            {"type": "text", "text": "Candidate B:"}, {"type": "image", "image": fit(y, 640)},
            {"type": "text", "text": text}]}]
        inputs = judge.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                return_tensors="pt").to(judge.device)
        with torch.no_grad():
            out.append(torch.softmax(judge.model(**inputs).logits[0, -1].float()[ids], 0).tolist())
    return (out[0][1] + out[1][0]) / 2


def requested_pose(judge: "Judge", subj_dir: str, ref_dir: str, cand_dirs: list[str],
                   n_control: int = 0) -> dict:
    """Each candidate against the output of `ref_dir`, judged by the requested pose instead of by similarity.
    Control: the `ref_dir` output of the requested pose against its outputs for the subject's other poses
    (n_control random ones per image, 0 = all)."""
    import random

    from PIL import Image

    def load(d, f):
        return Image.open(os.path.join(d, f)).convert("RGB")
    files = sorted(f for f in os.listdir(ref_dir) if f.endswith(".png"))
    control, cands = [], {os.path.basename(d): [] for d in cand_dirs}
    for f in files:
        s, pose = f.split("_")[0], pose_of(f)
        front, ref = load(subj_dir, f"{s}.png"), load(ref_dir, f)
        others = [g for g in files if g != f and g.split("_")[0] == s]
        for g in random.Random(f).sample(others, n_control) if n_control else others:
            p = p_better(judge, front, load(ref_dir, g), ref, pose)
            control.append({"file": f, "other": g, "p_correct": round(p, 4)})
        for d in cand_dirs:
            cands[os.path.basename(d)].append(
                {"file": f, "p_cand_better": round(p_better(judge, front, ref, load(d, f), pose), 4)})
    return {"judge": judge.model_id, "n": len(files),
            "control_accuracy": round(sum(r["p_correct"] > 0.5 for r in control) / len(control), 4),
            "control": control, "cands": cands,
            "p_cand_better_mean": {c: round(sum(r["p_cand_better"] for r in v) / len(v), 4) for c, v in cands.items()}}


DEFECT_QUESTION = ("Look closely at this image, including the edges of the object. Does it contain image-generation "
                   "defects: smoky or smeared regions, ghosted or half-transparent parts, melted or broken "
                   "geometry, or duplicated parts? A normal blurred background, soft shadows and an unusual crop are "
                   "not defects. Answer with one word: yes or no.")


def defect_probs(judge: "Judge", img) -> float:
    """P(visible generation defects) of one image on its own, so the reference outputs are a real control."""
    import torch
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": DEFECT_QUESTION}]}]
    inputs = judge.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors="pt").to(judge.device)
    with torch.no_grad():
        logits = judge.model(**inputs).logits[0, -1].float()
    return float(torch.sigmoid(torch.logsumexp(logits[judge.yes], 0) - torch.logsumexp(logits[judge.no], 0)))


def defects(judge: "Judge", cand_dir: str) -> dict:
    from PIL import Image
    rows = [{"file": f, "p_defect": round(defect_probs(judge, Image.open(os.path.join(cand_dir, f)).convert("RGB")), 4)}
            for f in sorted(os.listdir(cand_dir)) if f.endswith(".png")]
    n = max(len(rows), 1)
    return {"n": len(rows), "defect_rate": round(sum(r["p_defect"] >= 0.5 for r in rows) / n, 4),
            "p_defect_mean": round(sum(r["p_defect"] for r in rows) / n, 4), "rows": rows, "judge": judge.model_id}
