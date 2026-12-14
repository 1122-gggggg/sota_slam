"""Cache frozen S2M2-S predictions at the benchmark scales without reading labels.

Use a separate CPU PyTorch environment and the authors' checkout. See ICCV_REVIEW.md.
No model weights or third-party source are distributed with this repository.
"""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache" / "s2m2_s"
COMMIT = "cbb5d169981e3086be1f959db5a8a0f139adcb17"
DIGEST = "93f7177d8159d6666506df3abb0cdd75473614fab0e39f25e397acade0f9e241"
THIRD = DATA / "middlebury2006-third.zip"
THIRD_SHA = "d09a8f6a63cd85a0baf7df48353087f447d3b1a4b40824d95cbd043ac555e665"


def rgb(buf):
    bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def pairs(pools):
    if "T" in pools:
        if hashlib.sha256(THIRD.read_bytes()).hexdigest() != THIRD_SHA:
            raise ValueError("Unexpected 2006 archive")
        with ZipFile(THIRD) as z:
            for path in sorted(x for x in z.namelist() if x.endswith("/view1.png")):
                scene = path.split("/")[0]
                yield "third_" + scene, *(rgb(z.read(f"{scene}/view{j}.png")) for j in (1, 5))
    if "M" in pools:
        with ZipFile(DATA / "MiddEval3-data-Q.zip") as z:
            for left in sorted(x for x in z.namelist() if x.endswith("/im0.png") and "trainingQ/" in x):
                yield Path(left).parent.name, rgb(z.read(left)), rgb(z.read(left[:-5] + "1.png"))
    if "E" in pools:
        for folder in sorted((DATA / "eth").iterdir()):
            if (folder / "im0.png").exists():
                yield folder.name, *(rgb((folder / f"im{i}.png").read_bytes()) for i in (0, 1))
    if "H" in pools:
        # pyrDown centers half-scale pixels at even coordinates in the original.
        with ZipFile(DATA / "middlebury2021-all.zip") as z:
            for path in sorted(x for x in z.namelist() if x.endswith("/im0.png")):
                name = "mobile_" + Path(path).parent.name
                yield name, *(cv2.pyrDown(rgb(z.read(path[:-5] + f"{j}.png"))) for j in (0, 1))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT.parent / "tmp" / "iccv" / "s2m2")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--pools", default="MEH", help="M=Middlebury v3 Q, E=ETH3D, H=Mobile 2021 half, T=2006 third"
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--coarse", action="store_true", help="Additional factor-two pyramid for the scale check"
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f"Use S2M2 revision {COMMIT} for reproducibility")
    weights = DATA / "CH128NTR1.pth"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected S2M2-S checkpoint")
    sys.path.insert(0, str(repo / "src"))
    from s2m2.core.model.s2m2 import S2M2
    from s2m2.core.utils.image_utils import image_crop, image_pad

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    model = S2M2(
        feature_channels=128, dim_expansion=1, num_transformer=1, use_positivity=True, refine_iter=3
    )
    state = torch.load(weights, weights_only=True, map_location="cpu")["state_dict"]
    missing, extra = model.load_state_dict(state, strict=False)
    # The official release contains unused auxiliary layers. Never allow missing model weights.
    allowed = ("feature_flow_attn.", "upsample_mask_4x.", "disp_init.layer_norm1.")
    if missing or len(extra) != 14 or any(not key.startswith(allowed) for key in extra):
        raise ValueError((missing, extra))
    model.eval()
    target = CACHE / "coarse" if args.coarse else CACHE
    target.mkdir(parents=True, exist_ok=True)
    print(torch.__version__, "CPU float32", revision, "unused tensors", len(extra), flush=True)
    for name, left, right in pairs(args.pools):
        path = target / f"{name}.npz"
        if args.coarse:
            left, right = cv2.pyrDown(left), cv2.pyrDown(right)
        if left.shape != right.shape:
            raise ValueError(name)
        source = hashlib.sha256(left.tobytes() + right.tobytes()).hexdigest()
        if path.exists() and not args.refresh:
            with np.load(path) as saved:
                if (
                    str(saved["source"]) == source
                    and str(saved["model"]) == DIGEST
                    and str(saved["revision"]) == COMMIT
                    and saved["disp"].shape == left.shape[:2]
                ):
                    continue
        start = time.perf_counter()
        with torch.inference_mode():
            inputs = [
                image_pad(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0), 32) for im in (left, right)
            ]
            outputs = model(*inputs)
            disp, visible, conf = [image_crop(o, left.shape[:2])[0, 0].cpu().numpy() for o in outputs]
        if not all(a.shape == left.shape[:2] and np.isfinite(a).all() for a in (disp, visible, conf)):
            raise ValueError(name)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            disp=disp,
            visible=visible,
            conf=conf,
            source=source,
            model=DIGEST,
            revision=COMMIT,
            torch_version=str(torch.__version__),
        )
        tmp.replace(path)
        print(
            name,
            left.shape[:2],
            round(float(np.median(disp)), 2),
            round(float(conf.mean()), 3),
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
