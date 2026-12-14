"""Build full-grid pools, keeping reference availability separate from scoring.

The original 42 scene caches supply training data and a cross-check on feature
order. The new cache retains *all* grid queries, including unlabelled pixels.
"""

# Set native thread limits before importing numerical packages.
# ruff: noqa: E402
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prepare_native import DATA, CACHE as NATIVE, COMMIT, DIGEST, rgb
from stereo import images, pfm, proposals
from strong import sgbm
from evaluate import cache, arrays

POOLS = cache / "review_pools"
MOBILE = DATA / "middlebury2021-all.zip"
MOBILE_SHA = "1b60af93fb33811236470c398ed705bd726f8eacb11507ac5d3b66ad8aea42bb"


def take_calib(raw):
    return dict(line.split("=", 1) for line in raw.decode().splitlines() if "=" in line)


def inputs(pools):
    if "M" in pools or "E" in pools:
        with ZipFile(DATA / "MiddEval3-data-Q.zip") as z:
            for ds, name, group, left, right, D, gt, valid in images():
                if ds not in pools:
                    continue
                raw = (
                    z.read(f"MiddEval3/trainingQ/{name}/calib.txt")
                    if ds == "M"
                    else (DATA / "eth" / name / "calib.txt").read_bytes()
                )
                yield ds, name, group, left, right, D, gt, valid == 255, float(take_calib(raw)["doffs"])
    if "H" in pools:
        with MOBILE.open("rb") as f:
            from hashlib import file_digest

            if file_digest(f, "sha256").hexdigest() != MOBILE_SHA:
                raise ValueError("Check the Mobile 2021 archive")
        with ZipFile(MOBILE) as z:
            for path in sorted(a for a in z.namelist() if a.endswith("/calib.txt")):
                folder = Path(path).parent
                calib = take_calib(z.read(path))
                D = (int(calib["ndisp"]) + 1) // 2
                left, right = [
                    cv2.cvtColor(
                        cv2.pyrDown(rgb(z.read(f"{folder.as_posix()}/im{j}.png"))), cv2.COLOR_RGB2GRAY
                    )
                    for j in (0, 1)
                ]
                gt = pfm(z.read(f"{folder.as_posix()}/disp0.pfm"))[::2, ::2] / 2
                # ladder1/2 have portrait raster dimensions despite calib.txt.
                if left.shape != gt.shape or sorted(left.shape) != [540, 960]:
                    raise ValueError(folder)
                yield (
                    "H",
                    "mobile_" + folder.name,
                    re.sub(r"\d+$", "", folder.name),
                    left,
                    right,
                    D,
                    gt,
                    np.isfinite(gt),
                    float(calib["doffs"]) / 2,
                )


def model_for_pool(ds):
    info, X, y, _, scene, _ = arrays()
    training = np.array([r["ds"] != ds for r in info])[scene]
    X = np.column_stack([X, np.load(cache / "sgbm.npy")])
    model = HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=15,
        early_stopping=False,
        learning_rate=0.1,
        l2_regularization=1.0,
        random_state=77,
    )
    model.fit(X[training], y[training])
    return model


def edge_mask(gt):
    # Evaluation only. Require support at the center and at least 9/25 valid
    # neighbors, including the center. The disparity range must exceed 2 px.
    valid = np.isfinite(gt)
    kernel = np.ones((5, 5), np.uint8)
    count = cv2.boxFilter(valid.astype(np.float32), -1, (5, 5), normalize=False)
    top = cv2.dilate(np.where(valid, gt, -1e6), kernel)
    bottom = cv2.erode(np.where(valid, gt, 1e6), kernel)
    return valid & (count >= 9) & (top - bottom > 2.0)


def build(ds):
    model = model_for_pool(ds)
    names, groups, records = [], [], []
    for _, name, group, left, right, D, gt, mask, offset in inputs(ds):
        y, x, peaks, _, X = proposals(left, right, D)
        a, b = sgbm(left, right, D)
        q = a[y, x]
        back = b[y[:, None], x[:, None] - peaks]
        extra = np.column_stack([q, q < 0, np.abs(peaks - q[:, None]), np.abs(peaks - back), back < 0])
        proba = model.predict_proba(np.column_stack([X, extra]))[:, :3]
        # Form proposals and scores first. Eligibility is used only in the audit/evaluation.
        truth = gt[y, x]
        eligible = mask[y, x] & np.isfinite(truth)
        dist = np.abs(peaks - truth[:, None])
        label = np.where(dist.min(1) <= 1.0, dist.argmin(1), 3)
        label[~eligible] = -1
        if ds in ("M", "E"):
            with np.load(cache / f"{name}.npz") as ref:
                for key, vec in (("x", x), ("y", y), ("p", peaks), ("truth", truth), ("label", label)):
                    np.testing.assert_array_equal(ref[key], vec[eligible])
        records.append(
            dict(
                x=x,
                y=y,
                p=peaks,
                truth=truth,
                eligible=eligible,
                label=label,
                edge=edge_mask(gt)[y, x],
                pair=np.full(len(y), len(names), np.int16),
                offset=np.full(len(y), offset),
                sg=proba,
            )
        )
        names.append(name)
        groups.append(group)
        print(ds, name, len(y), int(eligible.sum()), flush=True)
    assert len(names) == {"M": 15, "E": 27, "H": 24}[ds]
    pool = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    if ds in ("M", "E"):
        ref = np.load(cache / f"strong{ds}.npy")[:, :3]
        np.testing.assert_allclose(pool["sg"][pool["eligible"]], ref, rtol=0, atol=1e-14)
    POOLS.mkdir(exist_ok=True)
    path = POOLS / f"{ds}.npz"
    np.savez_compressed(path, names=names, groups=groups, **pool)
    print(path.name, sha256(path.read_bytes()).hexdigest(), flush=True)


def load_pool(ds, native=True):
    with np.load(POOLS / f"{ds}.npz") as f:
        p = dict(f)
    if not native:
        return p
    disp, conf, visible = [], [], []
    for i, name in enumerate(p["names"]):
        take = p["pair"] == i
        coords = p["y"][take], p["x"][take]
        with np.load(NATIVE / f"{name}.npz") as pred:
            if str(pred["model"]) != DIGEST or str(pred["revision"]) != COMMIT:
                raise ValueError("Inconsistent native checkpoint")
            for key, dst in (("disp", disp), ("conf", conf), ("visible", visible)):
                dst.append(pred[key][coords])
    for key, arr in (("disp", disp), ("conf", conf), ("visible", visible)):
        p[key] = np.concatenate(arr).astype(np.float64)
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", default="MEH")
    for pool_name in parser.parse_args().pools:
        build(pool_name)
