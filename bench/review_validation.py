"""Frozen-configuration public follow-up and new audit masks on old images."""

import argparse
from zipfile import ZipFile
import cv2
import numpy as np

from prepare_native import THIRD, pairs
from expand_candidates import ncc_peaks
from review_pools import POOLS
from review_controls import write_json
from pooled_odds import run
from ambiguity import observations


def prepare():
    # Grayscale conversion after RGB decode. This archive lacks dmin.
    subset = []
    with ZipFile(THIRD) as z:
        for i, (name, left, right) in enumerate(pairs("T")):
            h, w = left.shape[:2]
            rows, cols = np.mgrid[9 : h - 9 : 6, 48 : w - 9 : 6]
            y, x = rows.ravel(), cols.ravel()
            common = x >= 50
            a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right))
            peaks = ncc_peaks(a, b, 96, y[common], x[common])
            ref = z.read(name.removeprefix("third_") + "/disp1.png")
            gt = cv2.imdecode(np.frombuffer(ref, np.uint8), cv2.IMREAD_UNCHANGED)
            if gt.shape != (h, w) or gt.dtype != np.uint8:
                raise ValueError(name)
            subset.append(
                dict(
                    pair=np.full(len(y), i),
                    x=x,
                    y=y,
                    truth=gt[y, x] / 3.0,
                    eligible=gt[y, x] > 0,
                    peaks=peaks,
                    name=name,
                )
            )
    if len(subset) != 21:
        raise ValueError("Missing images")
    POOLS.mkdir(exist_ok=True)
    data = {key: np.concatenate([r[key] for r in subset]) for key in subset[0] if key != "name"}
    np.save(POOLS / "T_peaks.npy", data.pop("peaks"))
    np.savez_compressed(POOLS / "T.npz", names=[r["name"] for r in subset], **data)
    info = dict(pairs=len(subset))
    for k in (3, 5, 7):
        y, _, _ = observations("T", k)
        info.update(grid=len(y), eligible=int((y >= 0).sum()))
        info[f"counts_{k}"] = np.bincount(y[y >= 0], minlength=k + 1).tolist()
    write_json("third_pool.json", info)
    print(info, flush=True)


def main(save):
    prepare()
    rows, summary = [], []
    for k in (3, 5, 7):
        r, s = run("T", k)
        rows.extend(r)
        summary.extend(s)
    write_json("third.json", summary)
    if save:
        write_json("third_splits.json", rows)
    rows, summary = [], []
    for ds, k, p in (("E", 5, 0.1), ("E", 7, 0.5), ("M", 7, 0.05), ("E", 7, 0.1)):
        r, s = run(ds, k, [p], [0.1], 100, 88200)
        rows.extend(r)
        summary.extend(s)
    write_json("fresh.json", summary)
    if save:
        write_json("fresh_splits.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-splits", action="store_true")
    main(parser.parse_args().save_splits)
