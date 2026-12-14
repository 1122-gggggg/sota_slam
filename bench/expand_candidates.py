"""Expand greedy NCC lists on a common grid. Recompute top 3 as an integrity check."""

import argparse

import cv2
import numpy as np

from review_pools import inputs, load_pool, POOLS


def ncc_peaks(left, right, bound, y, x, count=7):
    """Matched to stereo.proposals. 43 disparities suffice for seven greedy picks."""
    if min(int(x.min()) - 7, bound) < 7 * (count - 1) + 1:
        raise ValueError("Insufficient number of disparities for a common support")
    a, b = left.astype(np.float32), right.astype(np.float32)

    def avg(img):
        return cv2.blur(img, (9, 9))

    ma, mb = avg(a), avg(b)
    sa = np.sqrt(np.maximum(avg(a * a) - ma * ma, 0.0))
    sb = np.sqrt(np.maximum(avg(b * b) - mb * mb, 0.0))
    vol = np.full((len(y), bound), -2.0, np.float32)
    for d in range(bound):
        n = a.shape[1] - d
        c = avg(a[:, d:] * b[:, :n]) - ma[:, d:] * mb[:, :n]
        c /= np.maximum(sa[:, d:] * sb[:, :n], 1.0)
        valid = x >= d + 8
        vol[valid, d] = np.clip(c[y[valid], x[valid] - d], -1.0, 1.0)
    grid = np.arange(bound)
    results = []
    for _ in range(count):
        best = vol.argmax(1)
        if vol[np.arange(len(y)), best].min() <= -2:
            raise ArithmeticError("Not enough valid proposals")
        results.append(best)
        vol[np.abs(grid[None] - best[:, None]) < 4] = -2.0
    return np.stack(results, 1).astype(np.int16)


def build(ds):
    data = load_pool(ds, native=False)
    common = data["x"] >= 50
    results = []
    for i, (_, name, _, left, right, D, *_) in enumerate(inputs(ds)):
        assert name == data["names"][i]
        take = common & (data["pair"] == i)
        peaks = ncc_peaks(left, right, D, data["y"][take], data["x"][take])
        np.testing.assert_array_equal(np.sort(peaks[:, :3], axis=1), data["p"][take])
        results.append(peaks)
    np.save(POOLS / f"{ds}_peaks.npy", np.concatenate(results))
    print(ds, int(common.sum()), int((common & data["eligible"]).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", default="MEH")
    for pool_name in parser.parse_args().pools:
        build(pool_name)
