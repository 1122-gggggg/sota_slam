"""Compare a fixed Gaussian bridge posterior with sequential integer gates."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
from time import perf_counter
import json
import numpy as np
from bridge_posterior import Bridge, coverage_band
from conditional import conditional_rule
from stress_check import wilson


def metrics(estimate, accept, true):
    errors = int(np.sum(accept & np.any(estimate != true, axis=1)))
    decisions = int(accept.sum())
    return dict(n=len(true), decisions=decisions, coverage=decisions/len(true),
                errors=errors, error_if_decided=errors/decisions if decisions else None,
                wilson95=wilson(errors, decisions))


def simulate(m, local, bridge, seed, delta, n=120000):
    model = Bridge(np.full(m, local), bridge)
    C = local**2*np.eye(m)+bridge**2
    tree = conditional_rule(C)
    raw = conditional_rule(C, tree=False)
    rng0, rng1 = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    # Calibration needs only a noise draw. Scores are invariant to integer shifts.
    noise = rng0.normal(0, local, (n,m)) + rng0.normal(0, bridge, (n,1))
    _, calibration = model.score(noise)
    floor = float(model.score(np.zeros(m))[1][0])
    band = coverage_band(calibration, delta=delta)
    if floor - band["numerical"] >= band["alpha"]:
        band.update(lower=0., upper=0., threshold=-1.)
    truth = rng1.integers(-2,3,(n,m))
    y = 4*truth + rng1.normal(0, local, (n,m)) + rng1.normal(0, bridge, (n,1))
    proposal, scores = model.score(y)
    # Under an identical acceptance rule, how often does the tree propose
    # the very same vector BEFORE its own gate? This measures proposal overlap,
    # not the performance of a separately calibrated tree.
    accepted = scores <= band["threshold"]
    tree_candidate, tree_yes = tree.decide(y)
    overlap = dict(both=int((accepted & tree_yes).sum()),
                   tree_only=int((~accepted & tree_yes).sum()),
                   posterior_only=int((accepted & ~tree_yes).sum()),
                   different_candidate_when_posterior_accepts=int(
                       (accepted & np.any(tree_candidate != proposal,axis=1)).sum()))
    report = dict(m=m, overlap=overlap, sigma=local, tau=bridge, seed=seed, grid=len(model.grid),
                  copies=model.copies, analytic_relative_bound=model.rel_bound,
                  floor=floor, band=band, tree=metrics(tree_candidate, tree_yes, truth),
                  direct=metrics(*raw.decide(y), truth),
                  pointwise=metrics(proposal, scores <= .01-band["numerical"], truth),
                  calibrated=metrics(proposal, scores <= band["threshold"], truth))
    print(f"m={m:2} sigma={local} tau={bridge} floor={floor:.5%} "
          f"opt=[{band['lower']:.2%}, {band['upper']:.2%}]")
    for key in ("tree", "direct", "pointwise", "calibrated"):
        r = report[key]
        print(f"  {key:12} coverage={r['coverage']:.3%} errors={r['errors']}/{r['decisions']}")
    return report


if __name__ == "__main__":
    start = perf_counter()
    settings = [(2,.65,1.), (3,.65,1.), (12,.65,.5), (12,.65,1.), (12,.65,1.2),
                (12,.85,1.2)]
    rows = [simulate(*args, seed=20270101+i, delta=.05/len(settings))
            for i,args in enumerate(settings)]
    path = Path(__file__).with_name("results") / "posterior.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{perf_counter()-start:.2f} s excluding imports")
