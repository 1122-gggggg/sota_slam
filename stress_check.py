"""Independent replicates and deliberate model mismatch. No parameter fitting."""
from lattice_check import conditional_rule, np, json, Path, perf_counter
from math import sqrt
from conditional import bounded_bridge_rule


def wilson(errors, n):
    if not n:
        return None
    z = 1.959963984540054
    p = errors / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [max(0., c-h), min(1., c+h)]


def stress(tau, seed, batches=50, size=20000):
    m, sigma = 12, .15
    rng = np.random.default_rng(seed)
    def covariance(scale):
        return np.eye(m)*sigma**2 + np.ones((m,m))*(scale*tau)**2
    designs = [
        ('calibrated', 4., 1.), ('bridge_20pct_low', 4., .8),
        ('period_5pct_low', 3.8, 1.), ('period_5pct_high', 4.2, 1.)]
    rules = [(label, conditional_rule(covariance(scale), period=period))
             for label, period, scale in designs]
    # Same fixed upper bound at both noise levels.
    rules.append(("bounded_1.2", bounded_bridge_rule(np.eye(m)*sigma**2, 1.2)))
    totals = {label: [0, 0] for label, _ in rules}
    for _ in range(batches):
        k = rng.integers(-2, 3, (size, m))
        y = 4*k + rng.normal(0, tau, (size, 1)) + rng.normal(0, sigma, (size, m))
        for label, rule in rules:
            p, mask = rule.decide(y)
            totals[label][0] += int(mask.sum())
            totals[label][1] += int((mask & np.any(p != k, axis=1)).sum())
    rows = []
    for label, rule in rules:
        d, e = totals[label]
        rows.append(dict(label=label, seed=seed, tau=tau, n=batches*size, decisions=d,
                         coverage=d/(batches*size), errors=e, conditional=e/d if d else None,
                         wilson95=wilson(e,d)))
        print(label, rows[-1])
    return rows


if __name__ == "__main__":
    start = perf_counter()
    rows = stress(1., 90201) + stress(1.2, 90202)
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "stress.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{perf_counter()-start:.2f} s excluding imports")
