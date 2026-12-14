import json
from math import exp
from pathlib import Path
import sys
import unittest

import numpy as np
import pymupdf
from scipy.stats import binom, hypergeom

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "bench"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import bridge  # noqa: E402
import exact_gate  # noqa: E402
import external_baselines as ext  # noqa: E402


class PaperVerificationTests(unittest.TestCase):
    def test_exact_gate_enclosure(self):
        res = exact_gate.check()
        self.assertEqual(res["lower"], "0.30837412618")
        self.assertEqual(res["upper"], "0.30837412642")
        saved = json.loads((ROOT / "results/exact_gate.json").read_text(encoding="utf-8"))
        self.assertEqual(res, saved)

    def test_shared_confidence_obstruction_and_population_lp(self):
        sd = 0.34
        bound = 1.0 - 1.0 / sum(exp(-(l * l) / (2.0 * sd * sd)) for l in (-1, 0, 1))
        self.assertGreater(bound, 0.0257)
        self.assertLess(bound, 0.0258)

        P = bridge.table(sd)
        group = np.ones(3)
        shared_val = bridge.solve3((P, P, group, group), True)[1]
        separate_val = bridge.solve3((P, P, group, group), False)[1]
        self.assertEqual(shared_val, 0.0)
        self.assertGreater(separate_val, 0.3083)
        self.assertLess(separate_val, 0.308375)

        saved = json.loads((BENCH / "results/bridge.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["shared"], 0.0)
        self.assertAlmostEqual(saved["separate"], separate_val, places=10)

    def test_audit_certificate_on_frontier_runs(self):
        rows = json.loads((BENCH / "results/frontier.json").read_text(encoding="utf-8"))
        prefix_rows = [r for r in rows if r["version"] == "prefix"]
        self.assertGreater(len(prefix_rows), 0)
        tol = 1e-7
        for r in prefix_rows:
            self.assertFalse(r["violated"])
            self.assertFalse(r.get("lower_failure", False))
            self.assertFalse(r.get("outer_failure", False))
            self.assertLessEqual(r["lower"], r["mincov"] + tol)
            self.assertLessEqual(r["lower"], r["oracle"] + tol)
            self.assertLessEqual(r["oracle"], r["upper"] + tol)

    def test_key_paper_metrics_and_pdfs(self):
        diag = json.loads((BENCH / "results/diagnostics.json").read_text(encoding="utf-8"))
        for ds, shared_exp, free_exp, matched_exp, diff_exp in [
            ("M", 22.01, 34.00, 29.32, 7.31),
            ("E", 49.35, 57.01, 55.33, 5.98),
        ]:
            sh = np.array([r["mincov"] for r in diag if r["ds"] == ds and r["rule"] == "shared"])
            fr = np.array([r["mincov"] for r in diag if r["ds"] == ds and r["rule"] == "free"])
            ma = np.array([r["mincov"] for r in diag if r["ds"] == ds and r["rule"] == "matched"])
            self.assertEqual(len(sh), 20)
            self.assertAlmostEqual(100.0 * float(np.mean(sh)), shared_exp, places=2)
            self.assertAlmostEqual(100.0 * float(np.mean(fr)), free_exp, places=2)
            self.assertAlmostEqual(100.0 * float(np.mean(ma)), matched_exp, places=2)
            self.assertAlmostEqual(100.0 * float(np.mean(ma - sh)), diff_exp, places=2)

        fm = json.loads((BENCH / "results/frontier_mean.json").read_text(encoding="utf-8"))
        row_m = next(
            r for r in fm
            if r["target"] == "M" and r["scorer"] == "SG+Learned" and r["audit"] == 0.5
            and r["alpha"] == 0.1 and r["beta"] == 0.1 and not r["shared"] and r["version"] == "prefix"
        )
        self.assertAlmostEqual(100.0 * row_m["lower"], 29.23, places=2)
        self.assertAlmostEqual(100.0 * row_m["mincov"], 34.00, places=2)
        self.assertAlmostEqual(100.0 * row_m["oracle"], 40.08, places=2)
        self.assertAlmostEqual(100.0 * row_m["upper"], 54.05, places=2)

        sm = json.loads((BENCH / "results/summary.json").read_text(encoding="utf-8"))
        tr_m = next(
            r for r in sm
            if r["ds"] == "M" and r["protocol"] == "transfer" and r["alpha"] == 0.1 and r["method"] == "Learned state"
        )
        self.assertAlmostEqual(100.0 * tr_m["mincov"], 54.57, places=2)
        self.assertAlmostEqual(100.0 * tr_m["null"], 11.09, places=2)

        main_pdf = pymupdf.open(str(ROOT / "paper/main.pdf"))
        self.assertEqual(len(main_pdf), 9)
        page8_text = main_pdf[7].get_text()
        self.assertIn("Discussion and conclusion", page8_text)
        self.assertIn("downstream geometry.", page8_text)
        page9_lines = [ln.strip() for ln in main_pdf[8].get_text().splitlines() if ln.strip()]
        ref_idx = next(i for i, ln in enumerate(page9_lines) if ln == "References")
        self.assertLessEqual(ref_idx, 5)
        self.assertNotIn("Discussion and conclusion", main_pdf[8].get_text())
        self.assertNotIn("Limits of transfer", main_pdf[8].get_text())

        supp_pdf = pymupdf.open(str(ROOT / "paper/supplement.pdf"))
        self.assertEqual(len(supp_pdf), 8)
        self.assertIn("Dataset construction", supp_pdf[2].get_text())
        self.assertIn("Reproducibility guide", supp_pdf[3].get_text())
        self.assertIn("Full audit-fraction sweep", supp_pdf[6].get_text())

    def test_cp_and_wsr_exact_guarantees(self):
        eta = 0.01
        for p in (0.10, 0.50):
            a_grid = np.arange(0, 121)
            lo = ext.cp_lower_vec(a_grid, p, eta)
            hi = ext.cp_upper_vec(a_grid, p, eta)
            for M in range(0, 121):
                pmf = binom.pmf(a_grid[: M + 1], M, p)
                rem = M - a_grid[: M + 1]
                self.assertLessEqual(float(np.sum(pmf[rem < lo[: M + 1]])), eta + 1e-12)
                self.assertLessEqual(float(np.sum(pmf[rem > hi[: M + 1]])), eta + 1e-12)

        N, M, t = 40, 17, 12
        for a in range(max(0, t - (N - M)), min(M, t) + 1):
            r_cur = exp(-ext.log_hypergeom_pmf(np.array([a]), N, np.array([M]), t)[0]) / (t + 1)
            p_one = (M - a) / (N - t)
            r_next1 = exp(-ext.log_hypergeom_pmf(np.array([a + 1]), N, np.array([M]), t + 1)[0]) / (t + 2) if p_one > 0 else 0.0
            r_next0 = exp(-ext.log_hypergeom_pmf(np.array([a]), N, np.array([M]), t + 1)[0]) / (t + 2) if p_one < 1 else 0.0
            self.assertAlmostEqual((p_one * r_next1 + (1.0 - p_one) * r_next0) / r_cur, 1.0, places=12)

    def test_external_baselines_invariants(self):
        summary = json.loads((BENCH / "results/external_mean.json").read_text(encoding="utf-8"))
        rows = summary["rows"]
        cert_methods = ("LTT-FST", "LTT-Holm", "CP-Holm-3D-21", "CP-Holm-3D-201", "WSR-PPR", "Ours-Matched", "Ours-Slotwise")
        ext_methods = ("LTT-FST", "LTT-Holm", "CP-Holm-3D-21", "CP-Holm-3D-201", "WSR-PPR", "Kalan-CC")

        for r in rows:
            if r["method"] in cert_methods:
                self.assertEqual(r["fail"], 0, msg=f"Unexpected violation in {r}")
                self.assertEqual(r["lower_fail"], 0, msg=f"Lower bound violation in {r}")

        settings = sorted({(r["target"], r["scorer"], r["audit"]) for r in rows})
        self.assertEqual(len(settings), 14)
        for ds, sc, p in settings:
            sub = {r["method"]: r for r in rows if r["target"] == ds and r["scorer"] == sc and r["audit"] == p}
            ours = sub["Ours-Slotwise"]
            for m in ext_methods:
                self.assertGreater(ours["mincov"], sub[m]["mincov"], msg=f"C failed for {(ds, sc, p, m)}")
                if sc in ("SG", "HIT"):
                    self.assertGreater(ours["lower"], sub[m]["lower"], msg=f"v- failed for {(ds, sc, p, m)}")

        le = summary["label_efficiency"]
        self.assertEqual(le["M"]["Ours-Slotwise"], 15702)
        self.assertEqual(le["M"]["CP-Holm-3D-201"], 36637)
        self.assertEqual(le["M"]["WSR-PPR"], 36637)
        self.assertEqual(le["E"]["Ours-Slotwise"], 29976)
        self.assertEqual(le["E"]["CP-Holm-3D-201"], 52458)
        self.assertEqual(le["E"]["WSR-PPR"], 52458)

        kalan_m10 = next(r for r in rows if r["target"] == "M" and r["scorer"] == "SG" and r["audit"] == 0.1 and r["method"] == "Kalan-CC")
        self.assertEqual(kalan_m10["fail"], 17)
        self.assertGreater(kalan_m10["risk"], 0.80)


if __name__ == "__main__":
    unittest.main()
