"""Data-free mathematical checks for the additional stereo analysis."""

import gzip
import itertools
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent
BENCH = HERE / "bench"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import ambiguity as pf  # noqa: E402
import bridge  # noqa: E402
import pooled_odds as odds  # noqa: E402
import review_controls as rc  # noqa: E402
import score_limit as sl  # noqa: E402


class SpectralTests(unittest.TestCase):
    def test_column_products(self):
        rng = np.random.default_rng(274)
        for k in (2, 3, 4):
            for _ in range(8):
                C = [rng.uniform(0.1, 0.9, size=(k, 3)) for _ in range(k)]
                for i, b in enumerate(C):
                    b[i] = 0.0
                lo, hi = pf.spectral_bounds(C)
                rho = min(
                    max(abs(np.linalg.eigvals(np.column_stack(cols))))
                    for cols in itertools.product(*(b.T for b in C))
                )
                v = rho / (1 + rho)
                self.assertLessEqual(lo, v + 1e-10)
                self.assertLessEqual(v, hi + 1e-10)
                self.assertLess(hi - lo, 1e-8)
        self.assertEqual(pf.spectral_bounds([np.empty((2, 0)), np.ones((2, 1))]), (1.0, 1.0))
        self.assertEqual(pf.spectral_bounds([np.zeros((2, 1)), np.array([[1.0], [0.0]])]), (0.0, 0.0))

    def test_population_lp(self):
        np.testing.assert_allclose(sl.table(1), bridge.table(), atol=1e-14)
        self.assertAlmostEqual(sl.grid_value(1), 0.3083110167, places=8)
        for L in (1, 2, 3):
            rho = sl.threshold(L, radius=0.005)
            self.assertLess(sl.threshold(L), rho)
            self.assertLess(sl.grid_value(L, rho - 0.0001), 1e-7)
            self.assertGreater(sl.grid_value(L, rho + 0.0001), 1e-7)
            wit = sl.warped_witness(L)
            self.assertGreater(wit["mincov"], 0)
            self.assertLess(wit["risk"], 0.01)
            self.assertLessEqual(max(wit["thinning"]), 1.0 + 1e-12)


class AuditTests(unittest.TestCase):
    def test_wealth_and_risk_implication(self):
        # Exhaust all masks of a fixed tag sequence, including h=infinity.
        tags = np.array([1, 1, 1, 0, 1, 0, 1, 1], bool)
        masks = np.array(list(itertools.product([0, 1], repeat=len(tags))), bool)
        for p in [0.02, 0.37, 0.8]:
            prob = np.prod(np.where(masks, p, 1 - p), axis=1)
            h = np.array([0.25, 1.0, 4.0, np.inf])
            g = -np.log(1.0 - p + p * np.exp(-h))
            for theta in [0.01, 0.15, 2.0]:
                b = np.log((1 - (1 - p) * np.exp(-g * theta)) / p)
                # Wealth from multiplying the actual four one-step factors.
                factors = np.where(
                    tags[None, :, None],
                    np.where(masks[:, :, None], np.exp(b), np.exp(-g * theta)),
                    np.where(masks[:, :, None], np.exp(g - h), np.exp(g)),
                )
                wealth = factors.cumprod(1)
                np.testing.assert_allclose(np.einsum("a,abc->bc", prob, wealth), 1.0, atol=1e-12)
                mix = wealth @ np.array([0.15, 0.2, 0.25, 0.4])
                D = (masks & tags).cumsum(1)
                E = (masks & ~tags).cumsum(1)
                result = np.exp(odds.test_odds(D, E, p, np.full((1, len(masks)), theta))[0])
                violate = (~tags).cumsum() - E > theta * (tags.cumsum() - D)
                self.assertTrue(np.all(result[violate] <= mix[violate] + 1e-10))
                crossed = np.any(violate & (result >= 4.0), axis=1)
                self.assertLessEqual(prob[crossed].sum(), 0.25 + 1e-12)

    def test_masked_risk_and_deferral(self):
        T = np.zeros((4, 3))
        N = np.full(4, 100)
        self.assertIsNone(odds.outcome(T, N, 0, 0.1)["risk"])
        T[0, 1] = 2
        self.assertTrue(odds.outcome(T, N, 0, 0.1)["fail"])
        a = np.zeros((4, 3, 5))
        n = np.zeros(4)
        _, x, v = odds.choose_direct(a, n, 0.1, np.ones((1, 3)), 0.1)
        self.assertEqual(x.sum() + v, 0.0)

    def test_nested_intersection_and_deterministic_optimum(self):
        rng = np.random.default_rng(8)
        m = 6
        for _ in range(12):
            raw = rng.integers(0, 7, size=(4, 3, m - 1))
            ix = np.arange(3)
            raw[ix, ix] += rng.integers(8, 60, size=(3, m - 1))
            table = np.pad(raw[:, :, ::-1].cumsum(2)[:, :, ::-1], ((0, 0), (0, 0), (0, 1))).astype(float)
            n = table[:, :, 0].sum(1)
            box = (np.maximum(0, table - 3), table + 2 * (table > 0), n - 2, n + 4)
            lo, hi, nl, nh = rc.tighten(box, table.sum(0))
            for x, y in [(lo, table), (table, hi), (nl, n), (n, nh), (box[0], lo), (hi, box[1])]:
                self.assertTrue(np.all(x <= y + 1e-12))
            floor = lo[ix, ix] / nh[:3, None]
            gain = table[:3].sum(0)
            gain = gain - gain[:, 3, None]
            best, guarded = 0.0, 0.0
            for cuts in itertools.product(range(m), repeat=3):
                x = lo[:, ix, cuts]
                u = hi[:, ix, cuts]
                if (
                    np.any(u[:3].sum(1) - u.diagonal() > 0.25 * x.diagonal() + 1e-9)
                    or u[3].sum() > 0.65 * nl[3]
                ):
                    continue
                best = max(best, min(x[:3].sum(1) / nh[:3]))
                if gain[ix, cuts].sum() >= 0:
                    guarded = max(guarded, min(floor[ix, cuts]))
            b = (lo, hi, nl, nh)
            self.assertAlmostEqual(rc.cut3(b, 0.2, 0.65)[1], best)
            self.assertAlmostEqual(
                rc.cut3(b, 0.2, 0.65, floors=floor, gain=gain, preserve=True)[1], guarded
            )
            w, v = pf.mix(b, 0.2, 0.65)
            lexical, v2 = rc.refine_average(b, v, 0.2, 0.65)
            self.assertAlmostEqual(v, v2, places=7)
            self.assertGreaterEqual((lo[:3] * (lexical - w)[None]).sum(), -1e-6)

    def test_saved_summaries_include_zeros(self):
        for name in ("third", "fresh", "odds"):
            base = BENCH / "results" / "review"
            keys = ("ds", "p", "k", "alpha", "method")
            groups = {}
            with gzip.open(base / (name + "_splits.json.gz"), "rt") as f:
                for r in json.load(f):
                    groups.setdefault(tuple(r[k] for k in keys), []).append(r)
            for g in json.loads((base / (name + ".json")).read_text()):
                subset = groups.pop(tuple(g[k] for k in keys))
                self.assertEqual(len({r["seed"] for r in subset}), g["repeats"])
                for key in ("mincov", "mincorrect", "lower", "pixel_yield", "acceptance"):
                    self.assertAlmostEqual(g[key], np.mean([r[key] for r in subset]), places=10)
                self.assertEqual(g["positive"], sum(r["lower"] > 1e-8 for r in subset))
                self.assertEqual(g["risk_defined"], sum(r["risk"] is not None for r in subset))
                self.assertEqual(g["fail"], sum(r["fail"] for r in subset))
                self.assertEqual(g["lower_fail"], sum(r["lower_fail"] for r in subset))
            self.assertFalse(groups)


class RevisedManuscriptTests(unittest.TestCase):
    def test_compiled_pdfs_and_page_budget(self):
        paper_dir = HERE / "review" / "paper"
        main_pdf = paper_dir / "main.pdf"
        supp_pdf = paper_dir / "supplement.pdf"
        self.assertTrue(main_pdf.is_file())
        self.assertTrue(supp_pdf.is_file())
        with pymupdf.open(main_pdf) as doc:
            self.assertEqual(len(doc), 9)
            for page in doc:
                self.assertNotIn("??", page.get_text())
            p8 = doc[7].get_text()
            p9_lines = [
                ln.strip()
                for ln in doc[8].get_text().splitlines()
                if ln.strip()
                and not ln.strip().isdigit()
                and "ICCV" not in ln
                and "#*****" not in ln
            ]
            self.assertIn("Limitations.", p8)
            self.assertNotIn("Limitations.", doc[8].get_text())
            self.assertEqual(p9_lines[0], "References")
        with pymupdf.open(supp_pdf) as doc:
            self.assertGreaterEqual(len(doc), 6)
            for page in doc:
                self.assertNotIn("??", page.get_text())

    def test_manuscript_numbers_match_review_json(self):
        rev = BENCH / "results" / "review"
        paper_dir = HERE / "review" / "paper"
        exp_tex = (paper_dir / "experiments.tex").read_text(encoding="utf-8")
        theory_tex = (paper_dir / "theory.tex").read_text(encoding="utf-8")

        third = {
            (r["k"], r["p"], r["alpha"], r["method"]): r
            for r in json.loads((rev / "third.json").read_text(encoding="utf-8"))
        }
        self.assertIn(f"{100 * third[(5, 0.1, 0.1, 'pooled')]['mincorrect']:.2f}", exp_tex)
        self.assertIn(f"{100 * third[(5, 0.1, 0.1, 'odds-menu')]['mincorrect']:.2f}", exp_tex)

        odds_rows = {
            (r["ds"], r["k"], r["p"], r["alpha"], r["method"]): r
            for r in json.loads((rev / "odds.json").read_text(encoding="utf-8"))
        }
        self.assertIn(f"{100 * odds_rows[('E', 5, 0.1, 0.1, 'odds-menu')]['mincorrect']:.2f}", exp_tex)
        self.assertIn(f"{100 * odds_rows[('M', 7, 0.1, 0.1, 'odds-menu')]['mincorrect']:.2f}", exp_tex)

        proposals = {
            (r["ds"], r["method"], r["p"], r["rule"]): r
            for r in json.loads((rev / "proposals.json").read_text(encoding="utf-8"))
        }
        self.assertIn(f"{100 * proposals[('E', 'S2-nearest', 0.1, 'lex')]['mincov']:.2f}", exp_tex)

        controls = {
            (r["ds"], r["p"], r["bound"], r["rule"]): r
            for r in json.loads((rev / "controls.json").read_text(encoding="utf-8"))
        }
        self.assertIn(f"{100 * controls[('M', 0.1, 'cp', 'separate')]['lower']:.2f}", exp_tex)

        score_lim = json.loads((rev / "score_limit.json").read_text(encoding="utf-8"))
        l1 = next(row for row in score_lim["results"] if row["L"] == 1)
        l2 = next(row for row in score_lim["results"] if row["L"] == 2)
        self.assertIn(f"{100 * l2['infimum']:.4f}", theory_tex)
        self.assertIn(f"{100 * l1['grid_value']:.4f}", theory_tex)


if __name__ == "__main__":
    unittest.main()
