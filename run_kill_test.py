"""
Kill-Test Runner for Direction A:
Compares GNC-GM, PCM (greedy), and a local IPC proxy under:
  (1) Random Outliers (standard RPGO benchmark assumption)
  (2) Lattice-Shifted Structured Outliers in a Degenerate Corridor/Warehouse

Outputs:
  - Console markdown summary table
  - JSON results artifact (`results/kill_test_results.json`)
  - Self-contained SVG plot (`results/kill_test_curve.svg`)
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

from graph import generate_warehouse_graph
from inject import inject_lattice_outliers, inject_random_outliers
from metrics import compute_ambiguity_spectrum, evaluate_solution
from solvers import solve_gnc_gm, solve_l2, solve_ours_spec_mh, solve_pcm, solve_taco_ipc


SOLVERS = {
    "L2": solve_l2,
    "GNC-GM": solve_gnc_gm,
    "PCM": solve_pcm,
    "IPC-proxy": solve_taco_ipc,
    "MH-proxy": solve_ours_spec_mh,
}


def run_sweep(
    ratios: List[float],
    n_trials: int = 12,
    degeneracy_anisotropy: float = 5.0,
    ate_thres: float = 0.50,
) -> Dict:
    if n_trials < 1 or not np.isfinite(degeneracy_anisotropy) or degeneracy_anisotropy < 1:
        raise ValueError("Expected trials >= 1 and finite anisotropy >= 1")
    results: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        mode: {
            solver: {"success": [], "ate_mean": [], "ate_median": [], "fpr": [], "recall": []}
            for solver in SOLVERS
        }
        for mode in ("random", "structured")
    }
    ambiguity_probe = {"inlier": [], "random_outlier": [], "structured_outlier": []}

    realized = []
    for ratio in ratios:
        for mode in ("random", "structured"):
            per_solver_succ = {s: [] for s in SOLVERS}
            per_solver_ate = {s: [] for s in SOLVERS}
            per_solver_recall = {s: [] for s in SOLVERS}
            per_solver_fpr = {s: [] for s in SOLVERS}

            for trial in range(n_trials):
                seed = 1000 + trial * 37
                base_graph = generate_warehouse_graph(
                    degeneracy_anisotropy=degeneracy_anisotropy,
                    seed=seed,
                )
                if mode == "random":
                    g = inject_random_outliers(base_graph, ratio, seed=seed + 1)
                else:
                    g = inject_lattice_outliers(base_graph, ratio, lattice_shift_xy=(4., 0.), seed=seed + 2)

                if trial == 0 and mode == "random":
                    realized.append(100 * sum(e.is_outlier for e in g.loop_edges) / len(g.loop_edges))

                # Probe weak-mode ambiguity at 40% outlier ratio
                if abs(ratio - 0.40) < 1e-6 and trial < 5:
                    scores, _ = compute_ambiguity_spectrum(g, nullspace_dim=9)
                    for e, sc in zip(g.loop_edges, scores):
                        if not e.is_outlier:
                            ambiguity_probe["inlier"].append(float(sc))
                        elif mode == "random":
                            ambiguity_probe["random_outlier"].append(float(sc))
                        else:
                            ambiguity_probe["structured_outlier"].append(float(sc))

                for s_name, solver_fn in SOLVERS.items():
                    res = solver_fn(g)
                    m = evaluate_solution(g, res.poses, res.loop_weights, ate_success_thres=ate_thres)
                    per_solver_succ[s_name].append(100.0 if m.success else 0.0)
                    per_solver_ate[s_name].append(m.ate_rmse)
                    per_solver_recall[s_name].append(100.0 * m.inlier_recall)
                    per_solver_fpr[s_name].append(100.0 * m.false_positive_rate)

            for s_name in SOLVERS:
                results[mode][s_name]["success"].append(float(np.mean(per_solver_succ[s_name])))
                results[mode][s_name]["ate_mean"].append(float(np.mean(per_solver_ate[s_name])))
                results[mode][s_name]["ate_median"].append(float(np.median(per_solver_ate[s_name])))
                results[mode][s_name]["recall"].append(float(np.mean(per_solver_recall[s_name])))
                results[mode][s_name]["fpr"].append(float(np.mean(per_solver_fpr[s_name])))

    summary = {
        "ratios": [round(r * 100.0, 1) for r in ratios],
        "realized_pct": realized,
        "shift_m": [4, 0],
        "seeds": [1000 + 37 * trial for trial in range(n_trials)],
        "n_trials": n_trials,
        "degeneracy_anisotropy": degeneracy_anisotropy,
        "ate_success_thres_m": ate_thres,
        "results": results,
        "ambiguity_probe_at_40pct": {
            k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in ambiguity_probe.items()
        },
    }
    return summary


def render_svg(summary: Dict, out_path: Path) -> None:
    """Render a side-by-side SVG comparing Success Rate (%) vs Outlier % for Random vs Structured."""
    ratios = summary["ratios"]
    res = summary["results"]

    width, height = 880, 414
    pad_l, pad_r, pad_t, pad_b = 64, 30, 60, 86
    panel_w = 340
    panel_h = height - pad_t - pad_b
    gap = 72

    colors = {
        "MH-proxy": "#dc2626",
        "GNC-GM": "#2563eb",
        "PCM": "#16a34a",
        "IPC-proxy": "#d97706",
        "L2": "#9ca3af",
    }

    # Hollow concentric markers preserve coincident curves (especially at 100%).
    radii = {"MH-proxy": 7, "GNC-GM": 3, "PCM": 5, "IPC-proxy": 4, "L2": 2}

    def x_coord(px0: float, r_pct: float) -> float:
        return px0 + (r_pct / max(ratios[-1], 1.0)) * panel_w

    def y_coord(val_pct: float) -> float:
        return pad_t + panel_h - (val_pct / 100.0) * panel_h

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]

    panels = [
        ("Random transforms", "random", pad_l),
        ("Shared 4 m longitudinal shift", "structured", pad_l + panel_w + gap),
    ]

    for title, mode, px0 in panels:
        lines.append(
            f'<text x="{px0 + panel_w / 2:.1f}" y="28" text-anchor="middle" font-size="13" font-weight="700" fill="#111827">{title}</text>'
        )
        # Grid lines
        for y_val in (0, 25, 50, 75, 100):
            yy = y_coord(y_val)
            lines.append(
                f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + panel_w}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{y_val}%</text>'
            )
        for r_pct in ratios:
            xx = x_coord(px0, r_pct)
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + panel_h}" stroke="#f3f4f6" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{xx:.1f}" y="{pad_t + panel_h + 18}" text-anchor="middle" font-size="11" fill="#4b5563">{int(r_pct)}%</text>'
            )

        # Axes border
        lines.append(
            f'<rect x="{px0}" y="{pad_t}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>'
        )
        lines.append(
            f'<text x="{px0 + panel_w / 2:.1f}" y="{height - 42}" text-anchor="middle" font-size="12" fill="#374151">Target outlier fraction</text>'
        )

        # Solver curves
        for s_name, color in colors.items():
            succ = res[mode][s_name]["success"]
            pts = " ".join(f"{x_coord(px0, r):.1f},{y_coord(v):.1f}" for r, v in zip(ratios, succ))
            dash = ' stroke-dasharray="4,3"' if s_name == "L2" else ""
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{pts}"/>'
            )
            for r, v in zip(ratios, succ):
                lines.append(
                    f'<circle cx="{x_coord(px0, r):.1f}" cy="{y_coord(v):.1f}" r="{radii[s_name]}" stroke="{color}" stroke-width="1.7" fill="none"/>'
                )

    # Legend
    lx = width // 2 - 265
    for idx, (s_name, color) in enumerate(colors.items()):
        x_item = lx + idx * 112
        lines.append(f'<line x1="{x_item}" y1="{height - 19}" x2="{x_item + 18}" y2="{height - 19}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<circle cx="{x_item + 9}" cy="{height - 19}" r="{radii[s_name]}" fill="none" stroke="{color}" stroke-width="1.7"/>')
        lines.append(f'<text x="{x_item + 23}" y="{height - 15}" font-size="11" font-weight="600" fill="#1f2937">{s_name}</text>')

    lines.append(f'<text x="18" y="187" transform="rotate(-90 18 187)" font-size="12" text-anchor="middle">Success (%)</text>')
    lines.append(f'<text x="{width // 2}" y="43" text-anchor="middle" font-size="10" fill="#475569">{summary["n_trials"]} trials per point &#183; ATE &#8804; {summary["ate_success_thres_m"]} m &#183; concentric circles indicate ties</text>')
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def print_markdown_report(summary: Dict) -> None:
    ratios = summary["ratios"]
    res = summary["results"]
    cols = ("GNC-GM", "PCM", "IPC-proxy", "MH-proxy")
    print("\n### Kill-Test Benchmark Results (Success Rate % / Mean ATE [m])")
    header = "| Outlier % | " + " | ".join(
        f"{s} (Rand)" for s in cols
    ) + " | " + " | ".join(
        f"{s} (Struct)" for s in cols
    ) + " |"
    sep = "|" + "---|" * (1 + 2 * len(cols))
    print(header)
    print(sep)
    for i, r in enumerate(ratios):
        row = [f"**{int(r)}%**"]
        for mode in ("random", "structured"):
            for s in cols:
                sr = res[mode][s]["success"][i]
                ate = res[mode][s]["ate_mean"][i]
                row.append(f"{sr:5.1f}% ({ate:.2f}m)")
        print("| " + " | ".join(row) + " |")

    probe = summary["ambiguity_probe_at_40pct"]
    print("\n### Weak-mode Gradient Projection Score `||Proj_N(b_k)|| / ||b_k||` @ 40% Outliers")
    print(f"- True Inliers: **{probe['inlier']:.4f}**")
    print(f"- Random Outliers: **{probe['random_outlier']:.4f}**")
    print(f"- Structured Lattice Outliers: **{probe['structured_outlier']:.4f}**")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Direction A Kill-Test Sweep")
    parser.add_argument("--trials", type=int, default=12, help="Monte Carlo trials per outlier ratio")
    parser.add_argument("--anisotropy", type=float, default=5.0, help="Corridor degeneracy anisotropy factor")
    args = parser.parse_args()

    ratios = [0.0, 0.20, 0.30, 0.40, 0.50, 0.60]
    summary = run_sweep(ratios=ratios, n_trials=args.trials, degeneracy_anisotropy=args.anisotropy)

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kill_test_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_svg(summary, out_dir / "kill_test_curve.svg")
    print_markdown_report(summary)


if __name__ == "__main__":
    main()
