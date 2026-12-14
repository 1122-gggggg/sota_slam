"""Generate vector figures for the revised ICCV manuscript under review/paper/fig."""

from pathlib import Path
import json
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from ambiguity import bounds, hist, mix, observations  # noqa: E402
from frontier import GRID, apply, counts, intervals  # noqa: E402
from pooled_odds import choose_direct, menu  # noqa: E402
from review_controls import policies  # noqa: E402
from review_pools import load_pool  # noqa: E402
from review_vision import pooled_shared, relative_good, scorer  # noqa: E402
from stereo import images  # noqa: E402

mpl.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.5,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#526074",
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
    }
)

DEST = ROOT / "review" / "paper" / "fig"
REV_RES = BENCH / "results" / "review"

NAVY = "#193759"
BLUE = "#3179b6"
RED = "#bf4c23"
TEAL = "#007563"
PURPLE = "#6a3d9a"
GOLD = "#d98c1a"
SLATE = "#7a869a"


def save_fig(fig, name):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        DEST / f"{name}.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def _find_left_image(target_name):
    for _, name, _, left, *_ in images():
        if name == target_name:
            return left
    raise KeyError(target_name)


def make_teaser():
    """Fig 1: Complete deferral vs rare-slot recovery (ETH3D K=5) & yield tradeoff (Mid K=3)."""
    fig = plt.figure(figsize=(6.85, 2.25), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1.18, 0.96], wspace=0.10)

    # --- Panels (a) & (b): ETH3D terrains_2s, K=5, p=0.10, S2M2-S ---
    p_e = load_pool("E")
    common_e = p_e["x"] >= 50
    y_e, z_e, b_e = observations("E", 5)
    valid_e = y_e >= 0
    coins_e = np.random.default_rng(76100).random(len(y_e)) < 0.10
    a_e, n_e = hist(y_e[coins_e & valid_e], z_e[coins_e & valid_e], b_e[coins_e & valid_e], 5)
    t_menu, x_menu, _ = choose_direct(a_e, n_e, 0.10, menu(z_e, b_e, 5), 0.10)
    _, v_cell = mix(bounds(a_e, n_e, 0.10), 0.10)
    assert v_cell == 0.0

    t2s_idx = int(np.where(p_e["names"] == "terrains_2s")[0][0])
    pair_e = p_e["pair"][common_e]
    held_t2s = (pair_e == t2s_idx) & (~coins_e) & valid_e
    xq = p_e["x"][common_e][held_t2s]
    yq = p_e["y"][common_e][held_t2s]
    yt = y_e[held_t2s]
    zp = z_e[held_t2s]
    bp = b_e[held_t2s]

    ret_prob = np.where(bp >= t_menu, x_menu[zp], 0.0)
    rng_vis = np.random.default_rng(2026)
    accepted = rng_vis.random(len(ret_prob)) < ret_prob
    correct = accepted & (yt == zp)

    left_e = _find_left_image("terrains_2s")

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(left_e, cmap="gray", vmin=0, vmax=255)
    miss = yt == 5
    common_slots = yt < 4
    rare = yt == 4
    ax.scatter(xq[miss], yq[miss], s=1.4, c=SLATE, alpha=0.45, linewidths=0)
    ax.scatter(xq[common_slots], yq[common_slots], s=1.6, c=BLUE, alpha=0.72, linewidths=0)
    ax.scatter(xq[rare], yq[rare], s=4.4, c=RED, alpha=0.95, linewidths=0)
    ax.set_axis_off()
    ax.set_title("(a) ETH3D terrains_2s ($K{=}5$)", pad=3)
    ax.text(
        0.5,
        -0.11,
        "Cell LP & Pooled: 100% defer (W=0%)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=NAVY,
        fontsize=6.0,
        fontweight="bold",
    )
    h_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, ms=3.5, label="1-4"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, ms=3.8, label="Slot 5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, ms=3.5, label="Miss"),
    ]
    ax.legend(
        handles=h_a,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        columnspacing=0.5,
        handletextpad=0.15,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        borderpad=0.18,
        fontsize=5.8,
    )

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(left_e, cmap="gray", vmin=0, vmax=255)
    ax.scatter(xq[correct & (yt < 4)], yq[correct & (yt < 4)], s=2.0, c=TEAL, alpha=0.82, linewidths=0)
    ax.scatter(xq[correct & (yt == 4)], yq[correct & (yt == 4)], s=5.0, c=GOLD, alpha=0.98, linewidths=0)
    ax.set_axis_off()
    ax.set_title("(b) Direct error-odds menu", pad=3)
    ax.text(
        0.5,
        -0.11,
        f"Kept: {int(correct.sum())}/{len(yq)} (slot 5: {int((correct & rare).sum())}/{int(rare.sum())})",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=TEAL,
        fontsize=6.0,
        fontweight="bold",
    )
    h_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, ms=3.5, label="Kept 1-4"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GOLD, ms=3.8, label="Kept slot 5"),
    ]
    ax.legend(
        handles=h_b,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.15,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        borderpad=0.18,
        fontsize=5.8,
    )

    # --- Panel (c): Middlebury Motorcycle K=3 SG depth-yield tradeoff ---
    p_m = load_pool("M")
    y_m = p_m["label"]
    z_m, q_m = scorer(p_m, "SG")
    sel_disp = p_m["p"][np.arange(len(z_m)), z_m]
    right_depth = relative_good(sel_disp, p_m["truth"], p_m["offset"])
    elig_m = p_m["eligible"]
    coins_m = np.random.default_rng(76100).random(len(y_m))
    rem_m = coins_m >= 0.10
    take_m = (~rem_m) & elig_m
    a_m, n_m = counts(y_m[take_m], z_m[take_m], q_m[take_m])
    box_m = intervals(a_m, n_m, 0.10, "prefix")
    w_sep, lo_sep = policies(box_m)["separate"]
    w_pool, lo_pool = pooled_shared(a_m, n_m, 0.10)
    acc_sep = apply((GRID, w_sep.cumsum(1), lo_sep), q_m, z_m)
    acc_pool = apply((GRID, w_pool.cumsum(1), lo_pool), q_m, z_m)

    rng_moto = np.random.default_rng(2026).random(len(y_m))
    dec_sep = rng_moto < acc_sep
    dec_pool = rng_moto < acc_pool

    moto_idx = int(np.where(p_m["names"] == "Motorcycle")[0][0])
    held_moto = (p_m["pair"] == moto_idx) & rem_m & elig_m & right_depth
    gained = held_moto & dec_sep & (~dec_pool)
    lost = held_moto & (~dec_sep) & dec_pool
    both = held_moto & dec_sep & dec_pool

    left_m = _find_left_image("Motorcycle")
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(left_m, cmap="gray", vmin=0, vmax=255)
    ax.scatter(p_m["x"][both], p_m["y"][both], s=1.3, c=SLATE, alpha=0.32, linewidths=0)
    ax.scatter(p_m["x"][lost], p_m["y"][lost], s=2.1, c=RED, alpha=0.80, linewidths=0)
    ax.scatter(p_m["x"][gained], p_m["y"][gained], s=2.6, c=TEAL, alpha=0.92, linewidths=0)
    ax.set_axis_off()
    ax.set_title("(c) Motorcycle ($K{=}3$ SG diff)", pad=3)
    ax.text(
        0.5,
        -0.11,
        f"+{int(gained.sum())} gained vs -{int(lost.sum())} lost",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=RED,
        fontsize=6.0,
        fontweight="bold",
    )
    h_c = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, ms=3.5, label="Gained (s3)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, ms=3.5, label="Lost (s1)"),
    ]
    ax.legend(
        handles=h_c,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.15,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        borderpad=0.18,
        fontsize=5.8,
    )

    # --- Panel (d): Middlebury v3 K=3->7 collapse vs recovery (S2M2-S, p=0.10) ---
    odds_rows = json.loads((REV_RES / "odds.json").read_text())
    amb_rows = json.loads((REV_RES / "ambiguity.json").read_text())
    ax = fig.add_subplot(gs[0, 3])
    ks = [3, 5, 7]
    x_pos = np.arange(len(ks))
    cell_w = [
        100.0 * next(r["mincorrect"] for r in odds_rows if r["ds"] == "M" and r["k"] == k and r["p"] == 0.1 and r["alpha"] == 0.1 and r["method"] == "cell")
        for k in ks
    ]
    menu_w = [
        100.0 * next(r["mincorrect"] for r in odds_rows if r["ds"] == "M" and r["k"] == k and r["p"] == 0.1 and r["alpha"] == 0.1 and r["method"] == "odds-menu")
        for k in ks
    ]
    orac_c = [
        100.0 * next(r["oracle_value"] for r in amb_rows if r["ds"] == "M" and r["k"] == k and r["p"] == 0.1 and r["alpha"] == 0.1)
        for k in ks
    ]
    w_bar = 0.25
    b1 = ax.bar(x_pos - w_bar, cell_w, w_bar, color="#9aa5b4", label="Cell W")
    b2 = ax.bar(x_pos, menu_w, w_bar, color=TEAL, label="Menu W")
    b3 = ax.bar(x_pos + w_bar, orac_c, w_bar, color=NAVY, alpha=0.82, label="Oracle C")
    ax.bar_label(b1, fmt="%.0f", fontsize=5.6, padding=1)
    ax.bar_label(b2, fmt="%.0f", fontsize=5.6, padding=1)
    ax.bar_label(b3, fmt="%.0f", fontsize=5.6, padding=1)
    ax.set(xticks=x_pos, xticklabels=[f"K={k}" for k in ks], ylim=(0, 125), ylabel="Percent (%)", title=r"(d) Mid v3 ($p{=}10\%$)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, borderpad=0.18, columnspacing=0.45, handlelength=0.8, fontsize=5.6)

    save_fig(fig, "teaser")


def make_score_limit():
    """Fig 2: Nearest-site score risk infimum vs unrestricted Gaussian lattice rate."""
    sl = json.loads((REV_RES / "score_limit.json").read_text())
    fr = json.loads((ROOT / "results" / "finite_range.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.72, 1.78), layout="constrained")

    ax = axes[0]
    slots = [r["slots"] for r in sl["results"]]
    inf_pct = [100.0 * r["infimum"] for r in sl["results"]]
    grid_pct = [100.0 * r["grid_minimum"] for r in sl["results"]]
    ax.plot(slots, inf_pct, "o-", ms=3.5, lw=1.3, color=BLUE, label="Continuous infimum")
    ax.plot(slots, grid_pct, "s--", ms=3.0, lw=1.0, color=RED, alpha=0.85, label="0.005-grid minimum")
    ax.axhline(1.0, color=TEAL, ls=":", lw=1.2, label=r"Target $\alpha=1.0\%$")
    ax.axhline(100.0 * sl["pair_lower_bound"], color=GOLD, ls="-.", lw=1.0, label=r"2-slot floor ($1.31\%$)")
    ax.axhline(100.0 * sl["alpha_star"], color=NAVY, ls="--", lw=1.0, label=r"$\alpha_*=2.58\%$")
    ax.annotate("C=30.83%", xy=(3, inf_pct[0]), xytext=(4.3, 0.35), fontsize=6.3, color=TEAL,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=TEAL))
    ax.annotate("C=0% for all K>=5", xy=(5, grid_pct[1]), xytext=(8.8, 2.02), fontsize=6.3, color=RED,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=RED))
    ax.set_xscale("log")
    ax.set(
        xticks=[3, 5, 7, 11, 21, 41, 101],
        xticklabels=["3", "5", "7", "11", "21", "41", "101"],
        ylim=(0, 2.85),
        xlabel="Candidate slots K = 2L + 1",
        ylabel="Infimum risk budget (%)",
        title=r"(a) Fixed nearest-site confidence ($\sigma=0.34$)",
    )
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, ncol=1, borderpad=0.25)

    ax = axes[1]
    rows = [z for z in fr["rows"] if z["L"] >= 4]
    lx = [z["L"] for z in rows]
    ax.plot(lx, [z["rate_upper"] for z in rows], "^-", ms=3.4, lw=1.2, color=RED, label="Converse upper bound")
    ax.plot(lx, [z["rate_lower"] for z in rows], "o-", ms=3.4, lw=1.2, color=BLUE, label="Shifted-ball lower bound")
    ax.axhline(fr["limit_rate"], ls="--", lw=1.1, color=NAVY, label=f"Exact rate ({fr['limit_rate']:.3f})")
    ax.set_xscale("log", base=2)
    ax.set(
        xticks=[4, 16, 64, 256, 1024],
        xticklabels=["4", "16", "64", "256", "1024"],
        xlabel="Maximum offset L (unrestricted observations)",
        ylabel=r"$-\log V\,/\,L^2$",
        title=r"(b) Unrestricted observation rate ($\alpha=1\%$)",
    )
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", frameon=False)

    save_fig(fig, "score_limit")


def make_controls_tradeoff():
    """Fig 3: (a) Same-LP exact CP vs Prefix+LP target attainment; (b) W vs usable depth yield."""
    ctrl = json.loads((REV_RES / "controls.json").read_text())
    tc = json.loads((REV_RES / "target_check.json").read_text())
    prop = json.loads((REV_RES / "proposals.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.72, 1.88), layout="constrained")

    # --- Panel (a): Certified v- across audit probability on Middlebury v3 & ETH3D (SG) ---
    ax = axes[0]
    fracs = [0.05, 0.10, 0.15, 0.20, 0.35, 0.50]
    xp = [100 * f for f in fracs]

    def get_ctrl(ds, bnd):
        return [100.0 * next(r["lower"] for r in ctrl if r["ds"] == ds and r["bound"] == bnd and r["rule"] == "separate" and abs(r["p"] - f) < 1e-9) for f in fracs]

    def get_tc(ds, method):
        out = []
        for f in fracs:
            if f == 0.05:
                out.append(np.nan)
            else:
                out.append(100.0 * next(r["mean"] for r in tc if r["ds"] == ds and r["method"] == method and abs(r["p"] - f) < 1e-9))
        return out

    # Plot ETH3D (top curves) and Middlebury (bottom curves) cleanly
    ax.plot(xp, get_ctrl("E", "cp"), "o-", ms=3.2, lw=1.2, color=TEAL, label="Exact CP + LP (E / M)")
    ax.plot(xp, get_ctrl("E", "prefix"), "s--", ms=3.0, lw=1.1, color=BLUE, label="Prefix + LP (E / M)")
    ax.plot(xp, get_tc("E", "WSR-PPR"), "^:", ms=3.0, lw=1.1, color=GOLD, label="WSR-PPR (E / M)")
    ax.plot(xp, get_tc("E", "CP-Holm-3D-201"), "d:", ms=2.8, lw=1.0, color=PURPLE, label="CP-Holm $201^3$ (E / M)")

    ax.plot(xp, get_ctrl("M", "cp"), "o-", ms=3.2, lw=1.2, color=TEAL)
    ax.plot(xp, get_ctrl("M", "prefix"), "s--", ms=3.0, lw=1.1, color=BLUE)
    ax.plot(xp, get_tc("M", "WSR-PPR"), "^:", ms=3.0, lw=1.1, color=GOLD)
    ax.plot(xp, get_tc("M", "CP-Holm-3D-201"), "d:", ms=2.8, lw=1.0, color=PURPLE)

    ax.axhline(49.5, color=NAVY, ls=":", lw=0.8, alpha=0.65)
    ax.axhline(25.0, color=NAVY, ls=":", lw=0.8, alpha=0.65)
    ax.text(4.5, 51.8, "ETH3D 49.5%", ha="left", fontsize=6.0, color=NAVY)
    ax.text(4.5, 26.6, "Mid 25%", ha="left", fontsize=6.0, color=NAVY)
    ax.set(xticks=xp, ylim=(-4, 62), xlabel="Audit probability p (%)", ylabel="Certified lower bound $v^-$ (%)", title="(a) Same-LP exact CP vs prefix & external")
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, borderpad=0.2, handlelength=1.3, fontsize=6.0)

    # --- Panel (b): W vs usable <=5% depth yield at p=10% (K=3) ---
    ax = axes[1]
    configs = [
        ("M", "SG", "Mid SG", BLUE, "o"),
        ("E", "SG", "ETH SG", TEAL, "s"),
        ("H", "SG", "Mob SG", PURPLE, "^"),
        ("M", "S2-nearest", "Mid S2", RED, "o"),
        ("E", "S2-nearest", "ETH S2", GOLD, "s"),
        ("H", "S2-nearest", "Mob S2", NAVY, "^"),
    ]
    for ds, sc, lbl, col, mk in configs:
        pts = {}
        for rule in ("pooled", "separate", "lex"):
            r = next(x for x in prop if x["ds"] == ds and x["method"] == sc and abs(x["p"] - 0.1) < 1e-9 and x["rule"] == rule)
            pts[rule] = (100.0 * r["mincorrect"], 100.0 * r["depth_yield"])
        x0, y0 = pts["pooled"]
        x1, y1 = pts["separate"]
        x2, y2 = pts["lex"]
        ax.scatter([x0], [y0], s=26, marker=mk, facecolors="none", edgecolors=col, lw=1.1, zorder=4)
        ax.scatter([x1], [y1], s=28, marker=mk, c=col, zorder=5)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=col, lw=0.9, alpha=0.75))
        if abs(x2 - x1) > 0.2 or abs(y2 - y1) > 0.2:
            ax.scatter([x2], [y2], s=40, marker="*", c=col, zorder=6)
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=col, lw=1.1, ls="--"))
        if ds == "E" and sc == "S2-nearest":
            ax.text(x1 + 1.0, y1 - 4.2, "ETH S2 sep", color=col, fontsize=6.1, ha="center")
            ax.text(x2 - 1.5, y2 + 2.5, "ETH S2 lex", color=col, fontsize=6.1, ha="right", weight="bold")
        elif ds == "M" and sc == "S2-nearest":
            ax.text(x0 - 1.5, y0 + 1.2, "Mid S2", color=col, fontsize=6.1, ha="right")
        elif ds == "H" and sc == "S2-nearest":
            ax.text(x0 - 1.5, y0 + 1.2, "Mob S2", color=col, fontsize=6.1, ha="right")
        elif ds == "M" and sc == "SG":
            ax.text(x1 + 1.5, y1 + 1.0, "Mid SG", color=col, fontsize=6.1, ha="left")
        elif ds == "E" and sc == "SG":
            ax.text(x0 - 1.2, y0 + 1.8, "ETH SG", color=col, fontsize=6.1, ha="right")
        elif ds == "H" and sc == "SG":
            ax.text(x0 + 1.5, y0 + 1.2, "Mob SG", color=col, fontsize=6.1, ha="left")

    legend_h = [
        Line2D([0], [0], marker="o", color="w", markeredgecolor=NAVY, markerfacecolor="none", ms=4.5, label="Pooled shared"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, ms=4.5, label="Cell separate"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=NAVY, ms=6.0, label="Lexicographic"),
    ]
    ax.legend(handles=legend_h, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, borderpad=0.22, handletextpad=0.3, fontsize=6.0)
    ax.set(xlim=(15, 102), ylim=(20, 74), xlabel="Measured worst-slot correct recall W (%)", ylabel=r"Usable $\leq 5\%$ depth yield (%)", title=r"(b) Retention vs depth yield ($p{=}10\%, K{=}3$)")
    ax.grid(alpha=0.22)

    save_fig(fig, "controls_tradeoff")


def make_candidates():
    """Fig 4: Top row W at p=10% across K=3,5,7 on 4 pools; bottom row audit sweep."""
    odds = json.loads((REV_RES / "odds.json").read_text())
    third = json.loads((REV_RES / "third.json").read_text())
    all_rows = odds + third

    fig = plt.figure(figsize=(6.82, 3.05), layout="constrained")
    gs = fig.add_gridspec(2, 12, height_ratios=[1.05, 0.95], hspace=0.44, wspace=0.55)

    methods = [
        ("cell", "Cell LP", "#9aa5b4"),
        ("pooled", "Pooled Shared", BLUE),
        ("odds-shared", "Direct Odds Shared", GOLD),
        ("odds-menu", "Direct Odds Menu", TEAL),
    ]

    ds_list = [("M", "Middlebury v3"), ("E", "ETH3D"), ("H", "Mobile 2021"), ("T", "Middlebury 2006")]
    ks = [3, 5, 7]
    for idx, (ds, title) in enumerate(ds_list):
        ax = fig.add_subplot(gs[0, idx * 3 : (idx + 1) * 3])
        x = np.arange(len(ks))
        bw = 0.19
        for mi, (mkey, mlbl, mcol) in enumerate(methods):
            vals = []
            lows = []
            for k in ks:
                r = next(a for a in all_rows if a["ds"] == ds and a["k"] == k and abs(a["p"] - 0.1) < 1e-9 and abs(a["alpha"] - 0.1) < 1e-9 and a["method"] == mkey)
                vals.append(100.0 * r["mincorrect"])
                lows.append(100.0 * r["lower"])
            offs = x + (mi - 1.5) * bw
            ax.bar(offs, vals, bw, color=mcol)
            ax.scatter(offs, lows, s=7.0, color=NAVY, zorder=4, marker="_", linewidths=1.1)
            for xi, vi in zip(offs, vals):
                if vi < 0.01:
                    ax.scatter([xi], [1.5], s=6.5, color=mcol, marker="o", zorder=5)
        ax.set(xticks=x, xticklabels=[f"K={k}" for k in ks], ylim=(0, 105), title=title)
        if idx == 0:
            ax.set_ylabel("Worst-slot W (%)")
        else:
            ax.set_yticklabels([])
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)

    fracs = [0.02, 0.05, 0.10, 0.15, 0.20, 0.35, 0.50]
    xp = [100.0 * f for f in fracs]
    sweeps = [
        ("M", 7, "Middlebury v3 (K=7)"),
        ("E", 5, "ETH3D (K=5)"),
        ("T", 7, "Middlebury 2006 (K=7)"),
    ]
    styles = {
        "cell": ("o:", "#7a869a"),
        "pooled": ("s--", BLUE),
        "odds-shared": ("^--", GOLD),
        "odds-menu": ("D-", TEAL),
    }
    for idx, (ds, k, title) in enumerate(sweeps):
        ax = fig.add_subplot(gs[1, idx * 4 : (idx + 1) * 4])
        for mkey, _, _ in methods:
            ls, col = styles[mkey]
            ys = [
                100.0 * next(a["mincorrect"] for a in all_rows if a["ds"] == ds and a["k"] == k and abs(a["p"] - f) < 1e-9 and abs(a["alpha"] - 0.1) < 1e-9 and a["method"] == mkey)
                for f in fracs
            ]
            ax.plot(xp, ys, ls, ms=2.8, lw=1.2, color=col)
        ax.set(
            xticks=[2, 10, 20, 35, 50],
            xticklabels=["2", "10", "20", "35", "50"],
            ylim=(-3, 104),
            xlabel="Audit probability p (%)",
            title=title,
        )
        if idx == 0:
            ax.set_ylabel("Worst-slot W (%)")
        else:
            ax.set_yticklabels([])
        ax.grid(alpha=0.22)

    handles = [
        Line2D([0], [0], color=styles[mkey][1], marker=styles[mkey][0][0], ls=styles[mkey][0][1:], ms=3.5, lw=1.3, label=mlbl)
        for mkey, mlbl, _ in methods
    ] + [Line2D([0], [0], color=NAVY, marker="_", ls="None", ms=6, lw=1.2, label=r"Certified $v^-$ / $v_W^-$ (top row)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False, fontsize=6.5, columnspacing=1.0, handlelength=1.4)

    save_fig(fig, "candidates")


if __name__ == "__main__":
    make_teaser()
    make_score_limit()
    make_controls_tradeoff()
    make_candidates()
    print("Generated review/paper/fig/*.pdf")
