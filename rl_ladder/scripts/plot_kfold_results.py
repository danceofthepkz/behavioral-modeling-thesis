"""Figures for the session-interleaved 5-fold CV runs (no fitting).

    python scripts/plot_kfold_results.py

Reads results/firebird/kfold/runs/<run>/summary/cv_scores.csv and the paired
analysis in results/firebird_analysis/main_ladder_kfold/. Writes, per run and
C reset policy, to results/firebird/kfold/runs/<run>/figures/<policy>/:
    1_ranking_cv.png      held-out prediction: how much worse than each mouse's best model
    2_module_gain.png     held-out gain from adding C, F or R, in every base
    3_group_c_gain.png    old mice only: C gain, drifting vs stationary
    4_kfold_vs_chrono.png old mice only: the 22 module/base contrasts under both CV schemes
Style follows scripts/plot_main_results.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_main_results import ACCENT, GRID, INK, INK2, MUTED, plt_setup, ranking  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "results/firebird/kfold/runs"
ANALYSIS = PROJECT / "results/firebird_analysis/main_ladder_kfold"
POLICIES = {"wsls+feedback": "C carried across days", "wsls+choice+feedback": "C reset each day"}
GROUP_COLORS = {"drifting": "#2a78d6", "stationary": "#1baf7a"}  # categorical slots 1 and 3


def pct(nats):
    return 100 * (np.exp(nats) - 1)


def load(run, policy):
    s = pd.read_csv(RUNS / run / "summary/cv_scores.csv")
    assert s.verified.all()
    return s[s.variant.str.endswith("=" + policy)]


def module_gain(scores, path, subtitle):
    """Per-mouse held-out gain for each single-module addition, in every base."""
    plt = plt_setup()
    cv = scores.pivot(index="mouse", columns="model", values="cv_nll_per_trial")
    rows = [("+ C", "S+C", "S0"), ("+ C", "A+C", "A0"), ("+ C", "B+C", "B0"),
            ("+ F", "S+F", "S0"), ("+ F", "A+F", "A0"), ("+ F", "B+F", "B0"),
            ("+ R", "S+R", "S0")]
    n = len(cv)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    rng = np.random.default_rng(1)
    for i, (mod, added, base) in enumerate(rows):
        g = pct((cv[base] - cv[added]).to_numpy())
        c = mod == "+ C"
        ax.scatter(g, i + rng.uniform(-0.15, 0.15, n), s=18 if n > 5 else 30, color=ACCENT if c else MUTED,
                   alpha=0.6, lw=0, zorder=2)
        ax.plot([g.mean()] * 2, [i - 0.32, i + 0.32], color=ACCENT if c else INK, lw=2.6, zorder=3,
                solid_capstyle="round")
        ax.text(1.01, i, f"better in {int((g > 0.1).sum())}/{n}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=INK2)
    ax.axvline(0, color="#cfcfcf", lw=1, zorder=1)
    for y in (2.5, 5.5):
        ax.axhline(y, color=GRID, lw=0.8)
    ax.set_yticks(range(len(rows)), [f"{m}  to {b}" for m, _, b in rows], fontsize=10.5)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("held-out prediction improvement (% per trial; line = mean, dot = mouse)")
    ax.set_title("What each module adds", pad=24)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)
    fig.savefig(path)
    plt.close(fig)


def group_c_gain(scores, groups, stats, path, subtitle):
    plt = plt_setup()
    cv = scores.pivot(index="mouse", columns="model", values="cv_nll_per_trial")
    pairs = [("S+C", "S0", "S base"), ("A+C", "A0", "A base"), ("B+C", "B0", "B base")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.4), sharey=True)
    rng = np.random.default_rng(2)
    for ax, (added, base, label) in zip(axs, pairs):
        g = pct(cv[base] - cv[added])
        for j, grp in enumerate(("drifting", "stationary")):
            x = g[[m for m in g.index if groups.get(m) == grp]].to_numpy()
            ax.scatter(j + rng.uniform(-0.12, 0.12, len(x)), x, s=26, color=GROUP_COLORS[grp],
                       alpha=0.75, lw=0, zorder=2)
            ax.plot([j - 0.25, j + 0.25], [x.mean()] * 2, color=INK, lw=2.4, zorder=3, solid_capstyle="round")
        p = stats.loc[stats.contrast == f"{added} vs {base}", "p_perm"].iloc[0]
        ax.set_title(f"+ C, {label}", fontsize=10.5)
        ax.text(0.5, 0.97, f"p = {p:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=9, color=INK2)
        ax.set_xticks([0, 1], ["drifting\n(n = 8)", "stationary\n(n = 9)"], fontsize=9)
        ax.set_xlim(-0.6, 1.6)
        ax.axhline(0, color="#cfcfcf", lw=1, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("gain from C (% per trial)")
    fig.suptitle("Is C special to drifting mice?", x=0.01, y=0.99, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.885, subtitle + "; line = group mean, p = exact permutation test",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path)
    plt.close(fig)


def kfold_vs_chrono(cmp_, path, subtitle):
    plt = plt_setup()
    plt.rcParams["axes.spines.left"] = True
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    cmp_ = cmp_[~cmp_.baseline.isin(["M1", "M2"])].reset_index(drop=True)  # 7 controls: far off-scale
    module = cmp_.apply(lambda r: "C" if ("C" in r.added and "C" not in r.baseline) else "R/F/base", axis=1)
    style = {"C": (ACCENT, "adds C (8)"), "R/F/base": (INK, "adds R or F, or swaps base (14)")}
    x, y = pct(cmp_.mean_gain_chrono), pct(cmp_.mean_gain_kfold)
    lim = [min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5]
    ax.plot(lim, lim, color="#cfcfcf", lw=1, zorder=1)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.axvline(0, color=GRID, lw=0.8)
    for key, (col, lab) in style.items():
        m = module == key
        sig = m & (cmp_.p_holm_29_kfold < .05)
        ax.scatter(x[m & ~sig], y[m & ~sig], s=42, facecolor="white", edgecolor=col, lw=1.6, zorder=3)
        ax.scatter(x[sig], y[sig], s=42, color=col, edgecolor="white", lw=1.2, zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("mean gain, chronological CV (% per trial)")
    ax.set_ylabel("mean gain, 5-fold session CV (% per trial)")
    ax.set_title("Two CV schemes, same contrasts", pad=24)
    ax.text(0, 1.015, subtitle + "; 22 module/base contrasts (M1/M2 controls omitted)",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=col, markersize=7, label=lab) for col, lab in style.values()]
    handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2,
                          markeredgewidth=1.4, markersize=7, label="open = not significant (Holm, 5-fold)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def main():
    groups = {m: g for g, ms in yaml.safe_load(open(PROJECT / "config/datasets.yml"))["groups"]
              ["paper_clusters"].items() for m in ms}
    grp_stats = pd.read_csv(ANALYSIS / "group_c_gain_kfold.csv")
    cmp_all = pd.read_csv(ANALYSIS / "kfold_vs_chrono_contrasts.csv")
    for run, cohort in (("main_ladder_kfold", "Old mice"), ("main_new_mice_kfold", "New mice")):
        for policy, label in POLICIES.items():
            scores = load(run, policy)
            n = scores.mouse.nunique()
            out = RUNS / run / "figures" / policy
            out.mkdir(parents=True, exist_ok=True)
            sub = f"{cohort} (n = {n}), {label}, 5-fold session CV"
            ranking(scores, "cv_nll_per_trial", "worse than each mouse's best model (% per trial, held-out)",
                    out / "1_ranking_cv.png", lambda d: 100 * (np.exp(d) - 1),
                    f"Model ranking: held-out prediction ({cohort.lower()})")
            module_gain(scores, out / "2_module_gain.png", sub)
            if cohort == "Old mice":
                group_c_gain(scores, groups, grp_stats[grp_stats.reset == policy],
                             out / "3_group_c_gain.png", sub)
                cmp_ = cmp_all[(cmp_all.cohort == cohort) & (cmp_all.reset == policy)].reset_index(drop=True)
                kfold_vs_chrono(cmp_, out / "4_kfold_vs_chrono.png", f"{cohort}, {label}")
            print("figures in", out)


if __name__ == "__main__":
    main()
