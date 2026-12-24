"""Main-result figures for a finished main_ladder run.

    python scripts/plot_main_results.py --run results/firebird/v023/runs/main_ladder_v023

Writes to <run>/figures/:
    1a_ranking_cv.png    held-out prediction: how much worse than each mouse's best model
    1b_ranking_bic.png   BIC: how much worse than each mouse's best model
    2_module_gain.png    held-out improvement from adding R, C or F to S0
    3_drive_profile.png  per mouse: how much stimulus, bias, C, F and R move the log-odds
    main_results_numbers.csv / drive_profile.csv   the numbers behind the figures
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rl_ladder.config import apply_overrides, load_default
from rl_ladder.data import load_mouse
from rl_ladder.models.reference import build_modules
from rl_ladder.models.registry import canonical_name
from rl_ladder.preprocess import preprocess
from rl_ladder.service import context

INK, INK2, MUTED, GRID = "#111111", "#555555", "#9a9a9a", "#e6e6e6"
ACCENT, NEUTRAL = "#eb6834", "#b5b5b5"
# Stacked-bar categories in the validated categorical order (slots 1-4) + neutral bias.
DRIVE_COLORS = {"Stimulus": "#2a78d6", "C": "#eb6834", "F": "#1baf7a", "R": "#eda100", "Bias": "#c9c9c9"}


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial"],
        "font.size": 10, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.titlesize": 13,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "savefig.dpi": 220, "savefig.bbox": "tight", "legend.frameon": False,
    })
    return plt


def load_policy(summary, policy):
    fits = pd.read_csv(summary / "fits.csv")
    fits["model"] = fits["model"].map(canonical_name)
    return fits[fits.variant.str.endswith(policy)]


def ranking(fits, value, label, path, transform, best_label):
    plt = plt_setup()
    wide = fits.pivot(index="mouse", columns="model", values=value)
    delta = transform(wide.sub(wide.min(axis=1), axis=0))
    order = delta.median().sort_values().index.tolist()
    n_best = (wide.sub(wide.min(axis=1), axis=0) == 0).sum()
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        x = delta[m].to_numpy()
        ax.scatter(x, i + rng.uniform(-0.17, 0.17, len(x)), s=10, color=MUTED, alpha=0.45, lw=0)
        color = ACCENT if m.endswith("C") else INK
        ax.scatter([np.median(x)], [i], s=58, color=color, edgecolor="white", lw=1.4, zorder=3)
        ax.text(1.01, i, f"best in {n_best[m]}/{len(x)}" if n_best[m] else "",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=1 if "%" in label else 10)
    ax.set_xlim(left=-0.3)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(label)
    ax.set_title(best_label)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=ACCENT, label="median, model with C"),
                       Line2D([], [], marker="o", ls="", color=INK, label="median, model without C"),
                       Line2D([], [], marker="o", ls="", color=MUTED, markersize=4, label="each mouse")],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)
    return delta.median()


def module_gain(fits, path):
    plt = plt_setup()
    cv = fits.pivot(index="mouse", columns="model", values="cv_nll_per_trial")
    rows = [("+ R", "S+R"), ("+ C", "S+C"), ("+ F", "S+F")]
    gains = {lab: 100 * (np.exp(cv["S0"] - cv[m]) - 1) for lab, m in rows}
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    rng = np.random.default_rng(1)
    for i, (lab, _) in enumerate(rows):
        g = gains[lab].to_numpy()
        dots = ACCENT if lab == "+ C" else MUTED
        line = ACCENT if lab == "+ C" else INK
        ax.scatter(g, i + rng.uniform(-0.16, 0.16, len(g)), s=18, color=dots, alpha=0.55, lw=0, zorder=2)
        ax.plot([np.median(g)] * 2, [i - 0.32, i + 0.32], color=line, lw=2.6, zorder=3,
                solid_capstyle="round")
        better = int((g > 0.1).sum())
        ax.text(1.01, i, f"better in {better}/{len(g)} mice", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=INK2)
    ax.axvline(0, color="#dddddd", lw=1, zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("held-out prediction improvement over S0 (% per trial)")
    ax.set_title("What each module adds")
    fig.savefig(path)
    plt.close(fig)
    return {k: v.median() for k, v in gains.items()}, {k: int((v > 0.1).sum()) for k, v in gains.items()}


def drive_profile(fits, cfg, path, model="S+R+F+C"):
    """Mean |contribution| to the log-odds over scored trials, in logit units.

    Stimulus = half the difference between the log-odds after a High and after a
    Low stimulus on the same trial; Bias = the average of the two (b plus any
    stimulus-independent offset of the base). This avoids reading off b and
    beta_q*q0 separately, which can trade off against each other.
    """
    ctx = context()
    spec = ctx.models[model]
    rows = []
    for _, fit in fits[fits.model == model].iterrows():
        params = {k[2:]: v for k, v in fit.items() if k.startswith("p_") and pd.notna(v)}
        trials, lik = preprocess(load_mouse(fit.mouse, cfg), cfg)
        mods = build_modules(spec, params)
        for m in mods.values():
            m.reset()
        acc = {k: [] for k in DRIVE_COLORS}
        nll = 0.0
        resets = cfg["model"]["session_reset"]
        for t in range(trials.n):
            if t > 0 and trials.new_session[t]:
                for slot, m in mods.items():
                    if slot in resets:
                        m.reset()
            s, c = int(trials.stim[t]), int(trials.choice[t])
            base_h = mods["stimulus"].term(1) + mods["bias"].term(1)
            base_l = mods["stimulus"].term(0) + mods["bias"].term(0)
            other = {"R": mods["action"].term(s) if "action" in mods else 0.0,
                     "C": mods["choice"].term(s) if "choice" in mods else 0.0,
                     "F": mods["feedback"].term(s) if "feedback" in mods else 0.0}
            z = (base_h if s == 1 else base_l) + sum(other.values())
            if lik[t] > 0:
                nll += np.logaddexp(0.0, -z if c == 1 else z)
                acc["Stimulus"].append(abs(base_h - base_l) / 2)
                acc["Bias"].append(abs(base_h + base_l) / 2)
                for k, v in other.items():
                    acc[k].append(abs(v))
            r = int(c == s)
            for m in mods.values():
                m.update(s, c, r)
        if abs(nll - fit.nll) > 1e-3:  # the reconstruction must reproduce the archived fit
            raise RuntimeError(f"{fit.mouse}: reconstructed NLL {nll:.4f} != archived {fit.nll:.4f}")
        rows.append({"mouse": fit.mouse, **{k: float(np.mean(v)) for k, v in acc.items()}})
    df = pd.DataFrame(rows).set_index("mouse")
    share = df.div(df.sum(axis=1), axis=0)
    order = share.sort_values("C").index.tolist()

    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    left = np.zeros(len(order))
    for key in ("Stimulus", "C", "F", "R", "Bias"):
        vals = share.loc[order, key].to_numpy() * 100
        ax.barh(range(len(order)), vals, left=left, color=DRIVE_COLORS[key], height=0.72,
                edgecolor="white", linewidth=1.2, label=key if key != "R" else "R (action value)")
        left += vals
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the average push on the log-odds (%)")
    ax.set_title("What drives each mouse's choices")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5, fontsize=9,
              handlelength=1.2, columnspacing=1.2)
    fig.savefig(path)
    plt.close(fig)
    return df, share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="session_reset=wsls+feedback",
                    help="variant suffix; the default lets C carry across sessions")
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plan = json.loads((run / "plan.json").read_text())
    unit = next(u for u in plan["units"] if u["variant"].endswith(args.policy))
    cfg = apply_overrides(load_default(), {})
    cfg.update({k: unit["cfg"][k] for k in ("data", "preprocess", "model")})

    fits = load_policy(run / "summary", args.policy)
    cv_med = ranking(fits, "cv_nll_per_trial", "worse than each mouse's best model (% per trial, held-out)",
                     out / "1a_ranking_cv.png", lambda d: 100 * (np.exp(d) - 1),
                     "Model ranking: held-out prediction")
    bic_med = ranking(fits, "bic", "ΔBIC from each mouse's best model", out / "1b_ranking_bic.png",
                      lambda d: d, "Model ranking: BIC")
    gain_med, gain_n = module_gain(fits, out / "2_module_gain.png")
    drive, share = drive_profile(fits, cfg, out / "3_drive_profile.png")
    pd.DataFrame({"cv_median_pct_worse": cv_med, "bic_median_delta": bic_med}).to_csv(
        out / "main_results_numbers.csv")
    drive.join(share.add_suffix("_share")).to_csv(out / "drive_profile.csv")
    print("module gains (median %, mice > 0.1%):", {k: round(v, 3) for k, v in gain_med.items()}, gain_n)
    print("median drive share:", share.median().round(3).to_dict())
    print("figures in", out)


if __name__ == "__main__":
    main()
