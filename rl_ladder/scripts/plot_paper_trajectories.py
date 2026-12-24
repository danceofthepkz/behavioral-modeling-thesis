"""Learning trajectories, real vs simulated, drawn exactly like Collina et al. Fig. 4C.

Method and format follow the original repository (Figure4.ipynb, cell "Figure 4C"):
  * simulate the fitted model on the mouse's own stimulus sequence (`reps` runs);
  * per trial, mean conditional accuracy over runs and its SEM (std / sqrt(reps));
  * smooth with the original clusteringFns.smoothLearningTraces
    (nPoints=400, smoothF=5, smooth2=5): rolling window of N/5 trials, binned to
    400 points across the learning period, then a 5-bin rolling mean;
  * real trace solid (lw 2), model dashed (lw 1) with a +/- SEM band, colours
    s_low / s_high from plotFns, dashed line at 0.5, y from -0.05 to 1.05,
    no x ticks, x label "Sessions", y label "Conditional Accuracy", 2 x 1.8 in.
As in the original, the Low trace shows 1 - accuracy on Low trials
(= P(choose High | Low)) and the High trace accuracy on High trials, so the two
traces separate as the mouse learns.

    python scripts/plot_paper_trajectories.py --run results/firebird/v023/runs/main_ladder_v023
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rl_ladder.config import apply_overrides, load_default
from rl_ladder.data import load_mouse, resolve_mice
from rl_ladder.models import kernel
from rl_ladder.models.registry import canonical_name, reset_flags
from rl_ladder.preprocess import preprocess
from rl_ladder.service import context, seed_for

N_POINTS, SMOOTH_F, SMOOTH_2 = 400, 5, 5


def original_modules(orig):
    sys.path.insert(0, str(orig))
    import clusteringFns as clf  # noqa: E402  (original authors' code)
    import plotFns as psyplt  # noqa: E402
    return clf, psyplt


def conditional(correct, stim):
    """Per-trial accuracy split by category, NaN on the other category (as in simulateFromFit)."""
    correct = np.atleast_2d(correct).astype(float)
    return np.where(stim == 0, correct, np.nan), np.where(stim == 1, correct, np.nan)


def traces(clf, trials, spec, theta, reset, reps, seed):
    real_low, real_high = conditional(trials.choice == trials.stim, trials.stim)
    rng = np.random.default_rng(seed)
    sims = np.array([kernel.simulate_arrays(spec, theta, trials.stim, trials.new_session, reset,
                                            "replay", 3, rng)[0] for _ in range(reps)])
    sim_low, sim_high = conditional(sims == trials.stim, trials.stim)
    mean_low, mean_high = np.nanmean(sim_low, 0), np.nanmean(sim_high, 0)
    sem_low, sem_high = np.nanstd(sim_low, 0) / np.sqrt(reps), np.nanstd(sim_high, 0) / np.sqrt(reps)
    kw = dict(nPoints=N_POINTS, smoothF=SMOOTH_F, smooth2=SMOOTH_2)
    n, sim_tr = clf.smoothLearningTraces(mean_low, mean_high, **kw)[0:2]
    _, sim_sd = clf.smoothLearningTraces(sem_low, sem_high, **kw)[0:2]
    sim_sd = sim_sd.copy()
    sim_sd[0:n] = 1 - sim_sd[0:n]  # undo the 1 - x applied to the Low half, as in Figure4.ipynb
    _, raw_tr = clf.smoothLearningTraces(real_low[0], real_high[0], **kw)[0:2]
    return n, raw_tr, sim_tr, sim_sd


def panel(ax, psyplt, n, raw, sim, sd, title=None, bold=False):
    x = np.arange(n)
    low, high = psyplt.getColors("s_low"), psyplt.getColors("s_high")
    ax.plot(x, raw[0:n], linewidth=2, color=low, zorder=5)
    ax.plot(x, raw[n:2 * n], linewidth=2, color=high, zorder=5)
    ax.plot(x, sim[0:n], linewidth=1, linestyle="--", color=low, zorder=3)
    ax.fill_between(x, sim[0:n] - sd[0:n], sim[0:n] + sd[0:n], facecolor=low, zorder=1, alpha=0.2)
    ax.plot(x, sim[n:2 * n], linewidth=1, linestyle="--", color=high, zorder=3)
    ax.fill_between(x, sim[n:2 * n] - sd[n:2 * n], sim[n:2 * n] + sd[n:2 * n], facecolor=high,
                    zorder=1, alpha=0.2)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.5, color="k", linestyle="--", linewidth=0.8)
    ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1)
    if title:
        ax.set_title(title, fontsize=8, loc="left", fontweight="bold" if bold else "normal")


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rc("font", family="Arial", size=8)
    return plt


def replicate_fig4c(clf, psyplt, orig, out, reps):
    """Fig. 4C with the published parameters: JC025 (simple) and JC059 (choice-history)."""
    plt = setup_plt()
    ctx = context()
    cfg = apply_overrides(load_default(), {"data.variant": "paper", "preprocess.correction": "include",
                                           "model.session_reset": []})
    reset = reset_flags([])
    pub = {3: pd.read_csv(orig / "data/RL_Data/fits_3param_081123.csv"),
           4: pd.read_csv(orig / "data/RL_Data/fits_4param_231023.csv")}
    fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.8), sharey=True)
    for ax, (mouse, k, model, label) in zip(axs, [("JC025", 3, "A0", "Simple model"),
                                                  ("JC059", 4, "B0", "Choice-history model")]):
        row = pub[k][(pub[k]["index"] == mouse) & (pub[k]["Unnamed: 0"] == 0)].iloc[0]
        values = {"alpha": row["alpha"], "b": row["bias"], "q0": row["init_Q"]}
        if k == 4:
            values["gamma"] = float(np.exp(-row["beta"]))
        spec = ctx.models[model]
        trials, _ = preprocess(load_mouse(mouse, cfg), cfg)
        n, raw, sim, sd = traces(clf, trials, spec, spec.theta(values), reset, reps,
                                 seed_for(2021, "fig4c", mouse))
        panel(ax, psyplt, n, raw, sim, sd, f"{mouse} — {label}")
        ax.set_xlabel("Sessions")
    axs[0].set_ylabel("Conditional Accuracy")
    fig.tight_layout()
    fig.savefig(out / "fig4c_replication.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "fig4c_replication.svg", bbox_inches="tight")
    plt.close(fig)


def per_mouse(clf, psyplt, run, policy, out, reps, mice):
    plt = setup_plt()
    ctx = context()
    plan = json.loads((run / "plan.json").read_text())
    unit = next(u for u in plan["units"] if u["variant"].endswith(policy))
    cfg = apply_overrides(load_default(), {})
    cfg.update({k: unit["cfg"][k] for k in ("data", "preprocess", "model")})
    reset = reset_flags(cfg["model"]["session_reset"])
    fits = pd.read_csv(run / "summary" / "fits.csv")
    fits["model"] = fits["model"].map(canonical_name)
    fits = fits[fits.variant.str.endswith(policy)]
    order = ["M1", "M2", "S0", "S+R", "S+C", "S+F", "S+R+C", "S+R+F", "S+F+C", "S+R+F+C",
             "A0", "A+C", "A+F", "A+F+C", "B0", "B+C", "B+F", "B+F+C"]
    for mouse in mice:
        f = fits[fits.mouse == mouse].set_index("model")
        if f.empty:
            continue
        trials, _ = preprocess(load_mouse(mouse, cfg), cfg)
        delta = f["bic"] - f["bic"].min()
        fig, axs = plt.subplots(4, 5, figsize=(10, 7.6), sharey=True)
        for ax, model in zip(axs.ravel(), order):
            if model not in f.index:
                ax.set_visible(False)
                continue
            row = f.loc[model]
            spec = ctx.models[model]
            theta = spec.theta({k[2:]: row[k] for k in row.index if k.startswith("p_") and pd.notna(row[k])})
            n, raw, sim, sd = traces(clf, trials, spec, theta, reset, reps,
                                     seed_for(2021, "traj", mouse, model))
            dv = delta[model]
            panel(ax, psyplt, n, raw, sim, sd,
                  f"{model}   " + ("best BIC" if dv == 0 else f"ΔBIC +{dv:.0f}"), bold=dv == 0)
        for ax in axs.ravel()[len(order):]:
            ax.set_visible(False)
        for ax in axs[:, 0]:
            ax.set_ylabel("Conditional Accuracy")
        for ax in axs[-1]:
            ax.set_xlabel("Sessions")
        axs[-1][2].set_xlabel("Sessions")
        fig.suptitle(f"{mouse}: real (solid) vs simulated (dashed, ±SEM, {reps} runs)",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"traj_{mouse}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="session_reset=wsls+feedback")
    ap.add_argument("--orig", default=str(Path(__file__).resolve().parents[3] / "AuditoryCategorizationSwat"),
                    help="path to the original CategorizationStrategies repository")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--dataset", default="paper19")
    args = ap.parse_args()
    run, orig = Path(args.run), Path(args.orig)
    out = run / "figures" / f"paper_style_{args.policy.split('=')[-1]}"
    out.mkdir(parents=True, exist_ok=True)
    clf, psyplt = original_modules(orig)
    replicate_fig4c(clf, psyplt, orig, out, args.reps)
    mice, _ = resolve_mice(args.dataset, context().datasets)
    per_mouse(clf, psyplt, run, args.policy, out, args.reps, mice)
    print("figures in", out)


if __name__ == "__main__":
    main()
