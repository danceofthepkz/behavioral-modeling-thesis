"""Helpers shared by the thesis notebooks: paths, data loading, statistics, plotting."""
import os
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold

# ----------------------------------------------------------------------------- paths
REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"      # saved per-mouse result tables (read and written by the notebooks)
FIGURES = REPO / "figures"      # figures as they appear in the thesis

# The trial data are not stored in this repository (see the README). Point these two
# variables at your own copy to refit; without them the notebooks load the saved tables.
DATA = Path(os.environ.get("CATEGORIZATION_DATA", REPO.parent / "AuditoryCategorizationSwat" / "data"))
RL_DATA = Path(os.environ.get("RL_LADDER_DATA",
                              REPO.parent / "AuditoryCategorizationSwat" / "thesis" / "rl_firebird_v2" / "data"))
TRAINING = DATA / "Trajectories" / "with_bias_learning"   # <mouse>_trainingDataBias.pkl
TESTING = DATA / "Trajectories" / "with_bias_testing"     # <mouse>_biasTestingData.pkl
HAVE_DATA = TRAINING.is_dir() and TESTING.is_dir()

# ----------------------------------------------------------------------------- mice
MICE = ["GS027", "GS028", "GS029", "GS030", "GS037", "GS040", "JC025", "JC028", "JC029", "JC039",
        "JC044", "JC047", "JC048", "JC052", "JC057", "JC059", "JC061", "JC062", "JC067"]
# Groups from the cluster analysis of Collina et al. (2025); JC052 and JC061 were unclassified.
DRIFTING = ["GS037", "GS040", "JC028", "JC029", "JC039", "JC047", "JC059", "JC062"]
STATIONARY = ["GS027", "GS028", "GS029", "GS030", "JC025", "JC044", "JC048", "JC057", "JC067"]


# ----------------------------------------------------------------------------- data
def load_trials(mouse, stage):
    """One mouse's trials for stage 'training' or 'testing'.

    The pickles are written by the original analysis code (helperFns.getD). Returns
    y (1 = chose High), x (signed stimulus evidence, s_high - s_low), s_high, s_low,
    correct, days (trials per session) and raw (the full pickle).
    """
    path = (TRAINING / f"{mouse}_trainingDataBias.pkl" if stage == "training"
            else TESTING / f"{mouse}_biasTestingData.pkl")
    with open(path, "rb") as stream:
        raw = pickle.load(stream)
    choice = np.asarray(raw["y"], dtype=float)
    y = (choice == np.unique(choice).max()).astype(int)   # files code choices as 0/1 or as 1/2
    s_high, s_low = np.ravel(raw["s_high"]).astype(float), np.ravel(raw["s_low"]).astype(float)
    days = np.asarray(raw["dayLength"], dtype=int)
    assert len(y) == len(s_high) == days.sum()
    return dict(y=y, x=s_high - s_low, s_high=s_high, s_low=s_low,
                correct=np.asarray(raw["correct"], dtype=int), days=days, raw=raw)


def history_regressors(y, correct, days):
    """Previous choice c_{t-1} (+1 High, -1 Low) and WSLS w_{t-1} = c_{t-1}(2 r_{t-1} - 1).

    Both come from the previous trial of the same session and are 0 on a session's first trial.
    """
    previous_choice, wsls = np.zeros(len(y)), np.zeros(len(y))
    start = 0
    for length in days:
        stop = start + int(length)
        signed_choice = 2 * y[start:stop - 1] - 1
        previous_choice[start + 1:stop] = signed_choice
        wsls[start + 1:stop] = signed_choice * (2 * correct[start:stop - 1] - 1)
        start = stop
    return previous_choice, wsls


# ----------------------------------------------------------------------------- static GLM
def fit_glm(X, y):
    """Unregularized maximum-likelihood logistic regression."""
    return LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000).fit(X, y)


def cv_log_loss(X, y, test_sets=None, folds=10, seed=0):
    """Held-out log loss (nats per trial). Folds are random trials unless test_sets is given."""
    if test_sets is None:
        test_sets = [test for _, test in KFold(n_splits=folds, shuffle=True, random_state=seed).split(X)]
    p = np.full(len(y), np.nan)
    for test in test_sets:
        train = np.setdiff1d(np.arange(len(y)), test)
        p[test] = fit_glm(X[train], y[train]).predict_proba(X[test])[:, 1]
    return log_loss(y, p, labels=[0, 1])


# ----------------------------------------------------------------------------- statistics
def pct(nats):
    """Gain in nats per trial as % improvement in the per-trial likelihood."""
    return 100 * (np.exp(np.asarray(nats, dtype=float)) - 1)


def sign_flip_p(values):
    """Exact two-sided sign-flip test of mean = 0 across mice (all 2^n sign patterns)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    bits = (np.arange(2 ** (n - 1), dtype=np.uint32)[:, None] >> np.arange(n - 1)) & 1
    signs = np.column_stack((np.ones(len(bits)), 2 * bits.astype(np.int8) - 1))  # first sign fixed: symmetric
    return float(np.mean(np.abs(signs @ v) >= abs(v.sum()) - 1e-12))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def permutation_p(x, y):
    """Exact two-sided permutation test of a difference in group means."""
    values = np.r_[x, y]
    observed = abs(np.mean(x) - np.mean(y))
    hits = total = 0
    for index in combinations(range(len(values)), len(x)):
        mask = np.zeros(len(values), bool)
        mask[list(index)] = True
        hits += abs(values[mask].mean() - values[~mask].mean()) >= observed - 1e-15
        total += 1
    return hits / total


def gain_table(gains, adjust=True):
    """One row per column of `gains` (nats per trial, one row per mouse; positive = better)."""
    rows = [{"comparison": name, "mice improved": f"{(g > 0).sum()}/{len(g)}",
             "mean gain (% per trial)": pct(g.mean()), "median gain (nats)": g.median(),
             "p (sign-flip)": sign_flip_p(g)} for name, g in gains.items()]
    table = pd.DataFrame(rows).set_index("comparison")
    if adjust:
        table["p (Holm)"] = holm(table["p (sign-flip)"])
    return table


def by_group(values):
    """Split a per-mouse Series into the drifting and stationary groups."""
    return values[DRIFTING], values[STATIONARY]


# ----------------------------------------------------------------------------- plotting
BIAS_COLOR = "#FAA61A"   # bias color of the original paper's figures
plt.rcParams.update({"savefig.dpi": 300, "figure.dpi": 100, "font.size": 10})


def clean(ax):
    ax.spines[["right", "top"]].set_visible(False)


def bars(ax, groups, labels, seed=0):
    """Bar = mean, black dots = individual mice, dashed line at zero."""
    rng = np.random.default_rng(seed)
    for i, g in enumerate(groups):
        g = np.asarray(g)
        ax.bar(i, g.mean(), width=0.55, color="tab:blue")
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(g)), g, color="k", alpha=0.4, s=15, zorder=3)
    ax.axhline(0, color="k", ls="--", lw=1.5, zorder=1)
    ax.set_xticks(range(len(groups)), labels)
    clean(ax)


def paired(ax, before, after, labels):
    """Bar = mean, grey lines connect the same mouse."""
    before, after = np.asarray(before), np.asarray(after)
    ax.bar([0, 1], [before.mean(), after.mean()], width=0.5, color="tab:blue")
    for a, b in zip(before, after):
        ax.plot([0, 1], [a, b], color="grey", alpha=0.5, lw=1, zorder=2)
    for i, v in enumerate((before, after)):
        ax.scatter(np.full(len(v), i), v, color="k", alpha=0.4, s=15, zorder=3)
    ax.axhline(0, color="k", ls="--", lw=1.5, zorder=1)
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.6, 1.6)
    clean(ax)


def save(fig, name):
    """Save a figure under figures/ with the file name used in the thesis."""
    path = FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
