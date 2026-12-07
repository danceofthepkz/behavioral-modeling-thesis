"""Export the thesis results shown on the website to docs/.../thesis.json.

No model is refitted. Sources:
  AuditoryCategorizationSwat/thesis/*.csv                 static GLM and PsyTrack tables
  AuditoryCategorizationSwat/data/Trajectories/with_bias_learning/*.pkl
                                                          PsyTrack fits saved with the published analysis
  rl_ladder/results/firebird/kfold/...                    five-fold session CV of the 18 RL models
  rl_ladder/results/firebird/v023/...                     full-data fits (BIC, simulations)
  rl_ladder/results/firebird_analysis/recovery_v024/      model recovery
  thesis_rl_draft/figures/compare/make_compare.py         choice-kernel term vs PsyTrack bias

Simulated session curves are regenerated with rl_ladder.figures.simulate_ppc (same seed
and 50 simulations as the saved figures) and checked against the saved ppc_metrics.csv.

Run from the repository root:
  RL_LADDER_DATA=../AuditoryCategorizationSwat/thesis/rl_firebird_v2/data PYTHONPATH=rl_ladder \
    ../.venv/bin/python audit/export_thesis.py
"""
import importlib.util
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
TOP = REPO.parent
RL = REPO / "rl_ladder"
SWAT = TOP / "AuditoryCategorizationSwat"
T = SWAT / "thesis"
OUT = REPO / "docs/auditory_categorization_learning/thesis.json"
POLICY = "wsls+feedback"
VARIANT = "paper19__session_reset=" + POLICY
sys.path.insert(0, str(RL))

ORDER = ["M1", "M2", "S0", "S+R", "S+C", "S+F", "S+R+C", "S+R+F", "S+F+C", "S+R+F+C",
         "A0", "A+C", "A+F", "A+F+C", "B0", "B+C", "B+F", "B+F+C"]
GROUPS = {m: g for g, ms in yaml.safe_load(open(RL / "config/datasets.yml"))["groups"]["paper_clusters"].items()
          for m in ms}


def r(values, digits=4):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.asarray(values, float).ravel()]


def binned(series, edges):
    return r([np.mean(series[a:b]) for a, b in zip(edges[:-1], edges[1:])], 3)


def bin_edges(n, target=600):
    size = max(1, int(np.ceil(n / target)))
    edges = list(range(0, n, size)) + [n]
    return np.array(edges), size


def static_glm(mice):
    full = pd.read_csv(T / "static_glm_testing_model_comparison.csv")
    full = full[full.model == "+ previous choice + WSLS"].set_index("mouse").loc[mice]
    both = pd.read_csv(T / "static_glm_training_vs_testing_weights.csv").set_index("mouse").loc[mice]
    gains = pd.read_csv(T / "static_glm_testing_history_summary.csv").set_index("mouse").loc[mice]
    assert np.allclose(full.stimulus_weight, both.stimulus_weight_testing, atol=0.2)
    tests = pd.read_csv(T / "static_glm_testing_tests.csv")
    return {
        "weights": [{"key": k, "label": label, "testing": r(full[c]), "training": r(both[tr])}
                    for k, label, c, tr in [
                        ("bias", "Bias", "bias", "bias_training"),
                        ("stimulus", "Stimulus", "stimulus_weight", "stimulus_weight_training"),
                        ("choice", "Previous choice", "perseveration_weight", "perseveration_weight_training"),
                        ("wsls", "Win–stay, lose–switch", "wsls_weight", "wsls_weight_training")]],
        "gains": [{"label": label, "values": r(gains[c], 6)} for label, c in [
            ("Two stimulus weights", "gain_two_vs_one_weight"), ("+ Previous choice", "gain_choice_vs_base"),
            ("+ WSLS", "gain_wsls_vs_base"), ("+ Both", "gain_full_vs_base")]],
        "stimulusGain": r(gains.gain_stim_vs_bias_only, 6),
        "tests": json.loads(tests.to_json(orient="records")),
    }


def psytrack(mice):
    tr = pd.read_csv(T / "psytrack_all_old_mice_comparison.csv").set_index("mouse").loc[mice]
    te = pd.read_csv(T / "psytrack_testing_comparison.csv").set_index("mouse").loc[mice]
    static = pd.read_csv(T / "static_glm_results.csv").set_index("mouse").loc[mice]
    hd = pd.read_csv(T / "psytrack_history_model_comparison.csv").set_index("mouse").loc[mice]
    hs = pd.read_csv(T / "static_glm_history_summary.csv").set_index("mouse").loc[mice]
    traj = {}
    for m in mice:
        D = pickle.load(open(SWAT / "data/Trajectories/with_bias_learning" / f"{m}_trainingDataBias.pkl", "rb"))
        names = sorted(D["psytrack"]["weights"])
        w = np.asarray(D["psytrack"]["wMode"])
        days = np.asarray(D["dayLength"]).astype(int)
        n = w.shape[1]
        assert days.sum() == n == static.n_trials[m], m
        edges, size = bin_edges(n)
        traj[m] = {"n": int(n), "bin": int(size), "x": r((edges[:-1] + edges[1:] - 1) / 2, 1),
                   "sessions": np.cumsum(days)[:-1].tolist(),
                   "bias": binned(w[names.index("bias")], edges),
                   "high": binned(w[names.index("s_high")], edges),
                   "low": binned(w[names.index("s_low")], edges),
                   "biasRange": r([w[names.index("bias")].min(), w[names.index("bias")].max()], 2)}
    return {
        "trajectories": traj,
        "gainTraining": r(tr.static_one_cv_log_loss - tr.psytrack_one_cv_log_loss, 6),
        "gainTesting": r(te.gain_psytrack_vs_static_one, 6),
        "gainTestingVsHistory": r(te.gain_psytrack_vs_static_full, 6),
        "historyStatic": r(hs.gain_full_vs_base, 6),
        "historyDynamic": r(hd.gain_full_vs_base, 6),
        "tests": json.loads(pd.read_csv(T / "psytrack_training_vs_testing_tests.csv").to_json(orient="records")),
    }


def ladder(mice):
    s = pd.read_csv(RL / "results/firebird/kfold/runs/main_ladder_kfold/summary/cv_scores.csv")
    assert s.verified.all()
    cv = s[s.variant == VARIANT].pivot(index="mouse", columns="model", values="cv_nll_per_trial").loc[mice, ORDER]
    assert cv.shape == (19, 18) and cv.notna().all().all()
    stats = pd.read_csv(RL / "results/firebird_analysis/main_ladder_kfold/group_c_gain_kfold.csv")
    stats = stats[stats.reset == POLICY]
    contrasts = pd.read_csv(RL / "results/firebird_analysis/main_ladder_kfold/paired_contrasts_kfold.csv")
    return cv, {
        "models": ORDER,
        "cv": {m: r(cv[m], 12) for m in ORDER},  # full precision so that only exact ties count as ties
        "groupTests": json.loads(stats.to_json(orient="records")),
        "contrastColumns": list(contrasts.columns),
    }, contrasts


def simulations(mice):
    from rl_ladder.figures import delta_bic_table, load_fit_run, simulate_ppc
    from rl_ladder.service import context
    ctx = context()
    plan = json.load(open(RL / "results/firebird/v023/runs/main_ladder_v023/plan.json"))
    cfg = next(u["cfg"] for u in plan["units"] if u["variant"] == VARIANT)  # settings saved with the run
    fits = load_fit_run(RL / "results/firebird/v023/runs/main_ladder_v023", VARIANT)
    delta = delta_bic_table(fits, ORDER)
    ppc, metrics = simulate_ppc(ctx, fits, mice, ORDER, cfg, 50)
    saved = pd.read_csv(RL / "results/firebird/v023/runs/main_ladder_v023/figures" / ("ppc_" + POLICY) / "ppc_metrics.csv")
    a = metrics.set_index(["mouse", "model"]).mean_abs_error
    b = saved.set_index(["mouse", "model"]).mean_abs_error.loc[a.index]
    worst = float(np.max(np.abs(a - b)))
    assert worst < 1e-12, f"simulated curves differ from the saved ppc_metrics.csv (max {worst})"
    out = {}
    for m in mice:
        real = ppc[(m, ORDER[0])][0]
        out[m] = {"real": {"high": r(real[:, 0], 3), "low": r(real[:, 1], 3)}, "models": {}}
        for model in ORDER:
            _, mean, lo, hi = ppc[(m, model)]
            out[m]["models"][model] = {
                "high": r(mean[:, 0], 3), "low": r(mean[:, 1], 3),
                "highBand": [r(lo[:, 0], 3), r(hi[:, 0], 3)], "lowBand": [r(lo[:, 1], 3), r(hi[:, 1], 3)],
                "mae": round(float(a[(m, model)]), 4), "dBic": round(float(delta.at[m, model]), 1)}
    return metrics, out, worst, plan.get("code_version")


def comparison(mice):
    spec = importlib.util.spec_from_file_location("make_compare", TOP / "thesis_rl_draft/figures/compare/make_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = pd.read_csv(mod.HERE / "compare_bias_tracking.csv").set_index("mouse")
    mod.HERE = Path(tempfile.mkdtemp())  # do not overwrite the thesis CSV
    df, traj = mod.run()
    df = df.set_index("mouse").loc[mice]
    cols = ["r_C_term", "r_C_between_sessions", "r_C_within_sessions", "A0_bias_vs_trial_abs_r",
            "sd_psy_bias", "sd_C_term", "sd_A0_bias"]
    assert np.allclose(df[cols], saved.loc[mice, cols], atol=1e-9)
    out = {}
    for m in mice:
        t = traj[m]
        n = len(t["b0"])
        edges, size = bin_edges(n)
        out[m] = {"n": n, "bin": int(size), "x": r((edges[:-1] + edges[1:] - 1) / 2, 1),
                  "sessions": np.cumsum(t["days"])[:-1].tolist(),
                  "psytrack": binned(t["b0"], edges), "cterm": binned(t["cterm"], edges), "a0": binned(t["a0"], edges),
                  **{k: round(float(df.at[m, c]), 4) for k, c in [
                      ("r", "r_C_term"), ("rBetween", "r_C_between_sessions"), ("rWithin", "r_C_within_sessions"),
                      ("alphaC", "alpha_c"), ("betaC", "beta_c")]}}
    return df, out


def recovery():
    d = RL / "results/firebird_analysis/recovery_v024"
    counts = pd.read_csv(d / f"confusion_counts__{POLICY}.csv", index_col=0).loc[ORDER, ORDER]
    rates = pd.read_csv(d / "module_detection.csv")
    return {"models": ORDER, "counts": counts.to_numpy().astype(int).tolist(),
            "detection": json.loads(rates.to_json(orient="records"))}


def main():
    mice = ["GS027", "GS028", "GS029", "GS030", "GS037", "GS040", "JC025", "JC028", "JC029", "JC039",
            "JC044", "JC047", "JC048", "JC052", "JC057", "JC059", "JC061", "JC062", "JC067"]
    assert set(GROUPS) <= set(mice) and len(GROUPS) == 17
    pct = lambda nats: 100 * (np.exp(np.asarray(nats, float)) - 1)
    st, ps = static_glm(mice), psytrack(mice)
    cv, lad, contrasts = ladder(mice)
    metrics, sims, sim_error, _ = simulations(mice)
    cmp_df, cmp = comparison(mice)
    data = {"mice": mice, "groups": {m: GROUPS.get(m, "unclassified") for m in mice}, "policy": POLICY,
            "static": st, "psytrack": ps, "ladder": lad, "simulations": sims, "comparison": cmp,
            "recovery": recovery()}
    OUT.write_text(json.dumps(data, separators=(",", ":")))

    # Numbers quoted in the article text
    w = {x["key"]: np.array(x["testing"]) for x in st["weights"]}
    tr = {x["key"]: np.array(x["training"]) for x in st["weights"]}
    print("size (KB)", OUT.stat().st_size // 1024, "| simulation check, max abs diff", sim_error)
    print("static testing: stim median %.2f (training %.2f); bias %.2f..%.2f; choice>0 %d median %.2f; wsls<0 %d median %.2f"
          % (np.median(w["stimulus"]), np.median(tr["stimulus"]), w["bias"].min(), w["bias"].max(),
             (w["choice"] > 0).sum(), np.median(w["choice"]), (w["wsls"] < 0).sum(), np.median(w["wsls"])))
    print("static stimulus gain: %d/19, mean %.1f%%" % ((np.array(st["stimulusGain"]) > 0).sum(), pct(st["stimulusGain"]).mean()))
    for g in st["gains"]:
        v = np.array(g["values"]); print("  ", g["label"], "%d/19 mean %.2f%%" % ((v > 0).sum(), pct(v).mean()))
    for k in ("gainTraining", "gainTesting", "gainTestingVsHistory", "historyStatic", "historyDynamic"):
        v = np.array(ps[k]); print("psytrack", k, "%d/19 mean %.2f%% median %.4f" % ((v > 0).sum(), pct(v).mean(), np.median(v)))
    best = cv.sub(cv.min(axis=1), axis=0)
    med = pd.Series(np.median(pct(best), axis=0), index=ORDER).sort_values()
    print("ladder median % worse than best:\n", med.round(2).to_string())
    for a, b in [("S+C", "S0"), ("A+C", "A0"), ("B+C", "B0"), ("S+F", "S0"), ("A+F", "A0"), ("B+F", "B0"), ("S+R", "S0"), ("B0", "A0")]:
        g = cv[b] - cv[a]; print("  %s vs %s: %d/19 mean %.2f%%" % (a, b, (g > 0).sum(), pct(g).mean()))
    print(pd.DataFrame(lad["groupTests"])[["contrast", "drift_pos", "stat_pos", "p_perm"]].to_string())
    m = metrics.set_index(["mouse", "model"]).mean_abs_error.unstack()[ORDER]
    with_c = [x for x in ORDER if x.endswith("C")]
    without = [x for x in ORDER if not x.endswith("C") and x not in ("M1", "M2")]
    print("simulation MAE median with C %.3f, without C %.3f; mice whose best model has C: %d"
          % (np.median(m[with_c]), np.median(m[without]), m.idxmin(axis=1).isin(with_c).sum()))
    print("C term vs PsyTrack bias: median r %.2f (%d/19 >0); between %.2f (%d); within %.2f (%d); A0 |r| with trial %.3f; SD psy %.2f C %.2f A0 %.2f"
          % (cmp_df.r_C_term.median(), (cmp_df.r_C_term > 0).sum(), cmp_df.r_C_between_sessions.median(),
             (cmp_df.r_C_between_sessions > 0).sum(), cmp_df.r_C_within_sessions.median(),
             (cmp_df.r_C_within_sessions > 0).sum(), cmp_df.A0_bias_vs_trial_abs_r.median(),
             cmp_df.sd_psy_bias.median(), cmp_df.sd_C_term.median(), cmp_df.sd_A0_bias.median()))
    print(pd.DataFrame(data["recovery"]["detection"]).to_string())


if __name__ == "__main__":
    main()
