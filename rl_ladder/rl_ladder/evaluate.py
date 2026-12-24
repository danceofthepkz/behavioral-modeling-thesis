"""Evaluate stage: information criteria and optional chronological CV.

BIC = 2 NLL + k ln(n_lik), where n_lik counts the trials in the likelihood
(correction trials are excluded under the default `mask` policy). BIC is a
descriptive approximation, unreliable at parameter boundaries; check `at_bound`.

Chronological CV (evaluate.cv.method = chrono) fits on the first `train_frac`
of sessions and scores the remaining sessions. Learning continues through the
test block from the observed choices, so this measures conditional
next-choice prediction, not an open-loop forecast.

Session-interleaved K-fold CV (evaluate.cv.method = session_kfold) assigns the
i-th session (in date order) to fold i mod n_folds. Each fold is scored with
parameters fitted to the other folds, so every scored trial is held out exactly
once and every stage of learning contributes to the score. As in chrono CV,
the model state is updated on every trial from the observed choices; only the
likelihood weights change between training and scoring.
"""

import numpy as np

from .fit.mle import fit_mle
from .models import kernel
from .provenance import environment_record, trial_signature


def info_criteria(nll, k, n):
    return {"bic": float(2 * nll + k * np.log(n)), "aic": float(2 * nll + 2 * k),
            "nll_per_trial": float(nll / n)}


def chronological_split(trials, lik, train_frac):
    """Return a validated session split before an optimizer is called."""
    if not np.isfinite(train_frac) or not 0 < train_frac < 1:
        raise ValueError("CV train_frac must lie strictly between 0 and 1")
    sessions = np.unique(trials.session)
    n_train = int(round(train_frac * len(sessions)))
    if n_train < 1 or n_train >= len(sessions):
        raise ValueError(f"cannot split {len(sessions)} sessions at train_frac={train_frac}")
    in_train = np.isin(trials.session, sessions[:n_train])
    if (lik * in_train).sum() <= 0 or (lik * ~in_train).sum() <= 0:
        raise ValueError("CV train and test blocks must both contain scored trials")
    return sessions, n_train, in_train


def session_kfold_split(trials, lik, n_folds):
    """Fold index per trial: the i-th session (chronological) goes to fold i mod n_folds."""
    if isinstance(n_folds, bool) or int(n_folds) != n_folds or n_folds < 2:
        raise ValueError("CV n_folds must be an integer >= 2")
    n_folds = int(n_folds)
    sessions = np.unique(trials.session)
    if len(sessions) < n_folds:
        raise ValueError(f"cannot split {len(sessions)} sessions into {n_folds} folds")
    fold = np.searchsorted(sessions, trials.session) % n_folds
    for f in range(n_folds):
        test = fold == f
        if (lik * test).sum() <= 0 or (lik * ~test).sum() <= 0:
            raise ValueError(f"CV fold {f}: training and test parts must both contain scored trials")
    return sessions, fold


def _check_training_fit(spec, trials, train_lik, reset, fit, seed, parent_nll, indices, atol):
    """Shared checks of one saved training fit; returns its reproduced training NLL."""
    if fit["seed"] != seed or fit["n_lik"] != float(train_lik.sum()):
        raise ValueError("CV training seed or scored-trial count is inconsistent")
    theta = np.asarray(fit["theta"], dtype=float)
    if not np.array_equal(theta, spec.theta(fit["params"])):
        raise ValueError("CV theta and named training parameters disagree")
    train_nll = kernel.nll(spec, theta, trials, train_lik, reset)
    if not (np.isfinite(train_nll) and abs(train_nll - fit["nll"]) <= atol):
        raise ValueError("CV saved score does not match the archived training parameters")
    starts = fit["start_records"]
    selected = fit["selected_start_index"]
    if not (len(starts) == fit["n_starts"] and 0 <= selected < len(starts)
            and sum(bool(s["selected"]) for s in starts) == 1
            and starts[selected]["selected"]
            and np.array_equal(starts[selected]["theta"], theta)
            and abs(starts[selected]["nll"]-train_nll) <= atol
            and starts[selected]["success"] == fit["success"]):
        raise ValueError("CV optimizer start records are incomplete or inconsistent")
    if fit["n_failed"] != sum(not s["success"] for s in starts):
        raise ValueError("CV failed-start count disagrees with optimizer records")
    warm = [s for s in starts if s["kind"] == "warm"]
    if len(warm) != len(parent_nll):
        raise ValueError("CV training-parent start records are incomplete")
    if set(indices) != set(parent_nll) or set(indices.values()) != {s["index"] for s in warm}:
        raise ValueError("CV training-parent start indices are inconsistent")
    for parent, parent_score in parent_nll.items():
        start = starts[indices[parent]]
        feasible = kernel.nll(spec, np.asarray(start["initial_theta"]), trials, train_lik, reset)
        if abs(feasible-parent_score) > atol:
            raise ValueError("CV training-parent start does not reproduce its parent's score")
    if parent_nll and train_nll > min(parent_nll.values()) + 1e-4:
        raise ValueError("CV training optimum is worse than a feasible nested-parent solution")
    return float(train_nll)


def _check_record_header(spec, trials, lik, reset, r, schema):
    if not r or r.get("schema_version") != schema:
        raise ValueError("CV training record unavailable; legacy scores cannot be reconstructed")
    if r["spec"] != spec.to_dict():
        raise ValueError("CV model specification differs from the archived record")
    if r["input_sha256"] != trial_signature(trials, lik):
        raise ValueError("CV processed data or likelihood weights differ from the archived record")
    if list(map(int, reset)) != r["reset_flags"]:
        raise ValueError("CV reset policy differs from the archived record")
    env = r["environment"]
    if not env.get("python") or not env.get("numpy_build_config") or not all(
            env.get("packages", {}).get(p) for p in ("numpy", "scipy", "numba")):
        raise ValueError("CV numerical environment record is incomplete")


def verify_kfold_record(spec, trials, lik, reset, result, atol=1e-8):
    """Reevaluate every fold's archived training parameters without optimization."""
    r = result.get("cv_record")
    _check_record_header(spec, trials, lik, reset, r, schema=2)
    if r.get("method") != "session_kfold":
        raise ValueError("CV record is not a session K-fold record")
    sessions, fold = session_kfold_split(trials, lik, r["n_folds"])
    if len(r["folds"]) != r["n_folds"] or result["cv_n_folds"] != r["n_folds"]:
        raise ValueError("CV fold records are incomplete")
    total, train_errors, test_errors, converged = 0.0, [], [], True
    for f, rec in enumerate(r["folds"]):
        test = fold == f
        expected = {"fold": f, "test_sessions": sessions[np.arange(len(sessions)) % r["n_folds"] == f].tolist(),
                    "n_train_trials": int((~test).sum()), "n_test_trials": int(test.sum()),
                    "n_train_scored": float((lik*~test).sum()), "n_test_scored": float((lik*test).sum())}
        if {k: rec.get(k) for k in expected} != expected:
            raise ValueError(f"CV fold {f} session split differs from the archived record")
        fit = rec["training_fit"]
        indices = rec.get("training_parent_start_indices", {})
        train_nll = _check_training_fit(spec, trials, lik*~test, reset, fit, r["seed"] + f,
                                        rec.get("training_parent_nll", {}), indices, atol)
        test_nll = kernel.nll(spec, np.asarray(fit["theta"], dtype=float), trials, lik*test, reset)
        if not (np.isfinite(test_nll) and abs(test_nll - rec["test_nll"]) <= atol):
            raise ValueError(f"CV fold {f} saved test score does not match its training parameters")
        train_errors.append(abs(train_nll - fit["nll"]))
        test_errors.append(abs(test_nll - rec["test_nll"]))
        converged &= bool(fit["success"])
        total += test_nll
    n = float(lik.sum())
    checks = [(total, result["cv_test_nll"]), (n, result["cv_n_test"]),
              (total/n, result["cv_nll_per_trial"])]
    if not all(np.isfinite(a) and np.isfinite(b) and abs(a-b) <= atol*len(r["folds"]) for a, b in checks):
        raise ValueError("CV pooled score does not match the fold scores")
    if result["cv_success"] != converged:
        raise ValueError("CV convergence flags are inconsistent")
    return {"passed": True, "training_converged": converged, "train_nll": None, "test_nll": float(total),
            "train_nll_abs_error": float(max(train_errors)),
            "test_nll_abs_error": float(max(test_errors)), "atol": atol}


def verify_any_cv_record(spec, trials, lik, reset, result, atol=1e-8):
    method = result.get("cv_record", {}).get("method", "chrono")
    if method == "session_kfold":
        return verify_kfold_record(spec, trials, lik, reset, result, atol)
    return verify_cv_record(spec, trials, lik, reset, result, atol)


def verify_cv_record(spec, trials, lik, reset, result, atol=1e-8):
    """Reevaluate archived training/test parameters without any optimization.

    Convergence is reported separately: an exactly reproducible score need not
    come from a successful optimizer run, much less a global optimum.
    """
    r = result.get("cv_record")
    if not r or r.get("schema_version") != 1:
        raise ValueError("CV training record unavailable; legacy scores cannot be reconstructed")
    if r["spec"] != spec.to_dict():
        raise ValueError("CV model specification differs from the archived record")
    if r["input_sha256"] != trial_signature(trials, lik):
        raise ValueError("CV processed data or likelihood weights differ from the archived record")
    if list(map(int, reset)) != r["reset_flags"]:
        raise ValueError("CV reset policy differs from the archived record")
    env = r["environment"]
    if not env.get("python") or not env.get("numpy_build_config") or not all(
            env.get("packages", {}).get(p) for p in ("numpy", "scipy", "numba")):
        raise ValueError("CV numerical environment record is incomplete")
    sessions, n_train, train = chronological_split(trials, lik, r["train_frac"])
    split = r["split"]
    expected = {"train_sessions": sessions[:n_train].tolist(), "test_sessions": sessions[n_train:].tolist(),
                "n_train_trials": int(train.sum()), "n_test_trials": int((~train).sum()),
                "n_train_scored": float((lik*train).sum()), "n_test_scored": float((lik*~train).sum())}
    if split != expected or result["cv_train_sessions"] != n_train:
        raise ValueError("CV session split differs from the archived record")
    fit = r["training_fit"]
    if fit["seed"] != r["seed"] or fit["n_lik"] != expected["n_train_scored"]:
        raise ValueError("CV training seed or scored-trial count is inconsistent")
    if result["cv_success"] != fit["success"]:
        raise ValueError("CV convergence flags are inconsistent")
    theta = np.asarray(fit["theta"], dtype=float)
    if not np.array_equal(theta, spec.theta(fit["params"])):
        raise ValueError("CV theta and named training parameters disagree")
    train_nll = kernel.nll(spec, theta, trials, lik*train, reset)
    test_nll = kernel.nll(spec, theta, trials, lik*~train, reset)
    checks = [(train_nll, fit["nll"]), (test_nll, result["cv_test_nll"]),
              (float((lik*~train).sum()), result["cv_n_test"]),
              (test_nll/(lik*~train).sum(), result["cv_nll_per_trial"])]
    if not all(np.isfinite(a) and np.isfinite(b) and abs(a-b) <= atol for a, b in checks):
        raise ValueError("CV saved score does not match the archived training parameters")
    starts = fit["start_records"]
    selected = fit["selected_start_index"]
    if not (len(starts) == fit["n_starts"] and 0 <= selected < len(starts)
            and sum(bool(s["selected"]) for s in starts) == 1
            and starts[selected]["selected"]
            and np.array_equal(starts[selected]["theta"], theta)
            and abs(starts[selected]["nll"]-train_nll) <= atol
            and starts[selected]["success"] == fit["success"]):
        raise ValueError("CV optimizer start records are incomplete or inconsistent")
    if fit["n_failed"] != sum(not s["success"] for s in starts):
        raise ValueError("CV failed-start count disagrees with optimizer records")
    parent_nll = r.get("training_parent_nll", {})
    warm = [s for s in starts if s["kind"] == "warm"]
    if len(warm) != len(parent_nll):
        raise ValueError("CV training-parent start records are incomplete")
    indices = r.get("training_parent_start_indices", {})
    if set(indices) != set(parent_nll) or set(indices.values()) != {s["index"] for s in warm}:
        raise ValueError("CV training-parent start indices are inconsistent")
    for parent, parent_score in parent_nll.items():
        start = starts[indices[parent]]
        feasible = kernel.nll(spec, np.asarray(start["initial_theta"]), trials, lik*train, reset)
        if abs(feasible-parent_score) > atol:
            raise ValueError("CV training-parent start does not reproduce its parent's score")
    if parent_nll and train_nll > min(parent_nll.values()) + 1e-4:
        raise ValueError("CV training optimum is worse than a feasible nested-parent solution")
    return {"passed": True, "training_converged": bool(fit["success"]),
            "train_nll": float(train_nll), "test_nll": float(test_nll),
            "train_nll_abs_error": float(abs(train_nll-fit["nll"])),
            "test_nll_abs_error": float(abs(test_nll-result["cv_test_nll"])), "atol": atol}


def chrono_cv(spec, trials, lik, reset, fit_cfg, seed, train_frac, *,
              warm_starts=(), training_parent_nll=None):
    sessions, n_train, in_train = chronological_split(trials, lik, train_frac)
    train_lik = lik * in_train
    test_lik = lik * ~in_train
    # Never warm-start from full-data optima: they contain held-out information.
    res = fit_mle(spec, trials, train_lik, reset, fit_cfg, seed,
                  warm_starts=warm_starts, record_starts=True)
    test_nll = kernel.nll(spec, np.array(res["theta"]), trials, test_lik, reset)
    n_test = float(test_lik.sum())
    out = {"cv_train_sessions": n_train, "cv_test_nll": float(test_nll), "cv_n_test": n_test,
           "cv_nll_per_trial": float(test_nll/n_test), "cv_success": bool(res["success"]),
           "cv_record": {"schema_version": 1, "method": "chrono", "seed": int(seed),
               "train_frac": float(train_frac), "spec": spec.to_dict(),
               "input_sha256": trial_signature(trials, lik),
               "reset_flags": list(map(int, reset)), "fit_config": dict(fit_cfg),
               "warm_starts_used": bool(warm_starts),
               "training_parent_nll": dict(training_parent_nll or {}),
               "training_parent_start_indices": {name: i for i, name in enumerate(training_parent_nll or {})},
               "prediction": "conditional next-choice; observed-history updates in test block",
               "split": {"train_sessions": sessions[:n_train].tolist(),
                   "test_sessions": sessions[n_train:].tolist(),
                   "n_train_trials": int(in_train.sum()), "n_test_trials": int((~in_train).sum()),
                   "n_train_scored": float(train_lik.sum()), "n_test_scored": n_test},
               "training_fit": res, "environment": environment_record()}}
    out["cv_verification"] = verify_cv_record(spec, trials, lik, reset, out)
    return out


def kfold_cv(spec, trials, lik, reset, fit_cfg, seed, n_folds, *,
             warm_starts=None, training_parent_nll=None):
    """Session-interleaved K-fold CV.

    warm_starts[f] / training_parent_nll[parent][f] come from the parents' own
    fold-f training fits, never from full-data optima (held-out information).
    """
    sessions, fold = session_kfold_split(trials, lik, n_folds)
    n_folds = int(n_folds)
    parents = dict(training_parent_nll or {})
    folds, total, success = [], 0.0, True
    for f in range(n_folds):
        test = fold == f
        train_lik, test_lik = lik * ~test, lik * test
        warm = list(warm_starts[f]) if warm_starts else []
        res = fit_mle(spec, trials, train_lik, reset, fit_cfg, seed + f,
                      warm_starts=warm, record_starts=True)
        test_nll = float(kernel.nll(spec, np.array(res["theta"]), trials, test_lik, reset))
        total += test_nll
        success &= bool(res["success"])
        folds.append({"fold": f, "test_sessions": sessions[np.arange(len(sessions)) % n_folds == f].tolist(),
                      "n_train_trials": int((~test).sum()), "n_test_trials": int(test.sum()),
                      "n_train_scored": float(train_lik.sum()), "n_test_scored": float(test_lik.sum()),
                      "test_nll": test_nll, "test_nll_per_trial": test_nll / float(test_lik.sum()),
                      "training_parent_nll": {p: v[f] for p, v in parents.items()},
                      "training_parent_start_indices": {p: i for i, p in enumerate(parents)},
                      "training_fit": res})
    n_test = float(lik.sum())
    out = {"cv_n_folds": n_folds, "cv_test_nll": total, "cv_n_test": n_test,
           "cv_nll_per_trial": total / n_test, "cv_success": success,
           "cv_fold_nll_per_trial": [f["test_nll_per_trial"] for f in folds],
           "cv_record": {"schema_version": 2, "method": "session_kfold", "seed": int(seed),
               "n_folds": n_folds, "spec": spec.to_dict(),
               "input_sha256": trial_signature(trials, lik),
               "reset_flags": list(map(int, reset)), "fit_config": dict(fit_cfg),
               "warm_starts_used": bool(warm_starts) and any(len(w) for w in warm_starts),
               "training_parent_nll": {p: list(v) for p, v in parents.items()},
               "fold_rule": "i-th session in date order -> fold i mod n_folds; fold seed = seed + fold",
               "prediction": "conditional next-choice; observed-history updates on every trial",
               "folds": folds, "environment": environment_record()}}
    out["cv_verification"] = verify_kfold_record(spec, trials, lik, reset, out)
    return out


def evaluate_fit(spec, trials, lik, reset, result, cfg, seed, *, cv_result=None):
    out = info_criteria(result["nll"], result["k"], result["n_lik"])
    cv = cfg["evaluate"]["cv"]
    if cv["method"] == "chrono":
        if cv_result is None:
            if cv.get("warm_start_from_nested", False):
                raise ValueError("Nested CV initialization requires training-parent fits from service.get_cv")
            cv_result = chrono_cv(spec, trials, lik, reset, cfg["fit"], seed + 7, cv["train_frac"])
        out.update({k: v for k, v in cv_result.items() if k.startswith("cv_")})
    elif cv["method"] == "session_kfold":
        if cv_result is None:
            if cv.get("warm_start_from_nested", False):
                raise ValueError("Nested CV initialization requires training-parent fits from service.get_cv")
            cv_result = kfold_cv(spec, trials, lik, reset, cfg["fit"], seed + 7, cv["n_folds"])
        out.update({k: v for k, v in cv_result.items() if k.startswith("cv_")})
    elif cv["method"] != "none":
        raise ValueError(f"evaluate.cv.method must be none | chrono | session_kfold, not {cv['method']!r}")
    return out
