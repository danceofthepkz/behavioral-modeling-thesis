"""Session-interleaved K-fold CV: correct folds, no leakage, replayable records, pipeline."""

import json

import numpy as np
import pandas as pd
import pytest

from rl_ladder import evaluate
from rl_ladder.audit_cv import verify_plan
from rl_ladder.collect import collect
from rl_ladder.data import Trials
from rl_ladder.fit.mle import fit_mle
from rl_ladder.models import kernel
from rl_ladder.models.registry import reset_flags
from rl_ladder.runners import run_local
from rl_ladder.service import atomic_write_json, context, read_json
from rl_ladder.tasks import make_plan, run_dir, unit_output_path

CFG = {"n_starts": 2, "maxiter": 300, "repeat_tol": .01}
SESSIONS = [2, 4, 7, 11, 12, 15, 20]


@pytest.fixture
def trials():
    rng = np.random.default_rng(23)
    n = 30 * len(SESSIONS)
    s = rng.integers(0, 2, n)
    c = rng.integers(0, 2, n)
    ct = np.zeros(n, dtype=bool)
    ct[8::11] = True
    return Trials("SYN", s, c, (s == c).astype(int), np.repeat(SESSIONS, 30), ct)


@pytest.fixture
def saved(trials):
    spec = context().models["A+C"]
    lik = (~trials.is_ct).astype(float)
    reset = reset_flags(["wsls", "feedback"])
    result = evaluate.kfold_cv(spec, trials, lik, reset, CFG, 123, 3)
    return spec, lik, reset, json.loads(json.dumps(result))


def test_fold_assignment_interleaves_sessions(trials):
    sessions, fold = evaluate.session_kfold_split(trials, np.ones(trials.n), 3)
    by_session = {s: set(fold[trials.session == s]) for s in sessions}
    assert by_session == {2: {0}, 4: {1}, 7: {2}, 11: {0}, 12: {1}, 15: {2}, 20: {0}}
    with pytest.raises(ValueError, match="folds"):
        evaluate.session_kfold_split(trials, np.ones(trials.n), 8)
    with pytest.raises(ValueError, match="n_folds"):
        evaluate.session_kfold_split(trials, np.ones(trials.n), 1)


def test_every_scored_trial_is_held_out_once(saved, trials):
    spec, lik, reset, result = saved
    folds = result["cv_record"]["folds"]
    assert sum(f["n_test_scored"] for f in folds) == lik.sum() == result["cv_n_test"]
    assert sorted(s for f in folds for s in f["test_sessions"]) == SESSIONS
    assert result["cv_test_nll"] == pytest.approx(sum(f["test_nll"] for f in folds), abs=1e-12)


def test_fold_fit_equals_direct_training_fit(trials, saved):
    """Each fold is an ordinary fit on the other folds' likelihood, then a held-out score."""
    spec, lik, reset, result = saved
    _, fold = evaluate.session_kfold_split(trials, lik, 3)
    for f, rec in enumerate(result["cv_record"]["folds"]):
        direct = fit_mle(spec, trials, lik * (fold != f), reset, CFG, 123 + f)
        assert direct["theta"] == rec["training_fit"]["theta"]
        test = kernel.nll(spec, np.array(direct["theta"]), trials, lik * (fold == f), reset)
        assert test == rec["test_nll"]


def test_held_out_choices_do_not_affect_training(trials):
    """Changing choices only inside fold 0 must not change fold 0's training fit."""
    spec = context().models["A+C"]
    lik = np.ones(trials.n)
    reset = reset_flags([])
    _, fold = evaluate.session_kfold_split(trials, lik, 3)
    # Only the LAST fold-0 session can change without altering later training-trial states.
    last = trials.session == SESSIONS[-1]
    choice = trials.choice.copy()
    choice[last] = 1 - choice[last]
    changed = Trials("SYN", trials.stim, choice, (trials.stim == choice).astype(int),
                     trials.session, trials.is_ct)
    a = evaluate.kfold_cv(spec, trials, lik, reset, CFG, 5, 3)
    b = evaluate.kfold_cv(spec, changed, lik, reset, CFG, 5, 3)
    assert a["cv_record"]["folds"][0]["training_fit"] == b["cv_record"]["folds"][0]["training_fit"]
    assert a["cv_record"]["folds"][0]["test_nll"] != b["cv_record"]["folds"][0]["test_nll"]


def test_record_replays_without_optimizer(trials, saved, monkeypatch):
    spec, lik, reset, result = saved
    monkeypatch.setattr(evaluate, "fit_mle", lambda *a, **k: pytest.fail("no optimizer in verification"))
    checked = evaluate.verify_any_cv_record(spec, trials, lik, reset, result)
    assert checked["passed"] and checked["test_nll_abs_error"] < 1e-10


@pytest.mark.parametrize("kind", ["fold_score", "pooled_score", "params", "split", "seed", "convergence"])
def test_tampering_is_detected(trials, saved, kind):
    spec, lik, reset, result = saved
    rec = result["cv_record"]
    if kind == "fold_score":
        rec["folds"][1]["test_nll"] += 1
    elif kind == "pooled_score":
        result["cv_test_nll"] += 1
    elif kind == "params":
        rec["folds"][2]["training_fit"]["params"]["b"] += 1
    elif kind == "split":
        rec["folds"][0]["test_sessions"] = [2]
    elif kind == "seed":
        rec["seed"] += 1
    else:
        result["cv_success"] = not result["cv_success"]
    with pytest.raises(ValueError):
        evaluate.verify_any_cv_record(spec, trials, lik, reset, result)


@pytest.fixture
def kfold_plan(tmp_path, trials, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    np.savez(data / "SYN.npz", answer=trials.stim, choice=trials.choice, reward=trials.reward,
             session=trials.session, trial_type=np.where(trials.is_ct, 2, 1))
    monkeypatch.setenv("RL_LADDER_DATA", str(data))
    monkeypatch.setenv("RL_LADDER_RESULTS", str(tmp_path / "results"))
    exp = {"task": "cv", "models": "M1,A0,A+C", "datasets": ["SYN"],
           "overrides": {"evaluate.cv.method": "session_kfold", "evaluate.cv.n_folds": 3,
                         "evaluate.cv.warm_start_from_nested": True, "fit.n_starts": 2,
                         "collect.contrasts": [["A+C", "A0"]]}}
    return make_plan(exp, name="kfold_only")


def test_kfold_pipeline_with_nested_warm_starts(kfold_plan, monkeypatch):
    from rl_ladder import tasks
    path, plan = kfold_plan
    monkeypatch.setattr(tasks, "get_or_fit", lambda *a, **k: pytest.fail("CV must not fit full data"))
    assert run_local(path, quiet=True)["failed"] == 0
    assert collect(path, plots=False) == 0
    assert verify_plan(path) == 0
    summary = run_dir(plan) / "summary"
    scores = pd.read_csv(summary / "cv_scores.csv")
    assert scores.verified.all() and (scores.cv_method == "session_kfold").all()
    assert (scores.cv_n_folds == 3).all()
    folds = pd.read_csv(summary / "cv_folds.csv")
    assert len(folds) == 3 * len(scores)
    assert (summary / "cv_contrasts.csv").exists()
    # A+C was warm-started from A0's fold-specific training optimum in every fold.
    unit = next(u for u in plan["units"] if u["model"] == "A+C")
    rec = read_json(unit_output_path(plan, unit))["result"]["cv_record"]
    a0 = read_json(unit_output_path(plan, next(u for u in plan["units"] if u["model"] == "A0")))
    for f, fold in enumerate(rec["folds"]):
        assert fold["training_parent_nll"] == {"A0": a0["result"]["cv_record"]["folds"][f]["training_fit"]["nll"]}
        assert fold["training_fit"]["nll"] <= fold["training_parent_nll"]["A0"] + 1e-4
    # Corrupting a saved fold score fails verification and collection.
    target = unit_output_path(plan, unit)
    outer = read_json(target)
    outer["result"]["cv_record"]["folds"][0]["test_nll"] += 1
    atomic_write_json(target, outer)
    assert verify_plan(path) == 1
    assert collect(path, plots=False) == 1
