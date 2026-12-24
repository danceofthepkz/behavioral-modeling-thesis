"""Paired repairs preserve synthetic data, source files and feasible optima."""

from copy import deepcopy
from pathlib import Path
import runpy

import pytest

from test_model_recovery_audit import recovered
from rl_ladder.service import atomic_write_json, read_json
from rl_ladder.tasks import run_dir, unit_output_path


HELPER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/retry_recovery.py"))
retry_run = HELPER["retry_run"]
select_fit = HELPER["select_fit"]


def mark_failed(path, candidate="M2"):
    output = read_json(path)
    fit = output["result"]["candidates"][candidate]
    fit["success"] = False
    fit["message"] = "ABNORMAL: injected to test the retry workflow"
    fit["n_failed"] += 1
    atomic_write_json(path, output)


def test_repair_preserves_source_simulation_and_passing_candidates(recovered):
    source_path, source_plan = recovered
    path = unit_output_path(source_plan, source_plan["units"][0])
    mark_failed(path)
    snapshot = {unit_output_path(source_plan, u): unit_output_path(source_plan, u).read_bytes()
                for u in source_plan["units"]}
    assert retry_run(source_path, "paired_retry", n_starts=5, plots=False) == 0
    repaired_path = run_dir(source_plan).parent / "paired_retry/plan.json"
    repaired_plan = read_json(repaired_path)
    original = read_json(path)["result"]
    fixed = read_json(unit_output_path(repaired_plan, repaired_plan["units"][0]))["result"]
    for field in ("true", "simulation", "input_signature", "nll_true", "n_trials", "n_lik"):
        assert fixed[field] == original[field]
    assert fixed["candidates"]["M1"] == original["candidates"]["M1"]
    assert fixed["candidates"]["M2"]["success"]
    assert fixed["candidates"]["M2"]["nll"] <= original["candidates"]["M2"]["nll"] + 1e-7
    assert fixed["recovery_retry"]["audit_after"]["passed"]
    for p, content in snapshot.items():
        assert p.read_bytes() == content
    # A dataset that needed no retry remains byte-for-byte unchanged.
    other = source_plan["units"][1]
    assert unit_output_path(repaired_plan, other).read_bytes() == snapshot[unit_output_path(source_plan, other)]
    assert [u["seed"] for u in repaired_plan["units"]] == [u["seed"] for u in source_plan["units"]]


def test_retry_resume_does_not_refit_and_changed_settings_require_new_name(recovered, monkeypatch):
    source_path, source_plan = recovered
    mark_failed(unit_output_path(source_plan, source_plan["units"][0]))
    assert retry_run(source_path, "resumable", n_starts=5, plots=False) == 0
    def forbidden(*args, **kwargs):
        raise AssertionError("A completed retry must not be fitted again")
    monkeypatch.setitem(retry_run.__globals__, "fit_mle", forbidden)
    assert retry_run(source_path, "resumable", n_starts=5, plots=False) == 0
    with pytest.raises(ValueError, match="fresh retry name"):
        retry_run(source_path, "resumable", n_starts=6, plots=False)
    with pytest.raises(ValueError, match="separate run"):
        retry_run(source_path, source_plan["name"], n_starts=5, plots=False)


def test_changed_source_during_retry_resume_is_rejected(recovered):
    source_path, source_plan = recovered
    source = unit_output_path(source_plan, source_plan["units"][0])
    mark_failed(source)
    assert retry_run(source_path, "source_guard", n_starts=5, plots=False) == 0
    obj = read_json(source)
    obj["seconds"] += 1  # Same scores, different archived source bytes.
    atomic_write_json(source, obj)
    with pytest.raises(ValueError, match="settings/source changed|Original outputs changed"):
        retry_run(source_path, "source_guard", n_starts=5, plots=False)


def test_retry_rejects_unreproducible_source_scores(recovered):
    source_path, source_plan = recovered
    source = unit_output_path(source_plan, source_plan["units"][0])
    mark_failed(source)
    obj = read_json(source)
    obj["result"]["nll_true"] += 1
    atomic_write_json(source, obj)
    original_bytes = source.read_bytes()
    with pytest.raises(ValueError, match="unreproducible"):
        retry_run(source_path, "invalid_scores", n_starts=5, plots=False)
    assert source.read_bytes() == original_bytes


def test_improved_parent_triggers_only_the_affected_child(recovered):
    import numpy as np
    from rl_ladder.config import stable_hash
    from rl_ladder.models import kernel
    from rl_ladder.models.registry import reset_flags
    from rl_ladder.service import context
    from rl_ladder.tasks import runtime_key
    from rl_ladder.validate import prepare_synthetic, simulate_trials, template_trials
    source_path, plan = recovered
    plan["units"] = [deepcopy(plan["units"][0])]
    plan["n_units"] = 1
    unit, ctx = plan["units"][0], context()
    path = unit_output_path(plan, unit)
    output = read_json(path)
    result, cfg = output["result"], unit["cfg"]
    rng = np.random.default_rng()
    rng.bit_generator.state = result["simulation"]["generation_state"]
    reset = reset_flags(cfg["model"]["session_reset"])
    sim = simulate_trials(ctx.models["M1"], result["true"], template_trials("SYN", cfg),
                          cfg["validate"]["env"], cfg["validate"]["max_ct"], reset, rng)
    trials, lik = prepare_synthetic(sim, cfg)
    # Plant two exactly nested, feasible but poor solutions. Only the parent
    # initially has a failed status; improving it must trigger a child refit.
    for name, params, success in [("M1", {"b": 5.}, False),
                                   ("C", {"b": 5., "alpha_c": .1, "beta_c": 0.}, True)]:
        fit = deepcopy(result["candidates"]["M1"])
        fit.update(params=params, theta=ctx.models[name].theta(params).tolist(),
                   k=ctx.models[name].k, success=success)
        fit["nll"] = float(kernel.nll(ctx.models[name], ctx.models[name].theta(params), trials, lik, reset))
        fit["best_nll_all_starts"] = fit["nll"]
        fit["bic"] = float(2*fit["nll"] + fit["k"]*np.log(lik.sum()))
        result["candidates"][name] = fit
    unit["candidates"].append("C")
    unit["key"] = stable_hash({k:v for k,v in unit.items() if k != "key"} | {"code":ctx.code_version}, n=16)
    output["key"] = runtime_key(unit)
    ranked = sorted(result["candidates"], key=lambda m: result["candidates"][m]["bic"])
    result["winner"] = ranked[0]
    result["delta_bic_runner_up"] = result["candidates"][ranked[1]]["bic"] - result["candidates"][ranked[0]]["bic"]
    atomic_write_json(source_path, plan)
    atomic_write_json(path, output)
    assert retry_run(source_path, "nested_retry", n_starts=5, plots=False) == 0
    repaired_plan = read_json(run_dir(plan).parent / "nested_retry/plan.json")
    repaired = read_json(unit_output_path(repaired_plan, repaired_plan["units"][0]))["result"]
    attempts = repaired["recovery_retry"]["attempts"]
    assert [(a["candidate"], a["reason"]) for a in attempts] == [
        ("M1", "original_quality_failure"), ("C", "parent_improved")]
    assert repaired["candidates"]["M2"] == result["candidates"]["M2"]


@pytest.mark.parametrize("delta,success,expected", [
    (.01, True, "original"), (5e-8, True, "retry"), (-.01, True, "retry"),
    (-.01, False, "retry")])
def test_better_failed_solution_is_not_hidden_by_success(delta, success, expected):
    old = {"nll": 10., "best_nll_all_starts": 10., "success": False}
    new = {"nll": 10.+delta, "best_nll_all_starts": 10.+delta, "success": success}
    name, selected = select_fit(old, new)
    assert name == expected
    if delta > 1e-7:
        assert not selected["success"]
