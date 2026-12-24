"""Repair selected recovery fits on their archived synthetic datasets.

This optional v0.2.4 add-on leaves the scientific package and source run intact.
It copies passing outputs into a new run, retries failed/numerically inconsistent
candidates, then runs the existing independent recovery audit and collection.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import numpy as np

from rl_ladder.collect import collect
from rl_ladder.config import stable_hash
from rl_ladder.fit.mle import fit_mle
from rl_ladder.models.registry import parents, reset_flags
from rl_ladder.provenance import environment_record
from rl_ladder.service import atomic_write_json, context, read_json, seed_for, warm_start_from
from rl_ladder.tasks import run_dir, runtime_key, unit_output_path
from rl_ladder.validate import (audit_model_recovery, prepare_synthetic, simulate_trials,
                                template_trials)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_fit(original, attempted):
    """Never hide a materially better unsuccessful optimum behind convergence."""
    options = [("original", original), ("retry", attempted)]
    best_feasible = min(f.get("best_nll_all_starts", f["nll"]) for _, f in options)
    converged = [(name, f) for name, f in options
                 if f["success"] and f["nll"] <= best_feasible + 1e-7]
    return min(converged or options, key=lambda item: item[1]["nll"])


def required_candidates(ctx, unit, result):
    fits = result["candidates"]
    required = {name for name, fit in fits.items() if not fit["success"]}
    if fits[unit["model"]]["nll"] > result["nll_true"] + 1e-4:
        required.add(unit["model"])
    for name, fit in fits.items():
        if any(fit["nll"] > fits[p]["nll"] + 1e-4
               for p in parents(ctx.models[name], ctx.models) if p in fits):
            required.add(name)
    return required


def repair_result(ctx, source_unit, result, retry_name, n_starts, maxiter):
    before = audit_model_recovery(ctx, source_unit, result)
    if not before["verified"]:
        raise ValueError(f"Cannot repair an unreproducible simulation/score: {before['error']}")
    cfg = source_unit["cfg"]
    gen = ctx.models[source_unit["model"]]
    rng = np.random.default_rng()
    rng.bit_generator.state = result["simulation"]["generation_state"]
    reset = reset_flags(cfg["model"]["session_reset"])
    sim = simulate_trials(gen, result["true"], template_trials(source_unit["template"], cfg),
                          cfg["validate"]["env"], cfg["validate"]["max_ct"], reset, rng)
    trials, lik = prepare_synthetic(sim, cfg)
    repaired = deepcopy(result)
    fits = repaired["candidates"]
    initial = required_candidates(ctx, source_unit, result)
    settings = dict(cfg["fit"], n_starts=n_starts)
    if maxiter is not None:
        settings["maxiter"] = maxiter
    attempts = []
    for name in sorted(fits, key=lambda m: ctx.models[m].depth):
        spec = ctx.models[name]
        parent_names = [p for p in parents(spec, ctx.models) if p in fits]
        nested_miss = any(fits[name]["nll"] > fits[p]["nll"] + 1e-4 for p in parent_names)
        if name not in initial and not nested_miss:
            continue
        original = deepcopy(fits[name])
        warm = [original["params"]] + [warm_start_from(spec, fits[p]["params"]) for p in parent_names]
        seed = seed_for(source_unit["seed"], retry_name, name, "paired-recovery-retry")
        attempted = fit_mle(spec, trials, lik, reset, settings, seed, warm, record_starts=True)
        attempted["bic"] = float(2 * attempted["nll"] + spec.k * np.log(attempted["n_lik"]))
        chosen, fit = select_fit(original, attempted)
        fits[name] = deepcopy(fit)
        attempts.append({"candidate": name, "reason": "original_quality_failure" if name in initial else
                         "parent_improved", "seed": seed, "fit_config": settings,
                         "warm_start_sources": ["original_selected_parameters"] + parent_names,
                         "selected": chosen, "original": original, "attempted": attempted})
        print(f"  {source_unit['id']} -> {name}: {chosen}; success={fit['success']}; "
              f"NLL change={fit['nll']-original['nll']:+.9g}", flush=True)
    ranking = sorted(fits, key=lambda m: fits[m]["bic"])
    repaired["winner"] = ranking[0]
    repaired["delta_bic_runner_up"] = (fits[ranking[1]]["bic"] - fits[ranking[0]]["bic"]
                                        if len(ranking) > 1 else None)
    after = audit_model_recovery(ctx, source_unit, repaired)
    repaired["recovery_retry"] = {"name": retry_name, "environment": environment_record(),
                                  "attempts": attempts, "audit_before": before, "audit_after": after}
    return repaired


def retry_run(source_plan, name=None, n_starts=80, maxiter=None, plots=True):
    source_plan = Path(source_plan).resolve()
    original = read_json(source_plan)
    ctx = context()
    if original["task"] != "model_recovery" or original["code_version"] != ctx.code_version:
        raise ValueError("Use the unchanged scientific checkout that created this model-recovery plan")
    if n_starts < 1 or (maxiter is not None and maxiter < 1):
        raise ValueError("Start and iteration counts must be positive")
    name = name or f"{original['name']}_retry{n_starts}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Retry name must be a simple run name")
    plan = deepcopy(original)
    plan["name"] = name
    destination = run_dir(plan)
    source_dir = source_plan.parent
    first = original["units"][0]
    relative_first = Path(first["variant"]) / first["task"] / f"{first['id']}.json"
    if not (source_dir / relative_first).exists():
        source_dir = run_dir(original)
    if destination.resolve() == source_dir.resolve() or name == original["name"]:
        raise ValueError("Retry must use a separate run directory")
    lineage = {"source_run": original["name"], "source_plan_sha256": sha(source_plan),
               "script_sha256": sha(__file__), "n_starts": n_starts, "maxiter": maxiter,
               "simulation_policy": "replay archived true parameters and RNG state; no new draws",
               "resume": "resume with this script, not the generic experiment/unit runner"}
    manifest_path = destination / "plan.json"
    if manifest_path.exists() and read_json(manifest_path).get("recovery_retry") != lineage:
        raise ValueError("Retry settings/source changed; use a fresh retry name")
    # Resolve source outputs relative to the manifest's actual location, so a
    # downloaded run can be repaired without rewriting its archived path fields.
    source_files = []
    snapshot = {}
    required = {}
    for i, unit in enumerate(original["units"]):
        path = source_dir / unit["variant"] / unit["task"] / f"{unit['id']}.json"
        obj = read_json(path)
        if obj["key"] != runtime_key(unit) or obj["result"]["code_version"] != ctx.code_version:
            raise ValueError(f"Source output key or scientific version mismatch: {path}")
        targets = required_candidates(ctx, unit, obj["result"])
        if targets:
            required[i] = sorted(targets)
            plan["units"][i]["recovery_retry"] = {**lineage, "source_output_sha256": sha(path),
                                                 "initial_candidates": sorted(targets)}
            retry_unit = plan["units"][i]
            retry_unit["key"] = stable_hash({k: v for k, v in retry_unit.items() if k != "key"}
                                            | {"code": ctx.code_version}, n=16)
        source_files.append(path)
        snapshot[str(path.relative_to(source_dir))] = sha(path)
    plan["recovery_retry"] = lineage
    plan["created"] = original["created"]  # original simulation design date
    plan["recovery_retry_created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if manifest_path.exists():
        previous_snapshot = read_json(destination / "source_snapshot.json")
        if previous_snapshot != snapshot:
            raise ValueError("Original outputs changed since this retry began")
    atomic_write_json(manifest_path, plan)
    atomic_write_json(destination / "source_snapshot.json", snapshot)
    print(f"Retry {name}: {sum(map(len, required.values()))} initial candidate fits in "
          f"{len(required)}/{len(source_files)} datasets; source files preserved", flush=True)
    for i, (unit, path) in enumerate(zip(plan["units"], source_files)):
        target = unit_output_path(plan, unit)
        if target.exists():
            if read_json(target).get("key") != runtime_key(unit):
                raise ValueError(f"Unexpected existing output: {target}")
            continue
        if i not in required:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            continue
        tic = time.perf_counter()
        obj = read_json(path)
        obj["result"] = repair_result(ctx, original["units"][i], obj["result"], name, n_starts, maxiter)
        obj["key"] = runtime_key(unit)
        obj["recovery_retry_seconds"] = round(time.perf_counter() - tic, 3)
        atomic_write_json(target, obj)
    for path in source_files:
        if sha(path) != snapshot[str(path.relative_to(source_dir))]:
            raise ValueError("Source run changed while retrying; review before collection")
    print("Checking the complete repaired run with the original recovery audit...", flush=True)
    status = collect(manifest_path, plots=plots)
    quality = read_json(destination / "summary/recovery_quality.json")
    return status or (0 if quality["passed_present_units"] else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="source run name or its plan.json path")
    parser.add_argument("--name", help="new run name; default SOURCE_retry80")
    parser.add_argument("--n-starts", type=int, default=80)
    parser.add_argument("--maxiter", type=int)
    args = parser.parse_args()
    if Path(args.source).suffix == ".json":
        path = Path(args.source)
    else:
        from rl_ladder.config import load_default, results_root
        path = results_root(load_default()) / "runs" / args.source / "plan.json"
    return retry_run(path, args.name, args.n_starts, args.maxiter)


if __name__ == "__main__":
    raise SystemExit(main())
