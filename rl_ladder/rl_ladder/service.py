"""Shared services: registry context, seeds, JSON I/O, and the cached fit.

Caching follows the PIDSMaker idea of hashing a stage's configuration plus
everything upstream of it. A fit is stored under a key built from: the model
definition, the mouse and its data-file checksum, the data/preprocess/model/
fit/evaluate settings, and a checksum of the scientific source code. Any
change to one of those produces a new key, so stale results are never reused,
while unrelated changes (e.g. ppc settings) reuse existing fits.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .config import load_datasets_yaml, load_models_yaml, results_root, stable_hash
from .data import load_mouse
from .evaluate import chrono_cv, evaluate_fit, kfold_cv, verify_any_cv_record
from .fit.mle import fit_mle
from .models import params as P
from .models.registry import build_registry, parents, reset_flags
from .preprocess import preprocess

PACKAGE_DIR = Path(__file__).resolve().parent
SCIENCE_SOURCES = ("models", "fit", "data.py", "preprocess.py", "evaluate.py", "validate.py",
                   "ppc.py", "provenance.py", "service.py", "tasks.py", "audit_cv.py")


CV_METHODS = ("chrono", "session_kfold")


def code_version():
    h = hashlib.sha256()
    for item in SCIENCE_SOURCES:
        path = PACKAGE_DIR / item
        files = sorted(path.glob("*.py")) if path.is_dir() else [path]
        for f in files:
            h.update(str(f.relative_to(PACKAGE_DIR)).encode())
            h.update(f.read_bytes())
    # A YAML change can alter a model without changing kernel.py. Include it
    # so previously completed plan units cannot be mistaken for the new model.
    h.update(json.dumps(load_models_yaml(), sort_keys=True).encode())
    return h.hexdigest()[:12]


class Context:
    def __init__(self):
        self.models, self.sets = build_registry(load_models_yaml())
        self.datasets = load_datasets_yaml()
        self.code_version = code_version()


_CTX = None


def context():
    global _CTX
    if _CTX is None:
        _CTX = Context()
    return _CTX


def seed_for(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def fit_key(ctx, spec, mouse, data_sha, cfg):
    return stable_hash({
        "model": spec.to_dict(), "mouse": mouse, "data_sha": data_sha, "data": cfg["data"],
        "preprocess": cfg["preprocess"], "model_cfg": cfg["model"], "fit": cfg["fit"],
        "evaluate": cfg["evaluate"], "code": ctx.code_version,
    }, n=16)


def warm_start_from(spec, parent_params):
    """Parent optimum with the extra module at its neutral (switched-off) value."""
    return {name: parent_params.get(name, P.BY_NAME[name].neutral) for name in spec.free}


def get_cv(ctx, model_name, mouse, cfg):
    """Fit only CV training blocks (chrono or session_kfold), leaving full-data fits intact."""
    method = cfg["evaluate"]["cv"]["method"]
    if method not in CV_METHODS:
        raise ValueError(f"The cv task requires evaluate.cv.method in {CV_METHODS}")
    spec = ctx.models[model_name]
    raw = load_mouse(mouse, cfg)
    trials, lik = preprocess(raw, cfg)
    key = fit_key(ctx, spec, mouse, raw.meta["sha256"], cfg)
    path = results_root(cfg)/"cache"/"cv"/spec.slug/mouse/f"{key}.json"
    reset = reset_flags(cfg["model"]["session_reset"])
    if path.exists():
        cached = read_json(path)
        verify_any_cv_record(spec, trials, lik, reset, cached)
        return cached
    seed = seed_for(cfg["fit"]["seed"], model_name, mouse) + 7
    nested = cfg["evaluate"]["cv"].get("warm_start_from_nested", False)
    if method == "chrono":
        warm, parent_nll = [], {}
        if nested:
            for parent in parents(spec, ctx.models):
                previous = get_cv(ctx, parent, mouse, cfg)
                training = previous["cv_record"]["training_fit"]
                warm.append(warm_start_from(spec, training["params"]))
                parent_nll[parent] = training["nll"]
        result = chrono_cv(spec, trials, lik, reset, cfg["fit"], seed,
                           cfg["evaluate"]["cv"]["train_frac"], warm_starts=warm,
                           training_parent_nll=parent_nll)
    else:
        n_folds = int(cfg["evaluate"]["cv"]["n_folds"])
        warm, parent_nll = [[] for _ in range(n_folds)], {}
        if nested:
            for parent in parents(spec, ctx.models):
                folds = get_cv(ctx, parent, mouse, cfg)["cv_record"]["folds"]
                for f, rec in enumerate(folds):
                    warm[f].append(warm_start_from(spec, rec["training_fit"]["params"]))
                parent_nll[parent] = [rec["training_fit"]["nll"] for rec in folds]
        result = kfold_cv(spec, trials, lik, reset, cfg["fit"], seed, n_folds,
                          warm_starts=warm if nested else None, training_parent_nll=parent_nll)
    result.update({"model": model_name, "mouse": mouse, "spec": spec.to_dict(), "key": key,
                   "data_file": raw.meta["file"], "data_sha256": raw.meta["sha256"],
                   "variant_used": raw.meta["variant_used"], "ct_source": raw.ct_source,
                   "n_trials": trials.n, "n_lik": float(lik.sum()), "n_ct": int(trials.is_ct.sum()),
                   "code_version": ctx.code_version,
                   "feedback_interpretation": "stimulus_history_equivalent" if spec.feedback == "cf" else None})
    atomic_write_json(path, result)
    return result


def get_or_fit(ctx, model_name, mouse, cfg):
    """Fit one model to one mouse, or return the cached fit with the same key."""
    spec = ctx.models[model_name]
    raw = load_mouse(mouse, cfg)
    key = fit_key(ctx, spec, mouse, raw.meta["sha256"], cfg)
    path = results_root(cfg) / "cache" / "fits" / spec.slug / mouse / f"{key}.json"
    if path.exists():
        return read_json(path)

    trials, lik = preprocess(raw, cfg)
    reset = reset_flags(cfg["model"]["session_reset"])
    warm, parent_nll = [], {}
    if cfg["fit"]["warm_start_from_nested"]:
        for parent in parents(spec, ctx.models):
            fit = get_or_fit(ctx, parent, mouse, cfg)
            warm.append(warm_start_from(spec, fit["params"]))
            parent_nll[parent] = fit["nll"]
    seed = seed_for(cfg["fit"]["seed"], model_name, mouse)
    result = fit_mle(spec, trials, lik, reset, cfg["fit"], seed, warm)
    cv = get_cv(ctx, model_name, mouse, cfg) if cfg["evaluate"]["cv"]["method"] in CV_METHODS else None
    result.update(evaluate_fit(spec, trials, lik, reset, result, cfg, seed, cv_result=cv))
    result.update({
        "model": model_name, "mouse": mouse, "key": key, "spec": spec.to_dict(),
        "data_file": raw.meta["file"], "variant_used": raw.meta["variant_used"],
        "ct_source": raw.ct_source, "n_ct": int(trials.is_ct.sum()),
        "feedback_interpretation": "stimulus_history_equivalent" if spec.feedback == "cf" else None,
        "parent_nll": parent_nll, "code_version": ctx.code_version,
    })
    atomic_write_json(path, result)
    return result
