"""Run with:  pytest tests -v"""
import sys, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pytest

from chpo.engine import run_study, validate_schema, validity_counts, time_to_reach
from chpo.space import MODEL_LABELS, load_data, make_schema


@pytest.fixture(scope="module")
def wine():
    return load_data("wine")


def test_rules_catch_known_bad_configs(wine):
    s = make_schema("logreg", wine)
    base = dict(scaler="minmax", reducer="none", reducer_n=5, k=5, lr_C=1.0, lr_solver="lbfgs",
                lr_penalty="l2", lr_l1_ratio=0.5)
    assert s.is_valid(base) == (True, [])
    assert "lr_solver_supports_penalty" in s.is_valid({**base, "lr_penalty": "l1"})[1]
    assert "nmf_needs_nonnegative_input" in s.is_valid({**base, "reducer": "nmf", "scaler": "standard"})[1]
    assert "k_within_output_dim" in s.is_valid({**base, "reducer": "pca", "reducer_n": 3, "k": 8})[1]
    # wine has 3 classes, so liblinear must be blocked
    assert "lr_liblinear_needs_two_classes" in s.is_valid({**base, "lr_solver": "liblinear"})[1]


def test_boundary_k_equal_to_dimension_is_valid(wine):
    s = make_schema("svm", wine)
    cfg = dict(scaler="minmax", reducer="pca", reducer_n=5, k=5)
    assert s.is_valid(cfg)[0] is True


@pytest.mark.parametrize("model", list(MODEL_LABELS))
def test_schema_agrees_with_real_fits(wine, model):
    v = validate_schema(wine, model, 40, seed=3)
    c = validity_counts(v)
    assert c["FP"] == 0, "schema blocked a config that really works"
    assert c["FN"] == 0, "schema let through a config that really fails"


def test_overstrict_rule_is_detected(wine):
    from chpo.space import out_dim
    s = make_schema("svm", wine).with_rule_replaced(
        "k_within_output_dim", lambda c: c["k"] < out_dim(c, wine.n_features))
    c = validity_counts(validate_schema(wine, "svm", 120, seed=3, schema=s))
    assert c["FP"] > 0


def test_constrained_run_has_no_unexpected_failures(wine):
    r = run_study(wine, "knn", "constrained", 40, seed=0)
    assert r.summary["failed"] == 0
    assert r.summary["pruned"] > 0 and r.cm is not None


def test_baseline_fails_and_constrained_matches_catch_prune(wine):
    b = run_study(wine, "mnb", "baseline", 30, seed=0)
    k = run_study(wine, "mnb", "catch_prune", 30, seed=0)
    c = run_study(wine, "mnb", "constrained", 30, seed=0)
    assert b.summary["failed"] > 0
    # same search path (same sampler information) ...
    assert (k.df.state.values == c.df.state.values).all()
    # ... but far less time wasted on invalid trials
    assert c.summary["time_on_invalid_s"] < k.summary["time_on_invalid_s"]


def test_time_to_reach_monotone(wine):
    r = run_study(wine, "svm", "constrained", 20, seed=1)
    t = time_to_reach(r.df, r.summary["best_val_acc"])
    assert np.isfinite(t) and t <= r.summary["total_s"]
