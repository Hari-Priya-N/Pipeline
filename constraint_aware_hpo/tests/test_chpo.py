"""Run with:  pytest tests -v"""
import sys, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pytest

from chpo.engine import run_study, time_to_reach, validate_schema, validity_counts
from chpo.space import MODEL_LABELS, load_data, make_schema, out_dim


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
    assert "lr_liblinear_needs_two_classes" in s.is_valid({**base, "lr_solver": "liblinear"})[1]  # wine: 3 classes


def test_boundary_k_equal_to_dimension_is_valid(wine):
    assert make_schema("svm", wine).is_valid(dict(scaler="minmax", reducer="pca", reducer_n=5, k=5))[0] is True


@pytest.mark.parametrize("model", list(MODEL_LABELS))
def test_schema_agrees_with_real_fits(wine, model):
    c = validity_counts(validate_schema(wine, model, 40, seed=3))
    assert c["FP"] == 0, "schema blocked a config that really works"
    assert c["FN"] == 0, "schema let through a config that really fails"


def test_overstrict_rule_is_detected(wine):
    s = make_schema("svm", wine).with_rule_replaced("k_within_output_dim", lambda c: c["k"] < out_dim(c, wine.n_features))
    assert validity_counts(validate_schema(wine, "svm", 120, seed=3, schema=s))["FP"] > 0


def test_constrained_run_has_no_unexpected_failures(wine):
    r = run_study(wine, "knn", "constrained", 40, seed=0)
    assert r.summary["failed"] == 0 and r.summary["pruned"] > 0 and r.cm is not None


def test_constrained_matches_catch_prune_path_but_is_cheaper(wine):
    b = run_study(wine, "mnb", "baseline", 30, seed=0)
    k = run_study(wine, "mnb", "catch_prune", 30, seed=0)
    c = run_study(wine, "mnb", "constrained", 30, seed=0)
    assert b.summary["failed"] > 0
    assert (k.df.state.values == c.df.state.values).all()          # same search path
    assert c.summary["time_on_invalid_s"] < k.summary["time_on_invalid_s"]


def test_time_to_reach(wine):
    r = run_study(wine, "svm", "constrained", 20, seed=1)
    t = time_to_reach(r.df, r.summary["best_val_acc"])
    assert np.isfinite(t) and t <= r.summary["total_s"]
