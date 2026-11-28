"""
Phase 2 -- Unit tests for the constraint schema.

These tests check the schema against configs we KNOW the answer for, either
because we verified them directly against sklearn in Phase 1 (real crashes),
or because they're simple, checkable arithmetic (the computed poly ceiling).

Run with:  pytest test_constraints.py -v
"""

import pytest
from constraints import (
    BREAST_CANCER_SCHEMA,
    DIGITS_SCHEMA,
    DIABETES_SCHEMA,
    n_poly_features,
)


# ---------------------------------------------------------------------------
# Pipeline 1: breast_cancer
# ---------------------------------------------------------------------------
class TestBreastCancerSchema:

    def test_valid_simple_config_passes(self):
        cfg = {"pca__n_components": 10, "selectkbest__k": 5,
               "solver": "lbfgs", "penalty": "l2"}
        valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is True
        assert violated == []

    def test_k_equal_to_n_components_is_valid_boundary(self):
        # k == n_components should be allowed (only k > n_components is invalid)
        cfg = {"pca__n_components": 5, "selectkbest__k": 5,
               "solver": "lbfgs", "penalty": "l2"}
        valid, _ = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is True

    def test_k_greater_than_n_components_is_invalid(self):
        cfg = {"pca__n_components": 3, "selectkbest__k": 8,
               "solver": "lbfgs", "penalty": "l2"}
        valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is False
        assert "k_within_pca_components" in violated

    def test_lbfgs_with_l1_is_invalid(self):
        # verified directly against sklearn in Phase 1: this raises ValueError
        cfg = {"pca__n_components": 10, "selectkbest__k": 5,
               "solver": "lbfgs", "penalty": "l1"}
        valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is False
        assert "solver_penalty_compatibility" in violated

    def test_liblinear_with_elasticnet_is_invalid(self):
        # verified directly against sklearn in Phase 1: this raises ValueError
        cfg = {"pca__n_components": 10, "selectkbest__k": 5,
               "solver": "liblinear", "penalty": "elasticnet"}
        valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is False
        assert "solver_penalty_compatibility" in violated
        assert "elasticnet_requires_saga" in violated

    def test_saga_elasticnet_without_l1_ratio_is_invalid(self):
        # verified directly against sklearn in Phase 1: this raises ValueError
        cfg = {"pca__n_components": 10, "selectkbest__k": 5,
               "solver": "saga", "penalty": "elasticnet", "l1_ratio": None}
        valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is False
        assert "elasticnet_requires_l1_ratio" in violated

    def test_saga_elasticnet_with_l1_ratio_is_valid(self):
        cfg = {"pca__n_components": 10, "selectkbest__k": 5,
               "solver": "saga", "penalty": "elasticnet", "l1_ratio": 0.5}
        valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
        assert valid is True
        assert violated == []

    def test_saga_supports_every_penalty(self):
        for penalty in ["l1", "l2", "none"]:
            cfg = {"pca__n_components": 10, "selectkbest__k": 5,
                   "solver": "saga", "penalty": penalty}
            valid, violated = BREAST_CANCER_SCHEMA.is_valid(cfg)
            assert valid is True, f"saga+{penalty} should be valid, violated={violated}"


# ---------------------------------------------------------------------------
# Pipeline 2: digits
# ---------------------------------------------------------------------------
class TestDigitsSchema:

    def test_minmax_scaler_is_valid(self):
        cfg = {"scaler_type": "minmax", "nmf__n_components": 10}
        valid, violated = DIGITS_SCHEMA.is_valid(cfg)
        assert valid is True
        assert violated == []

    def test_standard_scaler_is_invalid(self):
        # verified directly against sklearn in Phase 1: NMF raises ValueError
        # on StandardScaler's negative output
        cfg = {"scaler_type": "standard", "nmf__n_components": 10}
        valid, violated = DIGITS_SCHEMA.is_valid(cfg)
        assert valid is False
        assert "nmf_requires_nonnegative_input" in violated


# ---------------------------------------------------------------------------
# Pipeline 3: diabetes
# ---------------------------------------------------------------------------
class TestDiabetesSchema:

    def test_n_poly_features_matches_known_values(self):
        # cross-checked against actual PolynomialFeatures output in Phase 1
        assert n_poly_features(10, 1) == 10
        assert n_poly_features(10, 2) == 65
        assert n_poly_features(10, 3) == 285

    def test_k_within_degree1_ceiling_is_valid(self):
        cfg = {"poly__degree": 1, "selectkbest__k": 10, "ridge__alpha": 1.0}
        valid, violated = DIABETES_SCHEMA.is_valid(cfg)
        assert valid is True

    def test_k_beyond_degree1_ceiling_is_invalid(self):
        # degree=1 gives only 10 features; k=15 exceeds that
        cfg = {"poly__degree": 1, "selectkbest__k": 15, "ridge__alpha": 1.0}
        valid, violated = DIABETES_SCHEMA.is_valid(cfg)
        assert valid is False
        assert "k_within_computed_poly_ceiling" in violated

    def test_same_k_becomes_valid_at_higher_degree(self):
        # the exact point of the "computed ceiling" test: the SAME k=15 is
        # invalid at degree=1 but valid at degree=2, because the ceiling
        # depends on degree, not a fixed number
        cfg_low_degree = {"poly__degree": 1, "selectkbest__k": 15, "ridge__alpha": 1.0}
        cfg_high_degree = {"poly__degree": 2, "selectkbest__k": 15, "ridge__alpha": 1.0}
        valid_low, _ = DIABETES_SCHEMA.is_valid(cfg_low_degree)
        valid_high, _ = DIABETES_SCHEMA.is_valid(cfg_high_degree)
        assert valid_low is False
        assert valid_high is True

    def test_k_equal_to_ceiling_is_valid_boundary(self):
        cfg = {"poly__degree": 1, "selectkbest__k": 10, "ridge__alpha": 1.0}
        valid, _ = DIABETES_SCHEMA.is_valid(cfg)
        assert valid is True


# ---------------------------------------------------------------------------
# Cross-cutting: schema reporting
# ---------------------------------------------------------------------------
class TestSchemaReporting:

    def test_explain_returns_readable_descriptions(self):
        cfg = {"pca__n_components": 3, "selectkbest__k": 8,
               "solver": "lbfgs", "penalty": "l1"}
        explanations = BREAST_CANCER_SCHEMA.explain(cfg)
        assert len(explanations) == 2  # k>n_components AND lbfgs/l1 both violated
        assert all(isinstance(e, str) and len(e) > 0 for e in explanations)

    def test_schema_length_matches_defined_constraints(self):
        assert len(BREAST_CANCER_SCHEMA) == 4
        assert len(DIGITS_SCHEMA) == 1
        assert len(DIABETES_SCHEMA) == 1
