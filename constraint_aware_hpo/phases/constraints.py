"""
Phase 2 -- Constraint Schema Design (combined: schema + unit tests)
Constraint-Aware Hyperparameter Search for Compatible ML Pipelines

Goal of this file: a declarative, reusable way to say "these hyperparameter
values don't go together" -- as DATA (a list of Constraint objects), not as
scattered if-statements buried in a training script -- plus unit tests
proving the schema behaves correctly, standing completely alone.

No Optuna here on purpose. This module doesn't know Optuna exists. That's
the point: the schema and checker should work standing alone, so they can be
unit-tested in isolation before Phase 3 wires them into the search loop.

Three kinds of constraints are supported, matching the three real situations
found in Phase 1:
  1. Relational, against a second sampled hyperparameter
       e.g. selectkbest__k <= pca__n_components
  2. Categorical / set-membership (a lookup of which combinations are banned)
       e.g. solver='lbfgs' cannot be paired with penalty='l1'
  3. Relational, against a COMPUTED ceiling (depends on another parameter
     via a function, not a second sampled value)
       e.g. selectkbest__k <= number_of_features_after_polynomial_expansion(degree)

Run the tests with:  pytest constraints.py -v
Run the sanity demo with:  python constraints.py
"""

from dataclasses import dataclass
from math import comb
from typing import Callable, List, Dict, Any, Tuple

import pytest


# ===========================================================================
# PART 1 -- Core schema types
# ===========================================================================
@dataclass(frozen=True)
class Constraint:
    """One checkable rule.

    `predicate` receives the full proposed config (a dict of hyperparameter
    name -> value) and must return True if the config is ALLOWED under this
    rule, False if it VIOLATES this rule.
    """
    name: str
    description: str
    predicate: Callable[[Dict[str, Any]], bool]


class CompatibilitySchema:
    """A named collection of Constraints for one pipeline."""

    def __init__(self, pipeline_name: str, constraints: List[Constraint]):
        self.pipeline_name = pipeline_name
        self.constraints = constraints

    def is_valid(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Check a config against every constraint.

        Returns (True, []) if the config passes every rule, or
        (False, [violated_names]) listing every rule it broke -- not just
        the first one, so a caller can see the full picture during debugging.
        """
        violated = [c.name for c in self.constraints if not c.predicate(config)]
        return (len(violated) == 0, violated)

    def explain(self, config: Dict[str, Any]) -> List[str]:
        """Human-readable descriptions of every rule this config violates."""
        return [c.description for c in self.constraints if not c.predicate(config)]

    def __len__(self):
        return len(self.constraints)


# ===========================================================================
# PART 2 -- Helper: computed ceiling for Pipeline 3 (PolynomialFeatures)
# ===========================================================================
def n_poly_features(n_input_features: int, degree: int) -> int:
    """Number of output features PolynomialFeatures(degree, include_bias=False)
    produces from `n_input_features` input features.

    Uses the standard combinatorial formula so we don't have to actually
    fit a transformer just to know the ceiling: C(n_input_features + degree, degree) - 1
    (the -1 drops the constant/bias term, matching include_bias=False).
    Cross-checked directly against real sklearn output for degrees 1-4.
    """
    return comb(n_input_features + degree, degree) - 1


# ===========================================================================
# PART 3 -- Pipeline schemas (Phase 1's three pipelines)
# ===========================================================================

# --- Pipeline 1: breast_cancer (PCA -> SelectKBest -> LogisticRegression) ---
_LBFGS_ALLOWED_PENALTIES = {"l2", "none"}
_LIBLINEAR_ALLOWED_PENALTIES = {"l1", "l2"}
_SAGA_ALLOWED_PENALTIES = {"l1", "l2", "elasticnet", "none"}

BREAST_CANCER_SCHEMA = CompatibilitySchema(
    pipeline_name="breast_cancer (PCA -> SelectKBest -> LogisticRegression)",
    constraints=[
        Constraint(
            name="k_within_pca_components",
            description="selectkbest__k must be <= pca__n_components "
                        "(sklearn silently clips otherwise, rather than erroring)",
            predicate=lambda cfg: cfg["selectkbest__k"] <= cfg["pca__n_components"],
        ),
        Constraint(
            name="solver_penalty_compatibility",
            description="the chosen solver must support the chosen penalty",
            predicate=lambda cfg: (
                (cfg["solver"] == "lbfgs" and cfg["penalty"] in _LBFGS_ALLOWED_PENALTIES) or
                (cfg["solver"] == "liblinear" and cfg["penalty"] in _LIBLINEAR_ALLOWED_PENALTIES) or
                (cfg["solver"] == "saga" and cfg["penalty"] in _SAGA_ALLOWED_PENALTIES)
            ),
        ),
        Constraint(
            name="elasticnet_requires_saga",
            description="penalty='elasticnet' is only supported by solver='saga'",
            predicate=lambda cfg: cfg["penalty"] != "elasticnet" or cfg["solver"] == "saga",
        ),
        Constraint(
            name="elasticnet_requires_l1_ratio",
            description="penalty='elasticnet' requires l1_ratio to be set (not None)",
            predicate=lambda cfg: cfg["penalty"] != "elasticnet" or cfg.get("l1_ratio") is not None,
        ),
    ],
)

# --- Pipeline 2: digits (Scaler -> NMF -> LogisticRegression) ---
DIGITS_SCHEMA = CompatibilitySchema(
    pipeline_name="digits (Scaler -> NMF -> LogisticRegression)",
    constraints=[
        Constraint(
            name="nmf_requires_nonnegative_input",
            description="NMF requires non-negative input; StandardScaler can produce "
                        "negative values, so only minmax scaling is safe here",
            predicate=lambda cfg: cfg["scaler_type"] == "minmax",
        ),
    ],
)

# --- Pipeline 3: diabetes (PolynomialFeatures -> SelectKBest -> Ridge) ---
_DIABETES_N_INPUT_FEATURES = 10  # load_diabetes() has 10 input features

DIABETES_SCHEMA = CompatibilitySchema(
    pipeline_name="diabetes (PolynomialFeatures -> SelectKBest -> Ridge)",
    constraints=[
        Constraint(
            name="k_within_computed_poly_ceiling",
            description="selectkbest__k must be <= the number of features actually "
                        "produced by PolynomialFeatures at the chosen degree "
                        "(a computed ceiling, not a fixed number)",
            predicate=lambda cfg: cfg["selectkbest__k"] <= n_poly_features(
                _DIABETES_N_INPUT_FEATURES, cfg["poly__degree"]
            ),
        ),
    ],
)

ALL_SCHEMAS = {
    "breast_cancer": BREAST_CANCER_SCHEMA,
    "digits": DIGITS_SCHEMA,
    "diabetes": DIABETES_SCHEMA,
}


# ===========================================================================
# PART 4 -- Unit tests
# ===========================================================================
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


# ===========================================================================
# PART 5 -- Manual sanity check when run directly (not via pytest)
# ===========================================================================
if __name__ == "__main__":
    example = {
        "pca__n_components": 5,
        "selectkbest__k": 8,
        "solver": "lbfgs",
        "penalty": "l1",
    }
    valid, violated = BREAST_CANCER_SCHEMA.is_valid(example)
    print("Example config:", example)
    print("Valid:", valid)
    print("Violated constraints:", violated)
    for line in BREAST_CANCER_SCHEMA.explain(example):
        print(" -", line)
    print("\n(Run 'pytest constraints.py -v' to run the full unit test suite.)")
