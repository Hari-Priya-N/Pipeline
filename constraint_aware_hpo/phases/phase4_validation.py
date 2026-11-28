"""
Phase 4 -- Correctness Validation
Constraint-Aware Hyperparameter Search for Compatible ML Pipelines

Question this script answers, with evidence:
    Does the compatibility schema ever BLOCK a configuration that is actually
    valid (over-blocking), or ALLOW one that is actually invalid (under-blocking)?

Method
------
For every configuration we compare two independent verdicts:

  1. SCHEMA verdict  -- schema.is_valid(config)           (Phase 2 rules)
  2. ORACLE verdict  -- actually build and fit the pipeline with NO schema,
                        and call the config invalid if either
                          (a) sklearn raises an exception, or
                          (b) sklearn emits its "k is greater than n_features"
                              warning (it silently clips k instead of erroring).
                        The oracle never looks at the schema, so agreement
                        between the two is real evidence, not circular.

Three checks:
  A. EXHAUSTIVE   every config on a discretised version of each search space
  B. RANDOM       random configs drawn from the real continuous ranges
  C. SELF-TEST    deliberately break one rule (make it too strict) and confirm
                  this harness DETECTS the over-blocking -- proving the
                  validation is capable of failing, not a rubber stamp.

Outcome categories (schema verdict vs oracle verdict):
  agree_valid     schema allows, oracle works            (correct)
  agree_invalid   schema blocks, oracle fails            (correct)
  OVER-BLOCK      schema blocks, oracle works            (BAD: lost a valid config)
  UNDER-BLOCK     schema allows, oracle fails            (BAD: let a bad config through)

Run:     python phase4_validation.py
Outputs: results/validation_report.csv, results/validation_summary.png
Needs:   constraints.py in the same folder.
"""

import itertools
import os
import random
import time
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_digits, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.decomposition import PCA, NMF
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge

from constraints import (
    CompatibilitySchema, Constraint,
    BREAST_CANCER_SCHEMA, DIGITS_SCHEMA, DIABETES_SCHEMA,
)

RANDOM_STATE = 42
N_RANDOM = 300           # random spot-check configs per pipeline
os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------------
# Data (same splits as Phases 1 and 3)
# ---------------------------------------------------------------------------
_bc_X, _bc_y = load_breast_cancer(return_X_y=True)
_bc_Xtr, _, _bc_ytr, _ = train_test_split(_bc_X, _bc_y, test_size=0.25, random_state=RANDOM_STATE)

_dg_X, _dg_y = load_digits(return_X_y=True)
_dg_Xtr, _, _dg_ytr, _ = train_test_split(_dg_X, _dg_y, test_size=0.25, random_state=RANDOM_STATE)

_db_X, _db_y = load_diabetes(return_X_y=True)
_db_Xtr, _, _db_ytr, _ = train_test_split(_db_X, _db_y, test_size=0.25, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# ORACLES: fit the real pipeline with no schema. Return True if it worked cleanly.
# ---------------------------------------------------------------------------
def _clean_fit(fn):
    """Run fn(); return False on any exception OR on sklearn's silent
    'k greater than n_features' clipping warning. Convergence warnings and
    deprecation noise are ignored -- they are not compatibility problems."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fn()
        except Exception:
            return False
    for w in caught:
        if "is greater than n_features" in str(w.message):
            return False
    return True


def oracle_breast_cancer(cfg):
    def run():
        pca = PCA(n_components=cfg["pca__n_components"], random_state=RANDOM_STATE)
        skb = SelectKBest(score_func=f_classif, k=cfg["selectkbest__k"])
        penalty = None if cfg["penalty"] == "none" else cfg["penalty"]
        clf = LogisticRegression(solver=cfg["solver"], penalty=penalty,
                                 l1_ratio=cfg.get("l1_ratio"), max_iter=300)
        Xp = pca.fit_transform(_bc_Xtr)
        Xk = skb.fit_transform(Xp, _bc_ytr)
        clf.fit(Xk, _bc_ytr)
    return _clean_fit(run)


def oracle_digits(cfg):
    def run():
        scaler = StandardScaler() if cfg["scaler_type"] == "standard" else MinMaxScaler()
        nmf = NMF(n_components=cfg["nmf__n_components"], init="random",
                  random_state=RANDOM_STATE, max_iter=300)
        Xs = scaler.fit_transform(_dg_Xtr)
        Xn = nmf.fit_transform(Xs)
        LogisticRegression(max_iter=300).fit(Xn, _dg_ytr)
    return _clean_fit(run)


def oracle_diabetes(cfg):
    def run():
        poly = PolynomialFeatures(degree=cfg["poly__degree"], include_bias=False)
        Xp = poly.fit_transform(_db_Xtr)
        skb = SelectKBest(score_func=f_regression, k=cfg["selectkbest__k"])
        Xk = skb.fit_transform(Xp, _db_ytr)
        Ridge(alpha=cfg["ridge__alpha"]).fit(Xk, _db_ytr)
    return _clean_fit(run)


# ---------------------------------------------------------------------------
# Config generators
# ---------------------------------------------------------------------------
def bc_exhaustive():
    for n, k, solver, penalty in itertools.product(
        range(2, 16), range(1, 16), ["lbfgs", "liblinear", "saga"],
        ["l1", "l2", "elasticnet", "none"],
    ):
        ratios = [0.5, None] if penalty == "elasticnet" else [None]
        for l1r in ratios:
            yield {"pca__n_components": n, "selectkbest__k": k, "solver": solver,
                   "penalty": penalty, "l1_ratio": l1r}


def bc_random(rng):
    penalty = rng.choice(["l1", "l2", "elasticnet", "none"])
    return {
        "pca__n_components": rng.randint(2, 15), "selectkbest__k": rng.randint(1, 15),
        "solver": rng.choice(["lbfgs", "liblinear", "saga"]), "penalty": penalty,
        "l1_ratio": rng.uniform(0.0, 1.0) if penalty == "elasticnet" else None,
    }


def dg_exhaustive():
    for scaler, n in itertools.product(["standard", "minmax"], range(2, 21)):
        yield {"scaler_type": scaler, "nmf__n_components": n}


def dg_random(rng):
    return {"scaler_type": rng.choice(["standard", "minmax"]),
            "nmf__n_components": rng.randint(2, 20)}


def db_exhaustive():
    for deg, k, alpha in itertools.product(range(1, 4), range(1, 41), [0.01, 1.0, 10.0]):
        yield {"poly__degree": deg, "selectkbest__k": k, "ridge__alpha": alpha}


def db_random(rng):
    return {"poly__degree": rng.randint(1, 3), "selectkbest__k": rng.randint(1, 40),
            "ridge__alpha": float(np.exp(rng.uniform(np.log(0.01), np.log(10.0))))}


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------
def compare(configs, schema, oracle):
    counts = {"agree_valid": 0, "agree_invalid": 0, "OVER-BLOCK": 0, "UNDER-BLOCK": 0}
    mismatches = []
    for cfg in configs:
        schema_ok, violated = schema.is_valid(cfg)
        oracle_ok = oracle(cfg)
        if schema_ok and oracle_ok:
            counts["agree_valid"] += 1
        elif (not schema_ok) and (not oracle_ok):
            counts["agree_invalid"] += 1
        elif (not schema_ok) and oracle_ok:
            counts["OVER-BLOCK"] += 1
            mismatches.append(("OVER-BLOCK", cfg, violated))
        else:
            counts["UNDER-BLOCK"] += 1
            mismatches.append(("UNDER-BLOCK", cfg, violated))
    return counts, mismatches


def make_overstrict_schema():
    """Self-test: copy the breast_cancer schema but make the k rule too strict
    (k < n_components instead of k <= n_components). Valid configs with
    k == n_components will now be wrongly blocked."""
    strict = []
    for c in BREAST_CANCER_SCHEMA.constraints:
        if c.name == "k_within_pca_components":
            c = Constraint(c.name, c.description + " [DELIBERATELY TOO STRICT]",
                           lambda cfg: cfg["selectkbest__k"] < cfg["pca__n_components"])
        strict.append(c)
    return CompatibilitySchema("breast_cancer (over-strict self-test)", strict)


def main():
    rng = random.Random(RANDOM_STATE)
    pipelines = [
        ("breast_cancer", BREAST_CANCER_SCHEMA, oracle_breast_cancer, bc_exhaustive, bc_random),
        ("digits", DIGITS_SCHEMA, oracle_digits, dg_exhaustive, dg_random),
        ("diabetes", DIABETES_SCHEMA, oracle_diabetes, db_exhaustive, db_random),
    ]

    rows = []
    all_mismatches = []

    for name, schema, oracle, exhaustive_fn, random_fn in pipelines:
        for mode in ["exhaustive", "random"]:
            if mode == "exhaustive":
                configs = list(exhaustive_fn())
            else:
                configs = [random_fn(rng) for _ in range(N_RANDOM)]
            t0 = time.time()
            counts, mism = compare(configs, schema, oracle)
            secs = time.time() - t0
            total = len(configs)
            agree = counts["agree_valid"] + counts["agree_invalid"]
            rows.append({
                "pipeline": name, "mode": mode, "configs_checked": total,
                "agree_valid": counts["agree_valid"], "agree_invalid": counts["agree_invalid"],
                "over_block": counts["OVER-BLOCK"], "under_block": counts["UNDER-BLOCK"],
                "agreement_pct": round(100.0 * agree / total, 3),
                "seconds": round(secs, 1),
            })
            print(f"[{name:13s} {mode:10s}] {total:5d} configs | "
                  f"agree {agree:5d} | OVER-BLOCK {counts['OVER-BLOCK']} | "
                  f"UNDER-BLOCK {counts['UNDER-BLOCK']} | {secs:5.1f}s")
            for kind, cfg, violated in mism:
                all_mismatches.append((name, mode, kind, cfg, violated))

    # --- C. self-test: can the harness actually catch a bad rule? ---
    bad_schema = make_overstrict_schema()
    bc_cfgs = list(bc_exhaustive())
    bad_counts, _ = compare(bc_cfgs, bad_schema, oracle_breast_cancer)
    print(f"\n[SELF-TEST over-strict rule] OVER-BLOCK detected: {bad_counts['OVER-BLOCK']} "
          f"(must be > 0 for the harness to be meaningful)")
    rows.append({
        "pipeline": "breast_cancer (over-strict self-test)", "mode": "exhaustive",
        "configs_checked": len(bc_cfgs),
        "agree_valid": bad_counts["agree_valid"], "agree_invalid": bad_counts["agree_invalid"],
        "over_block": bad_counts["OVER-BLOCK"], "under_block": bad_counts["UNDER-BLOCK"],
        "agreement_pct": round(100.0 * (bad_counts["agree_valid"] + bad_counts["agree_invalid"]) / len(bc_cfgs), 3),
        "seconds": 0.0,
    })

    df = pd.DataFrame(rows)
    df.to_csv("results/validation_report.csv", index=False)

    real = df[~df["pipeline"].str.contains("self-test")]
    total_over = int(real["over_block"].sum())
    total_under = int(real["under_block"].sum())
    total_cfgs = int(real["configs_checked"].sum())

    print("\n" + "=" * 70)
    print(f"TOTAL configs checked (real schemas): {total_cfgs}")
    print(f"OVER-BLOCK  (valid config wrongly blocked): {total_over}")
    print(f"UNDER-BLOCK (invalid config wrongly allowed): {total_under}")
    if total_over == 0 and total_under == 0:
        print("RESULT: schema and oracle agree on every configuration checked.")
    else:
        print("RESULT: MISMATCHES FOUND -- details below. Fix the schema before relying on it.")
        for name, mode, kind, cfg, violated in all_mismatches[:15]:
            print(f"  {kind} [{name}/{mode}] violated={violated} cfg={cfg}")
        if len(all_mismatches) > 15:
            print(f"  ... and {len(all_mismatches) - 15} more")

    # --- chart ---
    fig, ax = plt.subplots(figsize=(9, 5))
    ex = real[real["mode"] == "exhaustive"]
    rn = real[real["mode"] == "random"]
    x = np.arange(len(ex))
    w = 0.35
    ax.bar(x - w / 2, ex["agreement_pct"], w, label="Exhaustive", color="#1E6E5C")
    ax.bar(x + w / 2, rn["agreement_pct"], w, label="Random spot-check", color="#6FBDA8")
    ax.set_xticks(x)
    ax.set_xticklabels(ex["pipeline"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Schema vs. oracle agreement (%)")
    ax.set_title("Phase 4: Schema Agrees with Real Pipeline Behaviour")
    ax.legend(loc="lower right")
    for i, (a, b, na, nb) in enumerate(zip(ex["agreement_pct"], rn["agreement_pct"],
                                           ex["configs_checked"], rn["configs_checked"])):
        ax.text(i - w / 2, a + 0.2, f"{a:.1f}%\n(n={na})", ha="center", fontsize=8)
        ax.text(i + w / 2, b + 0.2, f"{b:.1f}%\n(n={nb})", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("results/validation_summary.png", dpi=150)
    print("\nSaved: results/validation_report.csv, results/validation_summary.png")


if __name__ == "__main__":
    main()
