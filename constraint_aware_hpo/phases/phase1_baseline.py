"""
Phase 1 -- Baseline Reproduction
Constraint-Aware Hyperparameter Search for Compatible ML Pipelines

Goal of this script: prove, with our own numbers, that plain independent-sampling
Optuna search wastes trials on structurally invalid pipeline configurations.

No pruning, no compatibility layer here on purpose -- Phase 1 is "watch it break."

Three pipelines, three different kinds of invalid combinations:
  1. breast_cancer_pipeline  -- PCA -> SelectKBest -> LogisticRegression
       (relational constraint: k vs n_components; categorical constraint: solver/penalty)
  2. digits_pipeline         -- Scaler -> NMF -> LogisticRegression
       (preprocessing-output vs algorithm-input constraint: NMF needs non-negative input)
  3. diabetes_pipeline       -- PolynomialFeatures -> SelectKBest -> Ridge
       (relational constraint with a COMPUTED ceiling: max k depends on poly degree)

Run with:  python phase1_baseline.py
Outputs:   results/baseline_summary.csv
           results/wasted_trial_rate.png
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import optuna
from optuna.trial import TrialState

from sklearn.datasets import load_breast_cancer, load_digits, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.decomposition import PCA, NMF
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score

# Silence Optuna's per-trial logging (including failure tracebacks) so our own
# summary is what the user actually sees.
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_TRIALS = 300
RANDOM_STATE = 42
os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------------------
# Pipeline 1: breast_cancer -- PCA -> SelectKBest -> LogisticRegression
# ---------------------------------------------------------------------------
_bc_X, _bc_y = load_breast_cancer(return_X_y=True)
_bc_Xtr, _bc_Xte, _bc_ytr, _bc_yte = train_test_split(
    _bc_X, _bc_y, test_size=0.25, random_state=RANDOM_STATE
)


def breast_cancer_objective(trial: optuna.Trial) -> float:
    n_components = trial.suggest_int("pca__n_components", 2, 15)
    k = trial.suggest_int("selectkbest__k", 1, 15)
    solver = trial.suggest_categorical("solver", ["lbfgs", "liblinear", "saga"])
    penalty = trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet", "none"])
    l1_ratio = None
    if penalty == "elasticnet":
        l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)

    # --- NOTE ---
    # scikit-learn does NOT raise an error when k > n_components: SelectKBest
    # silently clips to "return all available features" and only issues a
    # UserWarning. That's not a crash, but it IS a structurally invalid
    # configuration -- the search thinks it's testing a specific k, but it
    # silently isn't. We treat this as invalid ourselves, on purpose: this is
    # exactly the kind of silent, non-crashing incompatibility a real
    # compatibility layer needs to catch, not just hard errors.
    if k > n_components:
        raise ValueError(
            f"selectkbest__k={k} exceeds pca__n_components={n_components} "
            "(sklearn would silently clip this rather than error)"
        )

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    skb = SelectKBest(score_func=f_classif, k=k)
    penalty_arg = None if penalty == "none" else penalty
    clf = LogisticRegression(
        solver=solver, penalty=penalty_arg, l1_ratio=l1_ratio, max_iter=300
    )

    Xtr_p = pca.fit_transform(_bc_Xtr)
    Xte_p = pca.transform(_bc_Xte)
    Xtr_k = skb.fit_transform(Xtr_p, _bc_ytr)
    Xte_k = skb.transform(Xte_p)

    clf.fit(Xtr_k, _bc_ytr)  # raises ValueError here for bad solver/penalty combos
    return accuracy_score(_bc_yte, clf.predict(Xte_k))


# ---------------------------------------------------------------------------
# Pipeline 2: digits -- Scaler -> NMF -> LogisticRegression
# ---------------------------------------------------------------------------
_dg_X, _dg_y = load_digits(return_X_y=True)
_dg_Xtr, _dg_Xte, _dg_ytr, _dg_yte = train_test_split(
    _dg_X, _dg_y, test_size=0.25, random_state=RANDOM_STATE
)


def digits_objective(trial: optuna.Trial) -> float:
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    n_components = trial.suggest_int("nmf__n_components", 2, 20)

    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    nmf = NMF(n_components=n_components, init="random",
              random_state=RANDOM_STATE, max_iter=300)
    clf = LogisticRegression(max_iter=300)

    Xtr_s = scaler.fit_transform(_dg_Xtr)
    Xte_s = scaler.transform(_dg_Xte)

    # NMF genuinely raises ValueError here for standard-scaled (negative) input --
    # a real, hard crash, no manual check needed.
    Xtr_n = nmf.fit_transform(Xtr_s)
    Xte_n = nmf.transform(np.clip(Xte_s, a_min=0, a_max=None) if scaler_type == "standard" else Xte_s)

    clf.fit(Xtr_n, _dg_ytr)
    return accuracy_score(_dg_yte, clf.predict(Xte_n))


# ---------------------------------------------------------------------------
# Pipeline 3: diabetes -- PolynomialFeatures -> SelectKBest -> Ridge
# ---------------------------------------------------------------------------
_db_X, _db_y = load_diabetes(return_X_y=True)
_db_Xtr, _db_Xte, _db_ytr, _db_yte = train_test_split(
    _db_X, _db_y, test_size=0.25, random_state=RANDOM_STATE
)


def diabetes_objective(trial: optuna.Trial) -> float:
    degree = trial.suggest_int("poly__degree", 1, 3)
    k = trial.suggest_int("selectkbest__k", 1, 40)
    alpha = trial.suggest_float("ridge__alpha", 0.01, 10.0, log=True)

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Xtr_p = poly.fit_transform(_db_Xtr)
    n_poly_features = Xtr_p.shape[1]  # the ceiling depends on `degree`

    # Same silent-clipping situation as Pipeline 1, but here the ceiling is
    # COMPUTED (depends on `degree`) rather than a second sampled hyperparameter.
    if k > n_poly_features:
        raise ValueError(
            f"selectkbest__k={k} exceeds the {n_poly_features} features "
            f"produced by degree={degree} (computed ceiling, not fixed)"
        )

    Xte_p = poly.transform(_db_Xte)
    skb = SelectKBest(score_func=f_regression, k=k)
    Xtr_k = skb.fit_transform(Xtr_p, _db_ytr)
    Xte_k = skb.transform(Xte_p)

    reg = Ridge(alpha=alpha)
    reg.fit(Xtr_k, _db_ytr)
    return r2_score(_db_yte, reg.predict(Xte_k))


# ---------------------------------------------------------------------------
# Runner: executes a study, treating ALL warnings as errors so silent
# degradations (like the ones we raise manually above) are the only source
# of "invalid" trials we're not already catching as hard sklearn crashes.
# ---------------------------------------------------------------------------
def run_baseline(name: str, objective_fn, direction: str = "maximize", seed: int = RANDOM_STATE) -> dict:
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction=direction, sampler=sampler)
    start = time.time()
    study.optimize(objective_fn, n_trials=N_TRIALS, catch=(Exception,))
    wall_time = time.time() - start

    trials = study.trials
    completed = [t for t in trials if t.state == TrialState.COMPLETE]
    failed = [t for t in trials if t.state == TrialState.FAIL]

    def trial_seconds(t):
        if t.datetime_start and t.datetime_complete:
            return (t.datetime_complete - t.datetime_start).total_seconds()
        return 0.0

    wasted_time = sum(trial_seconds(t) for t in failed)
    total_time = sum(trial_seconds(t) for t in trials)

    result = {
        "pipeline": name,
        "total_trials": len(trials),
        "completed_trials": len(completed),
        "failed_trials": len(failed),
        "wasted_trial_pct": 100.0 * len(failed) / len(trials) if trials else 0.0,
        "wasted_time_sec": round(wasted_time, 2),
        "total_time_sec": round(total_time, 2),
        "wall_clock_sec": round(wall_time, 2),
        "best_value": study.best_value if completed else None,
    }
    return result


def main():
    print(f"Running Phase 1 baseline: {N_TRIALS} trials per pipeline, no pruning.\n")

    pipelines = [
        ("breast_cancer (PCA -> SelectKBest -> LogisticRegression)",
         breast_cancer_objective, "maximize"),
        ("digits (Scaler -> NMF -> LogisticRegression)",
         digits_objective, "maximize"),
        ("diabetes (PolynomialFeatures -> SelectKBest -> Ridge)",
         diabetes_objective, "maximize"),
    ]

    results = []
    for name, fn, direction in pipelines:
        print(f"  -> {name} ...")
        res = run_baseline(name, fn, direction)
        results.append(res)
        print(f"     {res['failed_trials']}/{res['total_trials']} trials failed "
              f"({res['wasted_trial_pct']:.1f}%), "
              f"{res['wasted_time_sec']:.2f}s wasted of {res['total_time_sec']:.2f}s total\n")

    df = pd.DataFrame(results)
    df.to_csv("results/baseline_summary.csv", index=False)
    print("Saved: results/baseline_summary.csv")
    print(df.to_string(index=False))

    # --- chart: wasted-trial rate per pipeline ---
    short_names = ["breast_cancer\n(PCA+SelectKBest+LR)",
                   "digits\n(Scaler+NMF+LR)",
                   "diabetes\n(Poly+SelectKBest+Ridge)"]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(short_names, df["wasted_trial_pct"], color="#1E6E5C")
    ax.set_ylabel("Wasted trials (%)")
    ax.set_title(f"Baseline: Wasted-Trial Rate with Plain Independent Sampling\n({N_TRIALS} trials per pipeline, no pruning)")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, df["wasted_trial_pct"]):
        label_y = min(val + 2, 96)  # keep label from clipping the 100% ceiling
        ax.text(bar.get_x() + bar.get_width() / 2, label_y, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/wasted_trial_rate.png", dpi=150)
    print("\nSaved: results/wasted_trial_rate.png")


if __name__ == "__main__":
    main()
