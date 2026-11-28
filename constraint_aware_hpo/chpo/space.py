"""
Search spaces, datasets, pipelines and the rule list for each model.

One pipeline template is used for every model:

    Scaler -> (optional) Reducer -> SelectKBest -> Classifier

Which pieces are compatible depends on the choices made in OTHER pieces -
that is exactly the situation the project is about.
"""
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import NMF, PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from .constraints import CompatibilitySchema, Constraint

MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "svm": "SVM (SVC)",
    "rf": "Random Forest",
    "knn": "k-Nearest Neighbours",
    "mnb": "Multinomial Naive Bayes",
}
DATASETS = ["breast_cancer", "wine", "digits"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@dataclass
class DataBundle:
    name: str
    class_names: List[str]
    n_features: int
    n_classes: int
    # inner split used INSIDE the search (fit / validation)
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    # outer split used for the final, honest test of the best config
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    @property
    def n_fit(self) -> int:
        return len(self.X_fit)


def load_data(name: str, seed: int = 42) -> DataBundle:
    loader = {"breast_cancer": load_breast_cancer, "wine": load_wine, "digits": load_digits}[name]
    d = loader()
    X, y = d.data, d.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    X_f, X_v, y_f, y_v = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed)
    return DataBundle(
        name=name, class_names=[str(c) for c in d.target_names], n_features=X.shape[1],
        n_classes=len(np.unique(y)), X_fit=X_f, y_fit=y_f, X_val=X_v, y_val=y_v,
        X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
    )


# --------------------------------------------------------------------------
# Search space (ONE definition used by Optuna, by the app widgets and by the
# validator, so they can never drift apart)
# --------------------------------------------------------------------------
def search_space(model: str, ds: "DataBundle") -> Dict[str, tuple]:
    """Ranges grow a little past the real limits of the dataset, so some (not most) configs are invalid."""
    over = ds.n_features + 8
    sp: Dict[str, tuple] = {
        "scaler": ("cat", ["standard", "minmax"]),
        "reducer": ("cat", ["none", "pca", "nmf"]),
        "reducer_n": ("int", 2, over),
        "k": ("int", 1, over),
    }
    if model == "logreg":
        sp.update({
            "lr_C": ("float", 1e-3, 1e2, True),
            "lr_solver": ("cat", ["lbfgs", "liblinear", "saga", "newton-cg"]),
            "lr_penalty": ("cat", ["l1", "l2", "elasticnet", "none"]),
            "lr_l1_ratio": ("float", 0.0, 1.0, False),
        })
    elif model == "svm":
        sp.update({
            "svm_C": ("float", 1e-2, 1e2, True),
            "svm_kernel": ("cat", ["linear", "rbf", "poly", "sigmoid"]),
            "svm_gamma": ("cat", ["scale", "auto"]),
            "svm_degree": ("int", 2, 4),
        })
    elif model == "rf":
        sp.update({
            "rf_n_estimators": ("int", 10, 80),
            "rf_max_depth": ("int", 2, 20),
            "rf_max_features": ("cat", ["sqrt", "log2"]),
        })
    elif model == "knn":
        sp.update({
            "knn_n_neighbors": ("int", 1, int(1.5 * ds.n_fit)),
            "knn_weights": ("cat", ["uniform", "distance"]),
            "knn_p": ("int", 1, 2),
        })
    elif model == "mnb":
        sp.update({"mnb_alpha": ("float", 1e-3, 1e1, True)})
    else:
        raise ValueError(model)
    return sp


def suggest(trial, model: str, ds: "DataBundle") -> Dict[str, Any]:
    """Sample EVERY parameter independently - this is the 'plain Optuna' premise."""
    cfg: Dict[str, Any] = {}
    for name, spec in search_space(model, ds).items():
        kind = spec[0]
        if kind == "cat":
            cfg[name] = trial.suggest_categorical(name, spec[1])
        elif kind == "int":
            cfg[name] = trial.suggest_int(name, spec[1], spec[2])
        else:
            cfg[name] = trial.suggest_float(name, spec[1], spec[2], log=spec[3])
    return cfg


# --------------------------------------------------------------------------
# Building the real scikit-learn pipeline
# --------------------------------------------------------------------------
def build_estimator(cfg: Dict[str, Any], model: str) -> Pipeline:
    steps = []
    # clip=True keeps validation data inside [0, 1] so NMF/NB never see tiny negatives
    steps.append(("scaler", StandardScaler() if cfg["scaler"] == "standard" else MinMaxScaler(clip=True)))
    if cfg["reducer"] == "pca":
        steps.append(("reducer", PCA(n_components=cfg["reducer_n"], random_state=0)))
    elif cfg["reducer"] == "nmf":
        steps.append(("reducer", NMF(n_components=cfg["reducer_n"], init="nndsvda", max_iter=200, random_state=0)))
    steps.append(("select", SelectKBest(f_classif, k=cfg["k"])))

    if model == "logreg":
        pen = None if cfg["lr_penalty"] == "none" else cfg["lr_penalty"]
        kw = dict(C=cfg["lr_C"], solver=cfg["lr_solver"], penalty=pen, max_iter=200)
        if pen == "elasticnet":
            kw["l1_ratio"] = cfg["lr_l1_ratio"]
        clf = LogisticRegression(**kw)
    elif model == "svm":
        clf = SVC(C=cfg["svm_C"], kernel=cfg["svm_kernel"], gamma=cfg["svm_gamma"], degree=cfg["svm_degree"])
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=cfg["rf_n_estimators"], max_depth=cfg["rf_max_depth"],
            max_features=cfg["rf_max_features"], random_state=0, n_jobs=1)
    elif model == "knn":
        clf = KNeighborsClassifier(n_neighbors=cfg["knn_n_neighbors"], weights=cfg["knn_weights"], p=cfg["knn_p"])
    elif model == "mnb":
        clf = MultinomialNB(alpha=cfg["mnb_alpha"])
    else:
        raise ValueError(model)
    steps.append(("clf", clf))
    return Pipeline(steps)


# --------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------
_PENALTIES_BY_SOLVER = {
    "lbfgs": {"l2", "none"},
    "newton-cg": {"l2", "none"},
    "liblinear": {"l1", "l2"},
    "saga": {"l1", "l2", "elasticnet", "none"},
}


def out_dim(cfg, n_features: int) -> int:
    return n_features if cfg["reducer"] == "none" else cfg["reducer_n"]


def make_schema(model: str, ds: DataBundle) -> CompatibilitySchema:
    nf, nfit, ncls = ds.n_features, ds.n_fit, ds.n_classes
    rules: List[Constraint] = [
        Constraint(
            "nmf_needs_nonnegative_input",
            "NMF needs non-negative input, but StandardScaler produces negative values. Use MinMax scaling with NMF.",
            lambda c: c["reducer"] != "nmf" or c["scaler"] == "minmax",
            kind="cross-step", failure_mode="error"),
        Constraint(
            "reducer_n_within_data",
            f"PCA/NMF cannot keep more components than min(samples, features) = min({nfit}, {nf}) = {min(nfit, nf)}.",
            lambda c: c["reducer"] == "none" or c["reducer_n"] <= min(nfit, nf),
            kind="ceiling", failure_mode="error"),
        Constraint(
            "k_within_output_dim",
            "SelectKBest k must not exceed the number of features reaching it "
            "(all features if no reducer, otherwise the reducer's n_components). sklearn only warns and clips.",
            lambda c: c["k"] <= out_dim(c, nf),
            kind="cross-step", failure_mode="silent"),
    ]
    if model == "logreg":
        rules += [
            Constraint(
                "lr_solver_supports_penalty",
                "The chosen solver must support the chosen penalty (lbfgs/newton-cg: l2 or none; "
                "liblinear: l1 or l2; saga: all).",
                lambda c: c["lr_penalty"] in _PENALTIES_BY_SOLVER[c["lr_solver"]],
                kind="categorical", failure_mode="error"),
            Constraint(
                "lr_liblinear_needs_two_classes",
                f"The liblinear solver does not support multiclass problems (this dataset has {ncls} classes).",
                lambda c: c["lr_solver"] != "liblinear" or ncls == 2,
                kind="ceiling", failure_mode="error"),
        ]
    elif model == "knn":
        rules.append(Constraint(
            "knn_neighbors_within_fit_size",
            f"n_neighbors cannot exceed the number of training samples ({nfit}).",
            lambda c: c["knn_n_neighbors"] <= nfit,
            kind="ceiling", failure_mode="error"))
    elif model == "mnb":
        rules.append(Constraint(
            "mnb_needs_nonnegative_input",
            "MultinomialNB needs non-negative features: only MinMax scaling with no reducer, or with NMF, keeps them >= 0 "
            "(StandardScaler and PCA both create negatives).",
            lambda c: c["scaler"] == "minmax" and c["reducer"] in ("none", "nmf"),
            kind="cross-step", failure_mode="error"))
    return CompatibilitySchema(f"{MODEL_LABELS[model]} on {ds.name}", rules)
