"""
Running studies, the real-fit 'oracle', and schema validation.

Three arms of the experiment:
  baseline     plain independent sampling; invalid configs crash -> trial FAIL
  catch_prune  the hand-made workaround: still fit, catch the error afterwards,
               raise TrialPruned (compute is already spent)
  constrained  the schema is checked FIRST; invalid configs raise TrialPruned
               before any model is built
"""
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .constraints import CompatibilitySchema
from .space import DataBundle, build_estimator, make_schema, suggest

optuna.logging.set_verbosity(optuna.logging.CRITICAL)
CLIP_MSG = "is greater than n_features"
MODES = ("baseline", "catch_prune", "constrained")


class InvalidConfig(Exception):
    """scikit-learn silently clipped a value (e.g. k > n_features)."""


def fit_eval(cfg, model, X_fit, y_fit, X_ev, y_ev):
    """Really build, fit and score. Raises on a hard error, and ALSO raises InvalidConfig
    if scikit-learn only warned that k was clipped."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est = build_estimator(cfg, model)
        est.fit(X_fit, y_fit)
        pred = est.predict(X_ev)
    for w in caught:
        if CLIP_MSG in str(w.message):
            raise InvalidConfig("silent clipping: " + str(w.message))
    return accuracy_score(y_ev, pred), est


def oracle(cfg, model, ds: DataBundle):
    """Ground truth: does this config really work? Never looks at the schema."""
    try:
        fit_eval(cfg, model, ds.X_fit, ds.y_fit, ds.X_val, ds.y_val)
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:140]}"


@dataclass
class RunResult:
    model: str
    mode: str
    seed: int
    dataset: str
    df: pd.DataFrame
    summary: Dict[str, Any]
    best_cfg: Optional[Dict[str, Any]]
    cm: Optional[np.ndarray]
    class_names: List[str]
    report: Optional[pd.DataFrame]
    log_lines: List[str] = field(default_factory=list)


def _ms(sec: float) -> str:
    return f"{sec * 1000:8.1f} ms"


def run_study(ds: DataBundle, model: str, mode: str, n_trials: int, seed: int,
              schema: Optional[CompatibilitySchema] = None,
              on_log: Optional[Callable[[str], None]] = None) -> RunResult:
    assert mode in MODES
    schema = schema or make_schema(model, ds)
    rows: List[Dict[str, Any]] = []
    log_lines: List[str] = []
    t0 = time.perf_counter()

    def log(line: str):
        log_lines.append(line)
        if on_log:
            on_log(line)

    def objective(trial: optuna.Trial):
        cfg = suggest(trial, model, ds)
        if mode == "constrained":
            ok, violated = schema.is_valid(cfg)
            if not ok:
                trial.set_user_attr("violated", violated)
                raise optuna.TrialPruned("blocked by: " + ", ".join(violated))
        try:
            score, _ = fit_eval(cfg, model, ds.X_fit, ds.y_fit, ds.X_val, ds.y_val)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e)[:140]}"
            trial.set_user_attr("error", msg)
            if mode == "catch_prune":
                raise optuna.TrialPruned("caught after fit: " + msg)
            raise
        return score

    def callback(study, t):
        elapsed = time.perf_counter() - t0
        dur = t.duration.total_seconds() if t.duration else 0.0
        state = t.state.name
        row = {"trial": t.number, "state": state, "value": t.value, "duration_s": dur,
               "elapsed_s": elapsed, "violated": ", ".join(t.user_attrs.get("violated", [])),
               "error": t.user_attrs.get("error", ""), **t.params}
        rows.append(row)
        tag = f"[{mode[:4]} t{t.number:03d}]"
        if state == "COMPLETE":
            log(f"{tag} OK      val_acc={t.value:.4f} {_ms(dur)}")
        elif state == "PRUNED" and row["error"]:
            log(f"{tag} CAUGHT  {row['error']} (fit already paid) {_ms(dur)}")
        elif state == "PRUNED":
            log(f"{tag} PRUNED  {row['violated']}  (no model fitted) {_ms(dur)}")
        else:
            log(f"{tag} {'SCHEMA GAP!' if mode == 'constrained' else 'FAILED':7s} {row['error']} {_ms(dur)}")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    log(f"--- {model} | {mode} | seed={seed} | {n_trials} trials | {len(schema)} rules ---")
    study.optimize(objective, n_trials=n_trials, catch=(Exception,), callbacks=[callback])
    total = time.perf_counter() - t0

    df = pd.DataFrame(rows)
    best_cfg, cm, report, test_acc = None, None, None, np.nan
    complete = df[df.state == "COMPLETE"]
    if len(complete):
        best_cfg = dict(study.best_trial.params)
        est = build_estimator(best_cfg, model)
        est.fit(ds.X_train, ds.y_train)
        pred = est.predict(ds.X_test)
        test_acc = accuracy_score(ds.y_test, pred)
        cm = confusion_matrix(ds.y_test, pred)
        rep = classification_report(ds.y_test, pred, target_names=ds.class_names, output_dict=True, zero_division=0)
        report = pd.DataFrame(rep).T.round(3)

    n_fail = int((df.state == "FAIL").sum())
    n_pruned = int((df.state == "PRUNED").sum())
    summary = {
        "model": model, "mode": mode, "seed": seed, "trials": len(df),
        "valid_trials": int(len(complete)), "failed": n_fail, "pruned": n_pruned,
        "invalid_pct": 100.0 * (n_fail + n_pruned) / max(len(df), 1),
        "time_on_invalid_s": float(df[df.state.isin(["FAIL", "PRUNED"])].duration_s.sum()),
        "total_s": total,
        "best_val_acc": float(complete.value.max()) if len(complete) else np.nan,
        "test_acc": float(test_acc),
        "unexpected_failures": n_fail if mode == "constrained" else 0,
    }
    log(f"--- done: {summary['valid_trials']} valid, {n_pruned} pruned, {n_fail} failed, "
        f"best val_acc={summary['best_val_acc']:.4f}, test_acc={test_acc:.4f}, {total:.1f}s ---")
    return RunResult(model, mode, seed, ds.name, df, summary, best_cfg, cm, ds.class_names, report, log_lines)


def best_so_far(df: pd.DataFrame):
    vals = df.value.where(df.state == "COMPLETE")
    return vals.cummax().to_numpy(), df.elapsed_s.to_numpy()


def curve_on_time_grid(df: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    best, elapsed = best_so_far(df)
    out = np.full(len(grid), np.nan)
    idx = np.searchsorted(elapsed, grid, side="right") - 1
    ok = idx >= 0
    out[ok] = best[idx[ok]]
    return out


def scored_on_time_grid(df: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """How many trials had produced a score by each moment."""
    n = (df.state == "COMPLETE").cumsum().to_numpy()
    idx = np.searchsorted(df.elapsed_s.to_numpy(), grid, side="right") - 1
    return np.where(idx >= 0, n[np.clip(idx, 0, None)], 0).astype(float)


def time_to_reach(df: pd.DataFrame, target: float) -> float:
    best, elapsed = best_so_far(df)
    hit = np.where(best >= target - 1e-12)[0]
    return float(elapsed[hit[0]]) if len(hit) else float("nan")


def validate_schema(ds: DataBundle, model: str, n: int, seed: int,
                    schema: Optional[CompatibilitySchema] = None,
                    on_progress: Optional[Callable[[int, int], None]] = None) -> pd.DataFrame:
    """Compare the schema's verdict with the real-fit verdict on random configs."""
    schema = schema or make_schema(model, ds)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    rows = []
    for i in range(n):
        trial = study.ask()
        cfg = suggest(trial, model, ds)
        schema_ok, violated = schema.is_valid(cfg)
        oracle_ok, reason = oracle(cfg, model, ds)
        if schema_ok and oracle_ok:
            outcome = "correct: allowed & works"
        elif (not schema_ok) and (not oracle_ok):
            outcome = "correct: blocked & fails"
        elif not schema_ok:
            outcome = "OVER-BLOCK (valid config lost)"
        else:
            outcome = "UNDER-BLOCK (bad config let through)"
        rows.append({"schema_allows": schema_ok, "really_works": oracle_ok, "outcome": outcome,
                     "violated": ", ".join(violated), "sklearn_said": reason, **cfg})
        study.tell(trial, 0.0)
        if on_progress:
            on_progress(i + 1, n)
    return pd.DataFrame(rows)


def validity_counts(v: pd.DataFrame) -> Dict[str, int]:
    """'invalid' is the positive class: what the schema must catch."""
    blocked, fails = ~v.schema_allows, ~v.really_works
    return {"TP": int((blocked & fails).sum()), "TN": int((~blocked & ~fails).sum()),
            "FP": int((blocked & ~fails).sum()),   # OVER-BLOCK: a valid config lost
            "FN": int((~blocked & fails).sum())}   # UNDER-BLOCK: a bad config leaked
