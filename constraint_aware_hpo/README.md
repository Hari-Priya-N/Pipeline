# Constraint-Aware Hyperparameter Search - project + Streamlit lab

A declarative compatibility layer that rejects invalid hyperparameter combinations **before** Optuna fits a model,
plus an interactive app that shows the logs, confusion matrices and how the idea behaves for different models.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py          # the interactive lab
pytest tests -v               # automated checks
```

## Layout
| Path | What it is |
|---|---|
| `chpo/constraints.py` | `Constraint` + `CompatibilitySchema` - rules as data, one generic checker |
| `chpo/space.py` | datasets, ONE search-space definition, pipeline builder, the rules for each model |
| `chpo/engine.py` | the three experiment arms, the real-fit *oracle*, schema validation, time-to-target |
| `chpo/viz.py` | matplotlib figures (confusion matrices, convergence curves) |
| `app.py` | Streamlit app: Learn / Rules / Run & logs / Results / Models & confusion / Validation |
| `tests/` | pytest: rules, schema-vs-reality agreement for all 5 models, arm behaviour |
| `phases/` | your original Phase 1-4 scripts, unchanged |

## The pipeline
`Scaler -> (none | PCA | NMF) -> SelectKBest -> classifier` with five classifiers
(Logistic Regression, SVM, Random Forest, kNN, Multinomial NB) on three datasets (breast_cancer, wine, digits).

## The three experiment arms
1. **baseline** - plain Optuna; invalid configs are fitted, crash, and become `FAIL` trials.
2. **catch & prune** - still fitted, but the error is caught and turned into `TrialPruned` (the hand-made workaround).
3. **constrained** - the schema rejects the config first; no model is built.

Why three: Optuna's TPE sampler learns from `PRUNED` trials but ignores `FAIL` ones, so some of the baseline-vs-constrained
gain in *valid trials* comes from that Optuna behaviour alone. Comparing constrained with catch & prune isolates what the schema adds:
**the same search path with far less compute wasted on invalid trials**, and rules that are reusable, readable and testable.

## Adding your own rule
In `chpo/space.py`, inside `make_schema`, append a `Constraint(name, description, predicate, kind, failure_mode)`.
Then run the **Validation** tab: if it reports over-blocks or under-blocks, the rule disagrees with scikit-learn.

## Notes
- Tested with scikit-learn 1.9, Optuna 5.0, Streamlit 1.67 (`LogisticRegression(penalty=...)` is deprecated in recent scikit-learn but still works; warnings are silenced).
- Search ranges extend a little past each dataset's real limits (features + 8, 1.5 x training size for kNN), so a large share of configs is invalid; edit `search_space` in `chpo/space.py` to change how generous they are.
- Results use a validation split inside the search and a separate held-out test split for confusion matrices.
