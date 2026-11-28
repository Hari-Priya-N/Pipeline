# Constraint-Aware Hyperparameter Search

A declarative compatibility layer that rejects invalid hyperparameter combinations **before** Optuna fits a model,
with a Streamlit app that shows the pipeline, its rules and the results.

```bash
pip install -r requirements.txt
streamlit run app.py      # the app
pytest tests -v           # automated checks
```

| Path | What it is |
|---|---|
| `chpo/constraints.py` | `Constraint` and `CompatibilitySchema`: rules as data, one generic checker |
| `chpo/space.py` | datasets, the single search-space definition, pipeline builder, rules per model |
| `chpo/engine.py` | the three experiment arms, the real-fit oracle, schema validation, time-to-target |
| `chpo/viz.py` | figures |
| `app.py` | the Streamlit page |
| `phases/` | the original Phase 1 to 4 scripts, unchanged |

Pipeline: `Scaler -> (none | PCA | NMF) -> SelectKBest -> model`, five models, three datasets.

Arms: **baseline** (invalid configs crash), **catch & prune** (fit first, catch the error, prune afterwards) and
**constrained** (rules first, nothing fitted). Optuna's TPE sampler learns from pruned trials but ignores failed ones, so the
catch & prune arm is what separates the schema's own contribution (same search path, far less time wasted) from that effect.

To add a rule, append a `Constraint(...)` inside `make_schema` in `chpo/space.py`, then run the experiment: the
"Schema against real fits" matrices show whether it disagrees with scikit-learn.

Tested with scikit-learn 1.9, Optuna 5.1, Streamlit 1.67. `LogisticRegression(penalty=...)` is deprecated in recent
scikit-learn but still works.
