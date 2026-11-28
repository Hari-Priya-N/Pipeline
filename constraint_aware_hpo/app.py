"""
Constraint-Aware HPO Lab - a Streamlit app for exploring the project.

Run with:   streamlit run app.py
"""
import time
import warnings
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from chpo.engine import (MODES, best_so_far, curve_on_time_grid, oracle, run_study,
                         time_to_reach, validate_schema, validity_counts)
from chpo.space import (DATASETS, MODEL_LABELS, load_data, make_schema, out_dim,
                        search_space)
from chpo.viz import ARMS, fig_confusion, fig_curves, fig_validity

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Constraint-Aware HPO Lab", page_icon="🧪", layout="wide")

ARM_LABEL = {"baseline": "baseline (plain Optuna)", "catch_prune": "catch & prune (after fit)",
             "constrained": "constrained (schema first)"}
ARM_COLOR = {m: c for m, c, _ in ARMS}


@st.cache_resource
def get_data(name: str):
    return load_data(name)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧪 HPO Lab")
    st.caption("Constraint-Aware Hyperparameter Search for Compatible ML Pipelines")
    st.subheader("Experiment setup")
    ds_name = st.selectbox("Dataset", DATASETS, help="Different datasets make different rules bite "
                           "(e.g. liblinear only breaks on multiclass data).")
    models = st.multiselect("Models to compare", list(MODEL_LABELS), default=["logreg", "knn", "mnb"],
                            format_func=MODEL_LABELS.get)
    n_trials = st.slider("Trials per run", 20, 300, 60, 10)
    n_seeds = st.slider("Random seeds", 1, 5, 3, help="Several seeds show how much of a difference is just luck.")
    include_catch = st.checkbox("Include the 'catch & prune' arm", True,
                                help="A fairer baseline: still fits everything, but turns errors into pruned trials.")
    arms = [a for a in MODES if include_catch or a != "catch_prune"]
    n_runs = len(models) * n_seeds * len(arms)
    st.caption(f"{n_runs} studies x {n_trials} trials. Rough time: "
               f"{max(5, int(n_runs * n_trials * 0.012))}-{max(10, int(n_runs * n_trials * 0.05))} s "
               "(Random Forest and digits are slower).")
    run_clicked = st.button("▶ Run experiment", type="primary", disabled=not models)

ds = get_data(ds_name)

st.title("Constraint-Aware Hyperparameter Search")
st.caption(f"Dataset: **{ds_name}** ({ds.n_features} features, {ds.n_classes} classes, "
           f"{ds.n_fit} samples used for fitting during the search)")

t_learn, t_rules, t_run, t_res, t_cm, t_val = st.tabs(
    ["📘 Learn", "🧩 Rules", "▶ Run & logs", "📊 Results", "🎯 Models & confusion", "✅ Validation"])

# ====================================================================== LEARN
with t_learn:
    st.header("What is this project about?")
    st.markdown("""
**Hyperparameter optimisation (HPO)** tools like Optuna try many settings of a machine-learning pipeline and keep the best.
Optuna picks each setting **independently**. But in a real pipeline, some settings only make sense *together*:
""")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Hard error**\n\n`StandardScaler` + `NMF`: NMF needs non-negative numbers, so scikit-learn crashes - "
                "but only after the pipeline starts running.")
    c2.markdown("**Silent problem**\n\n`SelectKBest(k=30)` after `PCA(10)`: scikit-learn just *warns and clips* k to 10. "
                "No crash, so the search believes it tested k=30 when it did not.")
    c3.markdown("**Computed ceiling**\n\n`KNN(n_neighbors=400)` with 106 training rows: the limit depends on the data, "
                "so no fixed range in the search space can be correct.")
    st.markdown("A pipeline with many such interdependent choices has a huge space of which a large share is *invalid* "
                "(Optuna Issue #6212 reports 307,000+ combinations in one search). Every invalid trial wastes compute.")

    with st.expander("🔧 The idea: check the rules BEFORE fitting", expanded=True):
        st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EDF2EC", fontname="Helvetica"];
 Sampler [label="Optuna sampler\\nproposes values"]; Cfg [label="one full\\nconfiguration"];
 Check [label="compatibility checker\\n(reads the rule list)", fillcolor="#0F2F2A", fontcolor="white"];
 Q [label="any rule\\nviolated?", shape=diamond, fillcolor="#FBEBD6"];
 Pruned [label="TrialPruned\\nno model is built", fillcolor="#FDF0DF"]; Fit [label="fit pipeline\\n& score", fillcolor="#E0F0E6"];
 Sampler -> Cfg -> Check -> Q; Q -> Pruned [label="yes"]; Q -> Fit [label="no"]; Pruned -> Sampler; Fit -> Sampler; }
""")
        st.markdown("Rules are **data**, not scattered `if` statements. One generic checker loops over them:")
        st.code('''Constraint(
    name="k_within_output_dim",
    predicate=lambda cfg: cfg["k"] <= out_dim(cfg),     # True = allowed
)
valid, violated = schema.is_valid(config)   # -> (False, ["k_within_output_dim"])
if not valid:
    raise optuna.TrialPruned()               # skip BEFORE fitting anything''', language="python")

    with st.expander("⚖️ The three arms of the experiment (important!)", expanded=True):
        st.markdown("""
| Arm | What happens to an invalid configuration |
|---|---|
| **baseline** | The pipeline is really fitted, it crashes, Optuna marks the trial `FAIL`. |
| **catch & prune** | Still fitted and still crashes, but your code catches the error and raises `TrialPruned`. *The common hand-made workaround.* |
| **constrained** | The schema rejects it in microseconds, **before** any model is built → `TrialPruned`. |

**Why have a middle arm?** Optuna's default TPE sampler *learns from pruned trials but ignores failed ones*
(I checked its source: it uses only `COMPLETE` and `PRUNED` trials). So just turning failures into prunes already steers the
search away from bad regions. If we compared only baseline vs constrained, we could not tell how much of the gain comes from the
**schema** and how much from this Optuna behaviour.

Expect: *baseline → catch & prune* shows more valid trials (sampler learns). *Catch & prune → constrained* shows the
**same search path** but far less **time wasted on invalid trials** - that is the schema's own contribution.
""")

    with st.expander("📏 How to read the numbers"):
        st.markdown("""
- **Invalid %** - share of trials that were failed or pruned.
- **Valid trials** - trials that really produced a score. More valid trials = more of your budget explored real configurations.
- **Time on invalid trials** - total seconds spent on invalid trials. For the schema this is just the cost of checking.
- **Time to reach the baseline's best** - how long each arm needs to match the score the baseline ended with.
- **Wall-clock for a fixed number of trials can go UP** with pruning: the freed trials are spent on real (slower) fits.
  The honest claim is *more valid configurations per trial budget*, not *less time for N trials*.
- With few trials or seeds, differences can be luck - raise the seeds slider and look at the ± band on the curves.
""")

    with st.expander("🎯 Two different confusion matrices"):
        st.markdown("""
**1. Model confusion matrix (tab *Models & confusion*)** - rows are the true class, columns the predicted class, for the best
pipeline each arm found, evaluated on a held-out test set. The diagonal counts correct predictions.
`precision = correct predictions of a class / all predictions of that class`, `recall = correct predictions of a class / all true members`.
Because the schema only removes configurations that cannot run, the **model quality should be about equal** across arms.

**2. Validity confusion matrix (tab *Validation*)** - this checks the *schema itself*. For random configurations we compare the schema's
verdict with what really happens when the pipeline is fitted (the *oracle*). "Positive" means *invalid*.

| | schema BLOCKS | schema ALLOWS |
|---|---|---|
| **really fails** | TP - correct catch | **FN - under-block**: a bad config slips through |
| **really works** | **FP - over-block**: a *valid* config is lost! | TN - correct |

Objective 3 of the project is **FP = 0**: pruning must never throw away a valid configuration. FN > 0 only means a rule is missing.
""")

    with st.expander("🧭 Guided tour (10 minutes)"):
        st.markdown("""
1. **Rules** tab - read the rules for Logistic Regression, then type a config that breaks one and see the explanation. Press *Fit it for real* to see scikit-learn agree.
2. **Run & logs** - press *Run experiment* in the sidebar. Watch `FAILED`, `CAUGHT`, `PRUNED` lines scroll by and compare their millisecond costs.
3. **Results** - compare the three arms. Which model gains the most? Why would Multinomial NB suffer more than SVM?
4. **Models & confusion** - check the model matrices look alike across arms.
5. **Validation** - run it, then tick *inject a buggy rule* and run again: see over-blocks appear. That is why the self-test exists.
6. Change the dataset to **wine** and re-run: liblinear now breaks (multiclass) and `n_neighbors` ceilings shrink.
""")

    with st.expander("🧠 Check yourself"):
        for q, a in [
            ("Why can't the search space simply be written so invalid values are never sampled?",
             "Because validity depends on *other* sampled values or on the data (k ≤ n_components, n_neighbors ≤ n_samples). Optuna's `suggest_*` ranges are fixed per parameter."),
            ("Why is 'silent clipping' counted as invalid here?",
             "The result would be a valid score for a *different* configuration than the one recorded, so the search learns wrong lessons."),
            ("A schema has 0 over-blocks but 5 under-blocks. Is that safe?",
             "It is safe for correctness (no valid config lost) but incomplete: 5 bad configs still waste time. Add the missing rule."),
            ("Why might the constrained arm have FEWER total seconds yet not always?",
             "It saves time on invalid trials but spends the freed trials on real fits. Total time for a fixed trial count can rise."),
        ]:
            st.markdown(f"**Q: {q}**")
            st.markdown(f"<details><summary>answer</summary>{a}</details>", unsafe_allow_html=True)

    with st.expander("⚠️ Honest limitations"):
        st.markdown("""
- Rules are written by hand; a rule nobody thought of is not enforced (the oracle in *Validation* is how you find such gaps).
- The oracle only counts errors and the k-clipping warning as invalid.
- Search ranges extend a little past each dataset's real limits, so invalid rates are high. Narrower ranges give smaller gains.
- Small datasets and few seeds: treat differences as indicative, not statistical proof.
""")

# ====================================================================== RULES
with t_rules:
    st.header("The compatibility rules")
    rm = st.selectbox("Pipeline model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="rules_model")
    schema = make_schema(rm, ds)
    st.caption(f"Pipeline: Scaler → (none | PCA | NMF) → SelectKBest → {MODEL_LABELS[rm]}  ·  {len(schema)} rules for {ds_name}")
    st.dataframe(pd.DataFrame(schema.table()), hide_index=True)
    st.markdown("*kind*: **cross-step** = two steps must agree · **categorical** = banned pairs · **ceiling** = limit computed from the data. "
                "*failure*: **error** = sklearn crashes · **silent** = sklearn only warns and changes the value.")

    st.subheader("Try a configuration")
    space = search_space(rm, ds)

    def _key(n):
        return f"cfg_{rm}_{n}"

    def randomize():
        rng = np.random.default_rng()
        for n, sp in space.items():
            if sp[0] == "cat":
                st.session_state[_key(n)] = sp[1][rng.integers(len(sp[1]))]
            elif sp[0] == "int":
                st.session_state[_key(n)] = int(rng.integers(sp[1], sp[2] + 1))
            else:
                v = float(np.exp(rng.uniform(np.log(sp[1]), np.log(sp[2])))) if sp[3] else float(rng.uniform(sp[1], sp[2]))
                st.session_state[_key(n)] = v

    st.button("🎲 Random configuration", on_click=randomize)
    # defaults live in session_state so the random button can overwrite them
    for n, sp in space.items():
        if _key(n) not in st.session_state:
            st.session_state[_key(n)] = (sp[1][0] if sp[0] == "cat" else sp[1] if sp[0] == "int"
                                         else float(np.sqrt(sp[1] * sp[2]) if sp[3] else (sp[1] + sp[2]) / 2))
    cols = st.columns(4)
    cfg = {}
    for i, (n, sp) in enumerate(space.items()):
        with cols[i % 4]:
            if sp[0] == "cat":
                cfg[n] = st.selectbox(n, sp[1], key=_key(n))
            elif sp[0] == "int":
                cfg[n] = st.slider(n, sp[1], sp[2], key=_key(n))
            else:
                cfg[n] = st.number_input(n, min_value=float(sp[1]), max_value=float(sp[2]), format="%.4f", key=_key(n))
    ok, violated = schema.is_valid(cfg)
    if ok:
        st.success("Schema verdict: ALLOWED (no rule violated)")
    else:
        st.error("Schema verdict: BLOCKED")
        for line in schema.explain(cfg):
            st.write("• " + line)
    if st.button("🔬 Fit it for real and compare"):
        works, why = oracle(cfg, rm, ds)
        if works and ok:
            st.success("scikit-learn agrees: it fits and scores fine.")
        elif (not works) and (not ok):
            st.success(f"scikit-learn agrees: it fails. → {why}")
        elif works and not ok:
            st.warning("OVER-BLOCK: the schema blocked a config that actually works. A rule is too strict.")
        else:
            st.warning(f"UNDER-BLOCK: the schema allowed a config that fails. → {why}")

# ====================================================================== RUN
def execute(models, arms, n_trials, n_seeds):
    prog = st.progress(0.0)
    status = st.empty()
    box = st.empty()
    buf = deque(maxlen=16)
    last = [0.0]

    def on_log(line):
        buf.append(line)
        if line.startswith("---") or time.time() - last[0] > 0.06:
            box.code("\n".join(buf), language="text")
            last[0] = time.time()

    runs, done, total = [], 0, len(models) * n_seeds * len(arms)
    for m in models:
        schema = make_schema(m, ds)
        for seed in range(n_seeds):
            for arm in arms:
                status.markdown(f"Running **{MODEL_LABELS[m]}** · arm **{arm}** · seed {seed}  ({done + 1}/{total})")
                runs.append(run_study(ds, m, arm, n_trials, seed, schema, on_log))
                done += 1
                prog.progress(done / total)
    box.code("\n".join(buf), language="text")
    status.success(f"Finished {total} studies. Open the **Results** and **Models & confusion** tabs.")
    return runs


with t_run:
    st.header("Run the experiment and watch the logs")
    st.caption("Log line format: `[arm tNNN] STATE detail  cost`. The cost column is the key: "
               "compare a `FAILED`/`CAUGHT` line (fit already paid) with a `PRUNED` line (nothing was fitted).")
    if run_clicked:
        st.session_state["runs"] = execute(models, arms, n_trials, n_seeds)
        st.session_state["run_cfg"] = dict(dataset=ds_name, trials=n_trials)
    runs = st.session_state.get("runs")
    if runs:
        rc = st.session_state["run_cfg"]
        st.markdown(f"**Last experiment:** dataset `{rc['dataset']}`, {rc['trials']} trials per study, {len(runs)} studies.")
        labels = {i: f"{MODEL_LABELS[r.model]} · {r.mode} · seed {r.seed}" for i, r in enumerate(runs)}
        pick = st.selectbox("Show the full log of a study", list(labels), format_func=labels.get)
        with st.container(height=380):
            st.code("\n".join(runs[pick].log_lines), language="text")
        allrows = pd.concat([r.df.assign(model=r.model, arm=r.mode, seed=r.seed) for r in runs], ignore_index=True)
        st.download_button("⬇ Download every trial as CSV", allrows.to_csv(index=False), "trials.csv", "text/csv")
        with st.expander("Trial table of the selected study"):
            st.dataframe(runs[pick].df, hide_index=True)
    elif not run_clicked:
        st.info("Choose models in the sidebar and press **Run experiment**.")

runs = st.session_state.get("runs")
rc = st.session_state.get("run_cfg", {})

# ==================================================================== RESULTS
with t_res:
    st.header("Is the constrained search better?")
    if not runs:
        st.info("Run an experiment first.")
    else:
        if rc.get("dataset") != ds_name:
            st.warning(f"These results are for dataset **{rc.get('dataset')}** (sidebar now shows {ds_name}).")
        S = pd.DataFrame([r.summary for r in runs])
        S["model_name"] = S.model.map(MODEL_LABELS)
        agg = S.groupby(["model_name", "mode"]).agg(
            invalid_pct=("invalid_pct", "mean"), valid_trials=("valid_trials", "mean"),
            time_on_invalid_s=("time_on_invalid_s", "mean"), total_s=("total_s", "mean"),
            best_val_acc=("best_val_acc", "mean"), test_acc=("test_acc", "mean"),
            unexpected_failures=("unexpected_failures", "sum")).reset_index()
        base = S[S["mode"] == "baseline"]
        cons = S[S["mode"] == "constrained"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Invalid trials (baseline)", f"{base.invalid_pct.mean():.0f}%")
        m2.metric("Valid trials: baseline → constrained", f"{base.valid_trials.mean():.0f} → {cons.valid_trials.mean():.0f}")
        red = base.time_on_invalid_s.mean() / max(cons.time_on_invalid_s.mean(), 1e-9)
        m3.metric("Time on invalid trials", f"{red:.0f}× less", help="baseline time on failed trials ÷ constrained time on checking+pruning")
        m4.metric("Unexpected failures (constrained)", int(cons.unexpected_failures.sum()),
                  help="Must be 0. A non-zero value means a rule is missing (a 'schema gap').")

        st.caption("'Time on invalid' for the constrained arm includes Optuna's own sampling time for that trial, so it is an upper bound on the checking cost.")
        st.subheader("Summary (mean over seeds)")
        show = agg.copy()
        show["mode"] = show["mode"].map(ARM_LABEL)
        show = show.rename(columns={"model_name": "model", "mode": "arm", "invalid_pct": "invalid %",
                                    "valid_trials": "valid trials", "time_on_invalid_s": "time on invalid (s)",
                                    "total_s": "total time (s)", "best_val_acc": "best val acc",
                                    "test_acc": "test acc", "unexpected_failures": "unexpected fails"})
        st.dataframe(show.round(3), hide_index=True)

        c1, c2 = st.columns(2)
        order = [a for a in MODES if a in S["mode"].unique()]
        with c1:
            st.markdown("**Valid (scored) trials per arm** - higher is better")
            pv = agg.pivot(index="model_name", columns="mode", values="valid_trials")[order]
            st.bar_chart(pv, color=[ARM_COLOR[a] for a in order], stack=False)
        with c2:
            st.markdown("**Seconds spent on invalid trials** - lower is better")
            pt = agg.pivot(index="model_name", columns="mode", values="time_on_invalid_s")[order]
            st.bar_chart(pt, color=[ARM_COLOR[a] for a in order], stack=False)

        st.subheader("Time to match the baseline's best score")
        rows = []
        for m in S.model.unique():
            tb, tc, tk, reached, n = [], [], [], 0, 0
            for sd in S[S.model == m].seed.unique():
                rb = next((r for r in runs if (r.model, r.mode, r.seed) == (m, "baseline", sd)), None)
                rcn = next((r for r in runs if (r.model, r.mode, r.seed) == (m, "constrained", sd)), None)
                rk = next((r for r in runs if (r.model, r.mode, r.seed) == (m, "catch_prune", sd)), None)
                if rb is None or rcn is None or not np.isfinite(rb.summary["best_val_acc"]):
                    continue
                target = rb.summary["best_val_acc"]
                n += 1
                tb.append(time_to_reach(rb.df, target))
                t = time_to_reach(rcn.df, target)
                tc.append(t)
                reached += int(np.isfinite(t))
                if rk is not None:
                    tk.append(time_to_reach(rk.df, target))
            if n:
                rows.append({"model": MODEL_LABELS[m], "baseline (s)": np.nanmean(tb),
                             "catch & prune (s)": np.nanmean(tk) if tk else np.nan,
                             "constrained (s)": np.nanmean(tc) if np.isfinite(tc).any() else np.nan,
                             "constrained reached it": f"{reached}/{n} seeds"})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        st.caption("Target = the best validation accuracy that the baseline ended with. Short runs are noisy - use more seeds.")

        st.subheader("Convergence")
        cm_model = st.selectbox("Model", list(S.model.unique()), format_func=MODEL_LABELS.get, key="conv_model")
        sub = [r for r in runs if r.model == cm_model]
        series_trial = {a: [best_so_far(r.df)[0] for r in sub if r.mode == a] for a in MODES}
        tmax = max(r.df.elapsed_s.max() for r in sub)
        grid = np.linspace(0, tmax, 200)
        series_time = {a: [curve_on_time_grid(r.df, grid) for r in sub if r.mode == a] for a in MODES}
        g1, g2 = st.columns(2)
        f1 = fig_curves(series_trial, np.arange(rc.get("trials", 60)), "trial number", "Best score vs trials used")
        g1.pyplot(f1); plt.close(f1)
        f2 = fig_curves(series_time, grid, "wall-clock seconds", "Best score vs time (the 'time-to-best' view)")
        g2.pyplot(f2); plt.close(f2)
        st.info("**Reading guide.** Left: with the same number of trials, which arm found good scores sooner? "
                "Right: with the same clock time? Catch & prune and constrained usually overlap on the left "
                "(same search path) but constrained moves further left on the right-hand plot because invalid trials cost almost nothing.")

# ====================================================================== MODELS
with t_cm:
    st.header("Model quality and confusion matrices")
    if not runs:
        st.info("Run an experiment first.")
    else:
        S = pd.DataFrame([r.summary for r in runs])
        cmm = st.selectbox("Model", list(S.model.unique()), format_func=MODEL_LABELS.get, key="cm_model")
        seeds = sorted(S[S.model == cmm].seed.unique())
        cms = st.selectbox("Seed", seeds, key="cm_seed")
        cols = st.columns(len([a for a in MODES if a in S["mode"].unique()]))
        for col, arm in zip(cols, [a for a in MODES if a in S["mode"].unique()]):
            r = next((x for x in runs if (x.model, x.mode, x.seed) == (cmm, arm, cms)), None)
            with col:
                st.markdown(f"**{ARM_LABEL[arm]}**")
                if r is None or r.cm is None:
                    st.warning("No valid trial found - nothing to evaluate.")
                    continue
                st.metric("Test accuracy", f"{r.summary['test_acc']:.3f}")
                f = fig_confusion(r.cm, r.class_names, "Held-out test set")
                st.pyplot(f); plt.close(f)
                with st.expander("Best configuration"):
                    st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.best_cfg.items()})
                with st.expander("Precision / recall per class"):
                    st.dataframe(r.report)
        st.subheader("Test accuracy across models (mean over seeds)")
        T = S.assign(model=S.model.map(MODEL_LABELS)).pivot_table(index="model", columns="mode", values="test_acc")
        st.dataframe(T[[a for a in MODES if a in T.columns]].round(3))
        st.info("**How the schema relates to model quality.** The schema never changes a model - it only removes configurations that cannot run. "
                "So test accuracy should be similar across arms; small differences come from the search taking different paths. "
                "What changes is *how much of the budget reaches real configurations and how fast*. "
                "The best model also depends on the dataset: try wine or digits.")

# ==================================================================== VALIDATION
with t_val:
    st.header("Does the schema ever make a mistake?")
    st.caption("For random configurations we compare the schema's verdict with what *really* happens when the pipeline is fitted.")
    v1, v2, v3 = st.columns(3)
    vm = v1.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="val_model")
    vn = v2.slider("Random configurations", 50, 400, 150, 50)
    bug = v3.checkbox("🐛 Inject a buggy rule", help="Makes 'k ≤ output dimension' too strict (k < output dimension), "
                      "like the self-test in your Phase 4 script.")
    if st.button("Run validation"):
        sch = make_schema(vm, ds)
        if bug:
            sch = sch.with_rule_replaced("k_within_output_dim", lambda c: c["k"] < out_dim(c, ds.n_features),
                                         " [BUG: uses < instead of <=]")
        pb = st.progress(0.0)
        df = validate_schema(ds, vm, vn, seed=7, schema=sch, on_progress=lambda i, n: pb.progress(i / n))
        st.session_state["val"] = dict(df=df, model=vm, bug=bug, ds=ds_name)
    V = st.session_state.get("val")
    if V:
        cnt = validity_counts(V["df"])
        st.markdown(f"Result for **{MODEL_LABELS[V['model']]}** on `{V['ds']}`" + ("  *(with injected bug)*" if V["bug"] else ""))
        a, b = st.columns([1, 1])
        with a:
            f = fig_validity(cnt)
            st.pyplot(f); plt.close(f)
        with b:
            st.metric("Over-blocks (valid config lost) - must be 0", cnt["FP"])
            st.metric("Under-blocks (bad config let through)", cnt["FN"])
            n_bad = cnt["TP"] + cnt["FN"]
            st.metric("Recall on invalid configs", f"{cnt['TP'] / n_bad:.1%}" if n_bad else "n/a",
                      help="Of the configs that really fail, how many did the schema catch?")
            n_blk = cnt["TP"] + cnt["FP"]
            st.metric("Precision of blocks", f"{cnt['TP'] / n_blk:.1%}" if n_blk else "n/a",
                      help="Of the configs the schema blocked, how many really fail?")
        if cnt["FP"] == 0 and cnt["FN"] == 0:
            st.success("The schema and scikit-learn agree on every configuration tested.")
        mism = V["df"][V["df"].outcome.str.contains("OVER|UNDER")]
        if len(mism):
            st.subheader("Disagreements")
            st.dataframe(mism[["outcome", "violated", "sklearn_said", "scaler", "reducer", "reducer_n", "k"]], hide_index=True)
        with st.expander("All tested configurations"):
            st.dataframe(V["df"], hide_index=True)
        st.info("**Why this matters.** A rule that is too strict silently *throws away good configurations* (red corner: really works, schema blocks) - "
                "something you would never notice from search results alone. This check is what lets you claim 'pruning never discards a valid configuration'.")
