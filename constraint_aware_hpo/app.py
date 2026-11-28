"""
Compatible Pipelines - Streamlit app: the pipeline, the rules, and the results.

Run with:   streamlit run app.py
"""
import html
import re
import time
import warnings
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from chpo.engine import (MODES, curve_on_time_grid, run_study, scored_on_time_grid, time_to_reach,
                         validate_schema, validity_counts)
from chpo.space import DATASETS, MODEL_LABELS, load_data, make_schema
from chpo.viz import LABELS, fig_bars, fig_confusion, fig_curves, fig_validity

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Compatible Pipelines", page_icon="🌿", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--paper:#F6F1E7;--paper2:#ECE4D3;--ink:#1F2A24;--muted:#6B7068;--forest:#1F5C45;--brick:#B24A2E;--amber:#D69A2D;--rule:#DDD4C0;}
html,body,[class*="css"],.stApp{font-family:'IBM Plex Sans',sans-serif;color:var(--ink);}
.stApp{background:var(--paper);}
[data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stToolbar"],[data-testid="stDecoration"],footer{display:none!important;}
header[data-testid="stHeader"]{background:transparent;height:0;}
.block-container{max-width:1120px;padding-top:1.2rem;padding-bottom:5rem;}
.hero{background:var(--forest);color:var(--paper);border-radius:4px;padding:44px 48px 40px;margin-bottom:28px;position:relative;overflow:hidden;}
.hero:after{content:"";position:absolute;right:-70px;top:-70px;width:260px;height:260px;border:2px solid rgba(246,241,231,.25);border-radius:50%;}
.hero:before{content:"";position:absolute;right:30px;top:60px;width:90px;height:90px;background:var(--amber);border-radius:50%;opacity:.95;}
.eyebrow{font-family:'IBM Plex Mono',monospace;font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#BFD6C8;margin-bottom:14px;}
.hero h1{font-family:'Fraunces',serif;font-weight:700;font-size:46px;line-height:1.05;margin:0 0 14px;color:var(--paper);letter-spacing:-.01em;}
.hero p{font-size:16px;color:#DCE8DF;max-width:560px;margin:0;}
.sec{display:flex;align-items:baseline;gap:14px;border-bottom:2px solid var(--ink);padding-bottom:6px;margin:46px 0 18px;}
.sec span{font-family:'IBM Plex Mono',monospace;font-size:13px;color:var(--brick);font-weight:500;}
.sec h2{font-family:'Fraunces',serif;font-weight:700;font-size:28px;margin:0;padding:0;color:var(--ink);}
.sub{font-family:'Fraunces',serif;font-weight:500;font-size:19px;margin:30px 0 8px;color:var(--ink);}
.note{font-size:13px;color:var(--muted);margin:2px 0 10px;}
.flow{display:flex;align-items:stretch;gap:0;margin:6px 0 0;}
.step{flex:1;background:#FBF8F1;border:1.5px solid var(--ink);padding:16px 16px 14px;min-width:0;}
.step .n{font-family:'IBM Plex Mono',monospace;font-size:11px;color:var(--brick);}
.step h4{font-family:'Fraunces',serif;font-size:19px;margin:2px 0 10px;color:var(--ink);}
.chip{display:inline-block;font-family:'IBM Plex Mono',monospace;font-size:11.5px;background:var(--paper2);padding:2px 8px;margin:0 4px 5px 0;border-radius:2px;color:var(--ink);}
.arrow{width:34px;display:flex;align-items:center;justify-content:center;font-size:22px;color:var(--ink);}
.gate{background:var(--ink);color:var(--paper);padding:13px 18px;margin-top:10px;font-size:14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;}
.gate b{font-family:'Fraunces',serif;font-size:16px;color:var(--amber);}
.rules{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:14px;}
.rule{background:#FBF8F1;border-left:4px solid var(--forest);padding:10px 14px;}
.rule.silent{border-left-color:var(--amber);}
.rname{font-family:'IBM Plex Mono',monospace;font-size:12.5px;font-weight:500;color:var(--forest);}
.rdesc{font-size:13.5px;margin:3px 0 6px;line-height:1.4;}
.tag{display:inline-block;font-size:11px;background:var(--paper2);color:var(--muted);padding:1px 7px;margin-right:5px;border-radius:2px;}
.arms{display:flex;gap:10px;margin-top:14px;}
.arm{flex:1;padding:10px 14px;background:#FBF8F1;font-size:13.5px;border-top:4px solid var(--rule);}
.arm b{display:block;font-family:'Fraunces',serif;font-size:15.5px;margin-bottom:2px;}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:6px 0 4px;}
.kpi{background:#FBF8F1;border-top:4px solid var(--forest);padding:14px 16px;}
.kv{font-family:'Fraunces',serif;font-size:34px;font-weight:700;line-height:1.05;color:var(--ink);}
.kl{font-size:13px;margin-top:6px;line-height:1.35;}
.ks{font-size:11.5px;color:var(--muted);margin-top:4px;}
.term{background:#161C18;color:#CFE0D4;font-family:'IBM Plex Mono',monospace;font-size:12px;line-height:1.55;padding:14px 18px;border-radius:3px;overflow-x:auto;white-space:pre;margin:0;}
.term .ok{color:#8FD0A8}.term .pr{color:#E8B94E}.term .bad{color:#EE8A72}.term .hd{color:#7C8F83}
.stButton>button[kind="primary"]{background:var(--brick);border:none;color:#fff;border-radius:2px;font-weight:600;letter-spacing:.02em;}
.stButton>button[kind="primary"]:hover{background:#963C22;color:#fff;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:3px;}
@media (max-width:900px){.flow{flex-direction:column}.arrow{width:auto;height:26px;transform:rotate(90deg)}.rules,.kpis,.arms{grid-template-columns:1fr;flex-direction:column}}
</style>
""", unsafe_allow_html=True)


def section(num, title):
    st.markdown(f'<div class="sec"><span>{num}</span><h2>{title}</h2></div>', unsafe_allow_html=True)


def sub(title):
    st.markdown(f'<div class="sub">{title}</div>', unsafe_allow_html=True)


def term_html(lines):
    out = []
    for ln in lines:
        e = html.escape(ln)
        e = re.sub(r"\b(OK)\b", r'<span class="ok">\1</span>', e, count=1)
        e = re.sub(r"\b(PRUNED)\b", r'<span class="pr">\1</span>', e, count=1)
        e = re.sub(r"\b(CAUGHT|FAILED|SCHEMA GAP!)", r'<span class="bad">\1</span>', e, count=1)
        if e.startswith("---"):
            e = f'<span class="hd">{e}</span>'
        out.append(e)
    return '<div class="term">' + "\n".join(out) + "</div>"


@st.cache_resource
def get_data(name):
    return load_data(name)


# ------------------------------------------------------------------ header + controls
st.markdown("""<div class="hero"><div class="eyebrow">Capstone · KLCAP-2026-00397</div>
<h1>Constraint-aware<br>hyperparameter search</h1>
<p>Invalid combinations of pipeline settings are rejected by a rule list <i>before</i> a trial fits any model.</p></div>""",
            unsafe_allow_html=True)

with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns([1.15, 2.6, 1.15, 1.0, 1.0], vertical_alignment="bottom")
    ds_name = c1.selectbox("Dataset", DATASETS)
    models = c2.multiselect("Models", list(MODEL_LABELS), default=["logreg", "knn", "mnb"], format_func=MODEL_LABELS.get)
    n_trials = c3.select_slider("Trials per study", options=[30, 60, 100, 150, 200], value=60)
    n_seeds = c4.select_slider("Seeds", options=[1, 2, 3, 4, 5], value=3)
    run_clicked = c5.button("Run experiment", type="primary", disabled=not models, use_container_width=True)

ds = get_data(ds_name)

# ------------------------------------------------------------------ 1. pipeline
section("01", "The pipeline")
st.markdown(
    f'<div class="note">{ds_name}: {ds.n_features} features, {ds.n_classes} classes, '
    f'{ds.n_fit} rows used for fitting inside the search.</div>', unsafe_allow_html=True)

chips = lambda items: "".join(f'<span class="chip">{html.escape(i)}</span>' for i in items)  # noqa: E731
shown_models = models or list(MODEL_LABELS)[:1]
st.markdown(f"""<div class="flow">
<div class="step"><div class="n">STEP 1</div><h4>Scaler</h4>{chips(["standard", "minmax"])}</div><div class="arrow">→</div>
<div class="step"><div class="n">STEP 2</div><h4>Reducer</h4>{chips(["none", "PCA", "NMF"])}{chips(["n_components"])}</div><div class="arrow">→</div>
<div class="step"><div class="n">STEP 3</div><h4>SelectKBest</h4>{chips(["k"])}</div><div class="arrow">→</div>
<div class="step"><div class="n">STEP 4</div><h4>Model</h4>{chips([MODEL_LABELS[m] for m in shown_models])}</div>
</div>""", unsafe_allow_html=True)

schemas = {m: make_schema(m, ds) for m in shown_models}
counts_txt = " · ".join(f"{MODEL_LABELS[m]} <b>{len(s)}</b>" for m, s in schemas.items())
st.markdown(f"""<div class="gate"><b>Compatibility checker</b>
<span>reads the rule list before every trial. A violated rule means TrialPruned and nothing is fitted.</span>
<span style="opacity:.75">rules per model: {counts_txt}</span></div>""", unsafe_allow_html=True)

seen = {}
for m, s in schemas.items():
    for r in s.constraints:
        seen.setdefault(r.name, [r, []])[1].append(MODEL_LABELS[m])
cards = []
for name, (r, who) in seen.items():
    shared = len(who) == len(schemas)
    cards.append(
        f'<div class="rule {"silent" if r.failure_mode == "silent" else ""}"><div class="rname">{name}</div>'
        f'<div class="rdesc">{html.escape(r.description)}</div>'
        f'<span class="tag">{r.kind}</span>'
        f'<span class="tag">{"sklearn only warns" if r.failure_mode == "silent" else "sklearn crashes"}</span>'
        f'<span class="tag">{"all models" if shared and len(schemas) > 1 else ", ".join(who)}</span></div>')
st.markdown('<div class="rules">' + "".join(cards) + "</div>", unsafe_allow_html=True)

st.markdown("""<div class="arms">
<div class="arm" style="border-top-color:#B24A2E"><b>Baseline</b>every config is fitted; invalid ones crash and become failed trials</div>
<div class="arm" style="border-top-color:#D69A2D"><b>Catch &amp; prune</b>every config is fitted; errors are caught afterwards and the trial is pruned</div>
<div class="arm" style="border-top-color:#1F5C45"><b>Constrained</b>rules are checked first; invalid configs are never fitted</div>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ 2. run
section("02", "Run")


def execute():
    prog = st.progress(0.0)
    status = st.empty()
    box = st.empty()
    buf = deque(maxlen=14)
    last = [0.0]

    def on_log(line):
        buf.append(line)
        if line.startswith("---") or time.time() - last[0] > 0.06:
            box.markdown(term_html(buf), unsafe_allow_html=True)
            last[0] = time.time()

    total = len(models) * n_seeds * len(MODES) + len(models)
    done, runs, val = 0, [], {}
    for m in models:
        schema = make_schema(m, ds)
        for seed in range(n_seeds):
            for arm in MODES:
                status.markdown(f'<div class="note">{MODEL_LABELS[m]} · {LABELS[arm]} · seed {seed}</div>', unsafe_allow_html=True)
                runs.append(run_study(ds, m, arm, n_trials, seed, schema, on_log))
                done += 1
                prog.progress(done / total)
    for m in models:
        status.markdown(f'<div class="note">Checking the {MODEL_LABELS[m]} rules against real fits</div>', unsafe_allow_html=True)
        val[m] = validity_counts(validate_schema(ds, m, 100, seed=7))
        done += 1
        prog.progress(done / total)
    box.markdown(term_html(buf), unsafe_allow_html=True)
    status.empty()
    prog.empty()
    return runs, val


if run_clicked:
    runs, val = execute()
    st.session_state.update(runs=runs, val=val, run_cfg=dict(dataset=ds_name, trials=n_trials, seeds=n_seeds))
runs = st.session_state.get("runs")
val = st.session_state.get("val", {})
rc = st.session_state.get("run_cfg", {})

if runs:
    with st.expander("Trial log of any study"):
        lab = {i: f"{MODEL_LABELS[r.model]} · {LABELS[r.mode]} · seed {r.seed}" for i, r in enumerate(runs)}
        pick = st.selectbox("Study", list(lab), format_func=lab.get, label_visibility="collapsed")
        with st.container(height=360):
            st.markdown(term_html(runs[pick].log_lines), unsafe_allow_html=True)
        allrows = pd.concat([r.df.assign(model=r.model, arm=r.mode, seed=r.seed) for r in runs], ignore_index=True)
        st.download_button("Download all trials (CSV)", allrows.to_csv(index=False), "trials.csv", "text/csv")
else:
    st.markdown('<div class="note">Choose models above and press <b>Run experiment</b>.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. results
if runs:
    section("03", "Results")
    if rc.get("dataset") != ds_name:
        st.warning(f"These results are for **{rc.get('dataset')}**; the selector now shows {ds_name}.")
    S = pd.DataFrame([r.summary for r in runs])
    S["model_name"] = S.model.map(MODEL_LABELS)
    base, catch, cons = (S[S["mode"] == a] for a in MODES)

    red_b = base.time_on_invalid_s.mean() / max(cons.time_on_invalid_s.mean(), 1e-9)
    red_c = catch.time_on_invalid_s.mean() / max(cons.time_on_invalid_s.mean(), 1e-9)
    over = sum(c["FP"] for c in val.values())
    under = sum(c["FN"] for c in val.values())
    n_val = sum(sum(c.values()) for c in val.values())
    st.markdown(f"""<div class="kpis">
<div class="kpi"><div class="kv">{base.invalid_pct.mean():.0f}%</div><div class="kl">of trials invalid under plain Optuna</div></div>
<div class="kpi"><div class="kv">{base.valid_trials.mean():.0f} → {cons.valid_trials.mean():.0f}</div><div class="kl">scored trials per study, baseline to constrained</div><div class="ks">catch &amp; prune: {catch.valid_trials.mean():.0f}</div></div>
<div class="kpi"><div class="kv">{red_b:.0f}×</div><div class="kl">less time spent on invalid trials</div><div class="ks">vs catch &amp; prune: {red_c:.0f}×</div></div>
<div class="kpi"><div class="kv">{int(cons.unexpected_failures.sum())}</div><div class="kl">unexpected failures with the schema</div><div class="ks">{len(cons)} studies</div></div>
<div class="kpi"><div class="kv">{over} / {under}</div><div class="kl">valid configs blocked / bad configs let through</div><div class="ks">{n_val} random configs checked</div></div>
</div>""", unsafe_allow_html=True)

    # ---- efficiency
    sub("Efficiency")
    agg = S.groupby(["model_name", "mode"]).agg(
        invalid_pct=("invalid_pct", "mean"), valid_trials=("valid_trials", "mean"),
        time_on_invalid_s=("time_on_invalid_s", "mean"), total_s=("total_s", "mean"),
        best_val_acc=("best_val_acc", "mean"), test_acc=("test_acc", "mean")).reset_index()
    cats = [MODEL_LABELS[m] for m in S.model.unique()]
    g1, g2 = st.columns(2)
    f = fig_bars(cats, {a: [agg[(agg.model_name == c) & (agg["mode"] == a)].valid_trials.iloc[0] for c in cats] for a in MODES},
                 "Scored trials per study", "trials")
    g1.pyplot(f); plt.close(f)
    f = fig_bars(cats, {a: [agg[(agg.model_name == c) & (agg["mode"] == a)].time_on_invalid_s.iloc[0] for c in cats] for a in MODES},
                 "Seconds spent on invalid trials", "seconds")
    g2.pyplot(f); plt.close(f)
    show = agg.assign(mode=agg["mode"].map(LABELS)).rename(columns={
        "model_name": "Model", "mode": "Arm", "invalid_pct": "Invalid %", "valid_trials": "Scored trials",
        "time_on_invalid_s": "Time on invalid (s)", "total_s": "Total time (s)",
        "best_val_acc": "Best val. acc.", "test_acc": "Test acc."})
    st.dataframe(show.round(3), hide_index=True)
    st.markdown('<div class="note">Means over seeds. For the constrained arm, time on invalid trials includes '
                "Optuna's own sampling time, so it overstates the checking cost.</div>", unsafe_allow_html=True)

    # ---- time to target
    sub("Time to match the baseline's best score")
    rows = []
    for m in S.model.unique():
        tb, tk, tc, hit, n = [], [], [], 0, 0
        for sd in S[S.model == m].seed.unique():
            get = lambda arm: next((r for r in runs if (r.model, r.mode, r.seed) == (m, arm, sd)), None)  # noqa: E731
            rb, rk, rcn = get("baseline"), get("catch_prune"), get("constrained")
            if rb is None or rcn is None or not np.isfinite(rb.summary["best_val_acc"]):
                continue
            tgt = rb.summary["best_val_acc"]
            n += 1
            tb.append(time_to_reach(rb.df, tgt))
            tk.append(time_to_reach(rk.df, tgt) if rk else np.nan)
            t = time_to_reach(rcn.df, tgt)
            tc.append(t)
            hit += int(np.isfinite(t))
        if n:
            rows.append({"Model": MODEL_LABELS[m], "Baseline (s)": np.nanmean(tb),
                         "Catch & prune (s)": np.nanmean(tk) if np.isfinite(tk).any() else np.nan,
                         "Constrained (s)": np.nanmean(tc) if np.isfinite(tc).any() else np.nan,
                         "Constrained reached it": f"{hit} of {n} seeds"})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)

    # ---- per-model detail
    sub("Model detail")
    mm = st.radio("Model", list(S.model.unique()), format_func=MODEL_LABELS.get, horizontal=True,
                  label_visibility="collapsed")
    sub_runs = [r for r in runs if r.model == mm]
    grid = np.linspace(0, max(r.df.elapsed_s.max() for r in sub_runs), 200)
    s_time = {a: [curve_on_time_grid(r.df, grid) for r in sub_runs if r.mode == a] for a in MODES}
    s_cnt = {a: [scored_on_time_grid(r.df, grid) for r in sub_runs if r.mode == a] for a in MODES}
    g1, g2 = st.columns(2)
    f = fig_curves(s_cnt, grid, "wall-clock seconds", "Scored trials so far", ylabel="trials with a score", accuracy=False)
    g1.pyplot(f); plt.close(f)
    f = fig_curves(s_time, grid, "wall-clock seconds", "Best validation accuracy so far")
    g2.pyplot(f); plt.close(f)

    st.markdown(f'<div class="note">Confusion matrices of the best pipeline each arm found, on the held-out test set (seed 0).</div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    for col, arm in zip(cols, MODES):
        r = next((x for x in sub_runs if x.mode == arm and x.seed == 0), None)
        with col:
            if r is None or r.cm is None:
                st.warning(f"{LABELS[arm]}: no scored trial")
                continue
            st.markdown(f"**{LABELS[arm]}** &nbsp;·&nbsp; test accuracy {r.summary['test_acc']:.3f}")
            f = fig_confusion(r.cm, r.class_names, "")
            st.pyplot(f); plt.close(f)
            with st.expander("Best configuration"):
                st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.best_cfg.items()})

    # ---- schema check
    sub("Schema against real fits")
    st.markdown('<div class="note">For 100 random configurations per model, the schema\'s verdict compared with what happens when the '
                "pipeline is actually fitted. The two outlined cells are mistakes.</div>", unsafe_allow_html=True)
    vcols = st.columns(max(len(val), 1))
    for col, (m, cnt) in zip(vcols, val.items()):
        f = fig_validity(cnt, MODEL_LABELS[m])
        col.pyplot(f); plt.close(f)
