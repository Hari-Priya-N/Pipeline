import json, glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = "/home/claude/report_eval/out"
FIG = "/home/claude/report_build/figs"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
COL = {"baseline": "#D55E00", "catch_prune": "#E69F00", "constrained": "#0072B2"}
HAT = {"baseline": "//", "catch_prune": "..", "constrained": ""}
LAB = {"baseline": "Baseline", "catch_prune": "Catch-and-prune", "constrained": "Constrained (schema)"}
DS = {"breast_cancer": "BC", "wine": "WN", "digits": "DG"}
MD = {"logreg": "LR", "svm": "SVM", "rf": "RF", "knn": "kNN", "mnb": "MNB"}
MODES = ["baseline", "catch_prune", "constrained"]

s = pd.read_csv(f"{OUT}/summary.csv")
s["combo"] = s.dataset.map(DS) + "-" + s.model.map(MD)
combos = [f"{d}-{m}" for d in DS.values() for m in MD.values() if f"{d}-{m}" in set(s.combo)]
R = {"n_trials": int(s.trials.max()), "seeds": sorted(s.seed.unique().tolist()), "combos": combos}

# per-combo means / sd
cols = ["invalid_pct", "valid_trials", "failed", "pruned", "time_on_invalid_s", "total_s", "best_val_acc", "test_acc", "time_to_target_s"]
g = s.groupby(["combo", "mode"])[cols].agg(["mean", "std"])
R["table"] = {}
for c in combos:
    R["table"][c] = {}
    for m in MODES:
        R["table"][c][m] = {k: [float(g.loc[(c, m), (k, "mean")]), float(g.loc[(c, m), (k, "std")])] for k in cols}

# pooled paired comparisons (over combo x seed pairs)
piv = s.pivot_table(index=["combo", "seed"], columns="mode", values=cols)
def paired(metric, a, b):
    x = (piv[(metric, a)] - piv[(metric, b)]).dropna().values
    rng = np.random.default_rng(0)
    bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return {"n": int(len(x)), "mean": float(x.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "median": float(np.median(x)), "pos": int((x > 1e-12).sum()), "neg": int((x < -1e-12).sum()), "zero": int((np.abs(x) <= 1e-12).sum())}
P = {}
P["valid_con_vs_base"] = paired("valid_trials", "constrained", "baseline")
P["valid_con_vs_catch"] = paired("valid_trials", "constrained", "catch_prune")
P["valid_catch_vs_base"] = paired("valid_trials", "catch_prune", "baseline")
P["tinv_catch_vs_con"] = paired("time_on_invalid_s", "catch_prune", "constrained")
P["tinv_base_vs_con"] = paired("time_on_invalid_s", "baseline", "constrained")
P["best_con_vs_base"] = paired("best_val_acc", "constrained", "baseline")
P["test_con_vs_base"] = paired("test_acc", "constrained", "baseline")
P["total_con_vs_base"] = paired("total_s", "constrained", "baseline")
P["total_con_vs_catch"] = paired("total_s", "constrained", "catch_prune")
R["paired"] = P
R["pooled"] = {m: {k: float(s[s["mode"] == m][k].mean()) for k in cols} for m in MODES}
R["pooled_sum"] = {m: {k: float(s[s["mode"] == m][k].sum()) for k in ["failed", "pruned", "valid_trials", "time_on_invalid_s", "total_s", "unexpected_failures"]} for m in MODES}
R["unexpected_total"] = int(s[s["mode"] == "constrained"].unexpected_failures.sum())
# same search path check: valid/pruned counts equal between catch_prune and constrained
cp = s[s["mode"] == "catch_prune"].set_index(["combo", "seed"]); co = s[s["mode"] == "constrained"].set_index(["combo", "seed"])
R["same_counts"] = int(((cp.valid_trials == co.valid_trials) & (cp.pruned == co.pruned)).sum()); R["n_pairs"] = int(len(cp))
# trial-level state identity
same_path = 0; tot = 0; dur = {m: [] for m in MODES}
for f in glob.glob(f"{OUT}/trials_*_catch_prune_s*.csv"):
    a = pd.read_csv(f); b = pd.read_csv(f.replace("catch_prune", "constrained"))
    tot += 1; same_path += int((a.state.values == b.state.values).all())
R["same_state_runs"] = same_path; R["state_runs"] = tot
for m in MODES:
    for f in glob.glob(f"{OUT}/trials_*_{m}_s*.csv"):
        a = pd.read_csv(f); dur[m].append(a[a.state.isin(["FAIL", "PRUNED"])].duration_s.values)
R["invalid_trial_ms"] = {m: {"mean": float(np.concatenate(dur[m]).mean() * 1000), "median": float(np.median(np.concatenate(dur[m])) * 1000), "n": int(len(np.concatenate(dur[m])))} for m in MODES}
# time-to-target reach
tt = s.pivot_table(index=["combo", "seed"], columns="mode", values="time_to_target_s")
R["tt_reached"] = {m: int(tt[m].notna().sum()) for m in MODES}; R["tt_n"] = int(len(tt))
both = tt.dropna()
R["tt_both"] = {"n": int(len(both)), "base_mean": float(both.baseline.mean()), "catch_mean": float(both.catch_prune.mean()), "con_mean": float(both.constrained.mean()),
                "con_faster_than_base": int((both.constrained < both.baseline - 1e-9).sum()), "con_slower_than_base": int((both.constrained > both.baseline + 1e-9).sum())}
# per-dataset invalid share
R["invalid_by_dataset"] = {d: {m: float(s[(s.dataset == d) & (s["mode"] == m)].invalid_pct.mean()) for m in MODES} for d in DS}
R["valid_by_dataset"] = {d: {m: float(s[(s.dataset == d) & (s["mode"] == m)].valid_trials.mean()) for m in MODES} for d in DS}

# validation + overhead
if os.path.exists(f"{OUT}/validation.csv"):
    v = pd.read_csv(f"{OUT}/validation.csv")
    R["validation"] = v.to_dict("records")
    R["validation_tot"] = {k: int(v[k].sum()) for k in ["TP", "TN", "FP", "FN", "n"]}
if os.path.exists(f"{OUT}/overhead.csv"):
    o = pd.read_csv(f"{OUT}/overhead.csv")
    R["overhead"] = {"mean_us": float(o.us_per_check.mean()), "max_us": float(o.us_per_check.max()), "min_us": float(o.us_per_check.min()), "rows": o.to_dict("records")}

# ---------------------------------------------------------------- figures
def grouped(metric, ylabel, fname, log=False, title=None, w=7.2, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h), dpi=300)
    x = np.arange(len(combos)); bw = 0.27
    for i, m in enumerate(MODES):
        mean = [R["table"][c][m][metric][0] for c in combos]; sd = [R["table"][c][m][metric][1] for c in combos]
        ax.bar(x + (i - 1) * bw, mean, bw, yerr=sd, color=COL[m], hatch=HAT[m], edgecolor="black", linewidth=0.4, label=LAB[m], error_kw={"elinewidth": 0.6, "capsize": 1.5})
    ax.set_xticks(x); ax.set_xticklabels(combos, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    if log: ax.set_yscale("log")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout(); fig.savefig(f"{FIG}/{fname}", dpi=300); plt.close(fig)
grouped("valid_trials", f"Scored (valid) trials of {R['n_trials']}", "fig_valid_trials.png")
grouped("time_on_invalid_s", "Time spent on invalid trials (s, log scale)", "fig_time_invalid.png", log=True)
grouped("invalid_pct", "Invalid trials (% of budget)", "fig_invalid_pct.png")

# best validation accuracy difference vs baseline
fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=300)
x = np.arange(len(combos))
for m, off in (("catch_prune", -0.12), ("constrained", 0.12)):
    d = [R["table"][c][m]["best_val_acc"][0] - R["table"][c]["baseline"]["best_val_acc"][0] for c in combos]
    ax.scatter(x + off, d, color=COL[m], edgecolor="black", linewidth=0.4, s=26, label=LAB[m], zorder=3)
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x); ax.set_xticklabels(combos, rotation=45, ha="right"); ax.set_ylabel("Best validation accuracy\nminus baseline (mean of 5 seeds)")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15)); fig.tight_layout(); fig.savefig(f"{FIG}/fig_best_acc.png", dpi=300); plt.close(fig)

# validity confusion matrices (aggregate and per combo)
if "validation" in R:
    tot = R["validation_tot"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), dpi=300, gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axs[0]; M = np.array([[tot["TP"], tot["FN"]], [tot["FP"], tot["TN"]]])
    ax.imshow(np.array([[1, 0], [0, 1]]), cmap="Blues", vmin=0, vmax=1.6)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Really fails", "Really works"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Schema blocks", "Schema allows"])
    ax.set_title(f"All 15 pipelines pooled (n = {tot['n']:,})", fontsize=9)
    ax = axs[1]; v = pd.DataFrame(R["validation"]); v["combo"] = v.dataset.map(DS) + "-" + v.model.map(MD)
    xx = np.arange(len(v)); ax.bar(xx - 0.2, v.TP, 0.4, color="#0072B2", label="Blocked and really fails (TP)", edgecolor="black", linewidth=0.3)
    ax.bar(xx + 0.2, v.TN, 0.4, color="#56B4E9", label="Allowed and really works (TN)", edgecolor="black", linewidth=0.3)
    ax.set_xticks(xx); ax.set_xticklabels(v.combo, rotation=60, ha="right", fontsize=7); ax.set_ylabel("Random configurations")
    ax.set_title("Agreement per pipeline (FP = FN = 0 everywhere)" if tot["FP"] == 0 and tot["FN"] == 0 else "Agreement per pipeline", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper right"); fig.tight_layout(); fig.savefig(f"{FIG}/fig_validity.png", dpi=300); plt.close(fig)

# scored trials over time, mean over seeds, 3 chosen combos
def curve(ax, ds, md):
    grid = None
    for m in MODES:
        runs = []
        for f in glob.glob(f"{OUT}/trials_{ds}_{md}_{m}_s*.csv"):
            a = pd.read_csv(f); runs.append(a)
        tmax = min(r.elapsed_s.max() for r in runs)
        grid = np.linspace(0, tmax, 80) if grid is None else grid
    for m in MODES:
        ys = []
        for f in sorted(glob.glob(f"{OUT}/trials_{ds}_{md}_{m}_s*.csv")):
            a = pd.read_csv(f); t = a.elapsed_s.values; ok = (a.state == "COMPLETE").cumsum().values
            ys.append(np.interp(grid, t, ok, left=0))
        ax.plot(grid, np.mean(ys, axis=0), color=COL[m], linewidth=1.6, label=LAB[m], linestyle="-" if m != "catch_prune" else "--")
    ax.set_title(f"{DS[ds]}-{MD[md]}", fontsize=9); ax.set_xlabel("Elapsed time (s)")
sel = [("breast_cancer", "mnb"), ("wine", "rf"), ("digits", "knn")]
sel = [x for x in sel if glob.glob(f"{OUT}/trials_{x[0]}_{x[1]}_constrained_s*.csv")]
if sel:
    fig, axs = plt.subplots(1, len(sel), figsize=(7.2, 2.7), dpi=300)
    axs = np.atleast_1d(axs)
    for ax, (d_, m_) in zip(axs, sel): curve(ax, d_, m_)
    axs[0].set_ylabel("Scored trials so far (mean of 5 seeds)"); axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_curves.png", dpi=300); plt.close(fig)

json.dump(R, open("/home/claude/report_build/results.json", "w"), indent=1)
print("ok", len(combos), "combos")
