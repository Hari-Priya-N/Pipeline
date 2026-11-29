"""Report evidence runner: 3 arms x 5 models x 3 datasets x 5 seeds, plus validation and overhead timing."""
import sys, time, json, itertools
sys.path.insert(0, "/home/claude/constraint_aware_hpo")
import numpy as np, pandas as pd
from chpo.space import load_data, make_schema, MODEL_LABELS as MODELS, DATASETS, suggest
from chpo.engine import run_study, MODES, validate_schema, validity_counts, time_to_reach
import optuna

OUT = "/home/claude/report_eval/out"
N_TRIALS, SEEDS = 100, [1, 2, 3, 4, 5]
import os
rows, curves = [], []
if os.path.exists(f"{OUT}/summary.csv"):
    _old = pd.read_csv(f"{OUT}/summary.csv")
    rows = _old.to_dict("records")
    DONE = {(r["dataset"], r["model"], int(r["seed"])) for r in rows}
    DONE = {k for k in DONE if sum(1 for r in rows if (r["dataset"], r["model"], int(r["seed"])) == k) == 3}
    rows = [r for r in rows if (r["dataset"], r["model"], int(r["seed"])) in DONE]
else:
    DONE = set()
t_all = time.perf_counter()
for dsn in DATASETS:
    ds = load_data(dsn)
    for model in MODELS:
        schema = make_schema(model, ds)
        for seed in SEEDS:
            if (dsn, model, seed) in DONE:
                continue
            res = {}
            for mode in MODES:
                r = run_study(ds, model, mode, N_TRIALS, seed, schema=schema)
                res[mode] = r
                s = dict(r.summary); s["dataset"] = dsn
                rows.append(s)
                r.df.assign(dataset=dsn, model=model, mode=mode, seed=seed).to_csv(
                    f"{OUT}/trials_{dsn}_{model}_{mode}_s{seed}.csv", index=False)
            tgt = res["baseline"].summary["best_val_acc"]
            for mode in MODES:
                tt = time_to_reach(res[mode].df, tgt) if tgt == tgt else float("nan")
                for s in rows[-3:]:
                    if s["mode"] == mode and s["dataset"] == dsn and s["model"] == model and s["seed"] == seed:
                        s["time_to_target_s"] = tt
            pd.DataFrame(rows).to_csv(f"{OUT}/summary.csv", index=False)
            print(f"{time.perf_counter()-t_all:7.0f}s done {dsn} {model} seed{seed}", flush=True)
print("STUDIES DONE", flush=True)

# validation: schema vs real fit
vrows = pd.read_csv(f"{OUT}/validation.csv").to_dict("records") if os.path.exists(f"{OUT}/validation.csv") else []
VDONE = {(r["dataset"], r["model"]) for r in vrows}
for dsn in DATASETS:
    ds = load_data(dsn)
    for model in MODELS:
        if (dsn, model) in VDONE:
            continue
        v = validate_schema(ds, model, 300, seed=7)
        c = validity_counts(v); c.update(dataset=dsn, model=model, n=len(v), n_rules=len(make_schema(model, ds)))
        vrows.append(c)
        v.to_csv(f"{OUT}/validation_{dsn}_{model}.csv", index=False)
        pd.DataFrame(vrows).to_csv(f"{OUT}/validation.csv", index=False)
        print(f"{time.perf_counter()-t_all:7.0f}s validated {dsn} {model} {c}", flush=True)

# overhead of the schema check itself (per call)
orows = []
for dsn in DATASETS:
    ds = load_data(dsn)
    for model in MODELS:
        schema = make_schema(model, ds)
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=11))
        cfgs = [suggest(study.ask(), model, ds) for _ in range(2000)]
        t0 = time.perf_counter()
        for c in cfgs: schema.is_valid(c)
        dt = (time.perf_counter() - t0) / len(cfgs)
        orows.append({"dataset": dsn, "model": model, "n_rules": len(schema), "us_per_check": dt * 1e6})
pd.DataFrame(orows).to_csv(f"{OUT}/overhead.csv", index=False)
print("ALL DONE", f"{time.perf_counter()-t_all:.0f}s", flush=True)
