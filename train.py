"""Tune and fit the baselines and models on training weeks only. Validation is never read here.

Saves models and settings under data/models/.
"""
import json
import time

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier, XGBRegressor

import baselines as B
from features import FEATURES
from trips import CFG, ROOT

M = CFG["models"]
OUT = ROOT / "data/models"
INPUTS = FEATURES + ["speed_estimate"]
KINDS = {"random_forest": "Random Forest", "xgboost": "XGBoost"}


def load(which):
    """Points of one set with a known outcome."""
    if which not in ("train", "validate"):
        raise ValueError("test weeks stay closed")
    d = duckdb.execute("select * from read_parquet(?) where set = ? and enters_48h is not null order by trip_id, time",
                       [(ROOT / "data/points.parquet").as_posix(), which]).df()
    return d


def inputs(d):
    """Model inputs: the past-only features plus hours at the current speed (slow ships counted at the stopped limit)."""
    slowest = CFG["points"]["stopped_knots"]
    return d.assign(speed_estimate=d.distance_km / B.KNOT / d.speed.clip(lower=slowest))[INPUTS].astype("float32")


def make(kind, task, params):
    if kind == "random_forest":
        cls = RandomForestRegressor if task == "time" else RandomForestClassifier
        return cls(**params, random_state=M["seed"], n_jobs=M["threads"])
    common = dict(params, random_state=M["seed"], n_jobs=M["threads"], tree_method="hist")
    return XGBRegressor(objective="reg:absoluteerror", **common) if task == "time" else XGBClassifier(**common)


def fit(kind, task, params, d):
    w = B.trip_weights(d)
    y = d.hours_to_entry if task == "time" else d.enters_48h.astype(int)
    return make(kind, task, params).fit(inputs(d), y.to_numpy(), sample_weight=w / w.mean())


def predict(model, task, d):
    x = inputs(d)
    return np.clip(model.predict(x), 0, CFG["points"]["horizon_hours"]) if task == "time" else model.predict_proba(x)[:, 1]


def folds(d):
    """Cross-validation folds with every ship in exactly one fold."""
    return list(GroupKFold(M["folds"], shuffle=True, random_state=M["seed"]).split(d, groups=d.mmsi))


def out_of_fold(d, run):
    """Predictions for each point from a fit that never saw its ship. run(train_part, held_out) -> predictions."""
    p = np.full(len(d), np.nan)
    for a, b in folds(d):
        p[b] = run(d.iloc[a], d.iloc[b])
    return p


def draw_settings(kind):
    r = np.random.default_rng(M["seed"])
    space, seen = M[kind], []
    while len(seen) < M["settings"]:
        s = {k: v[r.integers(len(v))] for k, v in space.items()}
        if s not in seen:
            seen.append(s)
    return seen


def best_threshold(p, truth, w):
    """Probability cut-off with the highest F1."""
    cuts = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    return float(max(cuts, key=lambda c: B.f1(*B.precision_recall(p >= c, truth, w))))


def mae(p, d):
    return float(np.average(np.abs(p - d.hours_to_entry), weights=B.trip_weights(d)))


def choose_switch(d):
    """Switch distance with the lowest cross-validated error."""
    tried = {km: mae(out_of_fold(d, lambda a, b: B.switched(b, B.band_medians(a, CFG), km, CFG)), d)
             for km in CFG["baseline"]["switch_km"]}
    return min(tried, key=tried.get), tried


def tune(kind, task, d):
    """Random search. Time: lowest MAE. Arrival: highest PR-AUC, then the threshold with the best F1."""
    w, best, log = B.trip_weights(d), None, []
    truth = (d.enters_48h == 1).to_numpy()
    for s in draw_settings(kind):
        p = out_of_fold(d, lambda a, b: predict(fit(kind, task, s, a), task, b))
        score = -mae(p, d) if task == "time" else average_precision_score(truth, p, sample_weight=w)
        log.append(dict(s, score=float(score)))
        if best is None or score > best[0]:
            best = (score, s, p)
    score, s, p = best
    out = dict(settings=s, cv_score=float(abs(score)), search=log)
    if task == "arrival":
        out["threshold"] = best_threshold(p, truth, w)
        a, b = B.precision_recall(p >= out["threshold"], truth, w)
        out["cv"] = dict(precision=float(a), recall=float(b), F1=float(B.f1(a, b)), PR_AUC=float(score))
    else:
        out["cv"] = {k: float(v) for k, v in B.scores(p, d).items()}
    return out


def save_settings(saved, path):
    path.write_text(json.dumps(saved, indent=1, default=lambda x: x.item()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load("train")
    d_time = d[d.enters_48h == 1].reset_index(drop=True)
    print(f"arrival: {len(d)} points, {d.trip_id.nunique()} trips, {d.mmsi.nunique()} ships | "
          f"time: {len(d_time)} points, {d_time.trip_id.nunique()} trips, {d_time.mmsi.nunique()} ships")
    km, tried = choose_switch(d_time)
    print("switch distance, cross-validated MAE:", {k: round(v, 2) for k, v in tried.items()}, "-> chosen", km, "km")
    rule = B.tune_rule(d, CFG)
    saved = dict(switch_km=km, switch_search=tried, rule=rule, config=M, inputs=INPUTS,
                 medians=[[b.left, b.right, v] for b, v in B.band_medians(d_time, CFG).items()], models={})
    for task, data in (("time", d_time), ("arrival", d)):
        for kind in KINDS:
            t0 = time.time()
            r = tune(kind, task, data)
            joblib.dump(fit(kind, task, r["settings"], data), OUT / f"{task}_{kind}.joblib")
            saved["models"][f"{task}_{kind}"] = r
            save_settings(saved, OUT / "settings.json")      # after every model, so a crash loses nothing
            print(f"\n{task} / {KINDS[kind]}: {time.time() - t0:.0f} s\n  chosen {r['settings']}\n  cross-validated",
                  {k: round(v, 3) for k, v in r["cv"].items()}, "threshold" if task == "arrival" else "",
                  round(r["threshold"], 3) if task == "arrival" else "", flush=True)
    print("\nsaved to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
