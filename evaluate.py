"""Evaluate the saved models once on validation, with 95% intervals and SHAP. Refuses to run twice.

python evaluate.py              the one real run; writes data/models/validation.json
python evaluate.py --rehearse   same code on training data only, to check that it works
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score

import baselines as B
import train as T
from trips import CFG

M, KNOTS = CFG["models"], CFG["points"]["stopped_knots"]
SPEED, MEDIAN, SWITCH = "distance / current speed", "training median by distance", "speed near, median far"
RULE = "course rule"
RESULT = T.OUT / "validation.json"


def table(title, rows, digits=2):
    print(f"\n{title}\n{pd.DataFrame(rows).round(digits).to_string(index=False)}")


def resample_ships(d, seed):
    """One row per resample: how many times each ship was drawn. Also the ship number of each point."""
    code, ships = pd.factorize(d.mmsi)
    r = np.random.default_rng(seed)
    return r.multinomial(len(ships), np.full(len(ships), 1 / len(ships)), M["bootstrap"]), code


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def mae_difference(p, q, d, seed):
    """MAE of p minus MAE of q, with a 95% interval from resampling ships."""
    w = B.trip_weights(d)
    draws, code = resample_ships(d, seed)
    gap = (np.abs(p - d.hours_to_entry) - np.abs(q - d.hours_to_entry)).to_numpy()
    top, bottom = np.bincount(code, w * gap), np.bincount(code, w)
    return float(top.sum() / bottom.sum()), interval(draws @ top / (draws @ bottom))


def precision_at_recall(p, truth, w, recall):
    """Precision at the highest cut-off that reaches the given recall."""
    o = np.argsort(-p, kind="stable")
    hit, yes = np.cumsum(w[o] * truth[o]), np.cumsum(w[o])
    i = min(np.searchsorted(hit, recall * hit[-1] - 1e-9), len(o) - 1)
    return hit[i] / max(yes[i], 1e-9)


def arrival_scores(yes, p, truth, w, rule_recall):
    a, b = B.precision_recall(yes, truth, w)
    out = dict(precision=a, recall=b, F1=B.f1(a, b))
    if p is not None:
        out |= dict(PR_AUC=average_precision_score(truth, p, sample_weight=w), precision_at_rule_recall=precision_at_recall(p, truth, w, rule_recall))
    return out


def arrival_difference(yes, p, rule, truth, d, seed):
    """F1 and precision-at-the-rule's-recall, minus the rule, with 95% intervals from resampling ships."""
    w = B.trip_weights(d)
    draws, code = resample_ships(d, seed)

    def diff(v):
        a, b = B.precision_recall(rule, truth, v)
        return B.f1(*B.precision_recall(yes, truth, v)) - B.f1(a, b), precision_at_recall(p, truth, v, b) - a

    x = np.array([diff(w * k[code]) for k in draws])
    return [(float(v), interval(x[:, i])) for i, v in enumerate(diff(w))]


def main(rehearse):
    if RESULT.exists() and not rehearse:
        sys.exit(f"STOP: validation was already used, see {RESULT}")
    pd.set_option("display.width", 220)
    S = json.loads((T.OUT / "settings.json").read_text())
    train, val = T.load("train"), None
    if rehearse:                                             # hold out a fifth of the training ships; models are not refitted
        a, b = T.folds(train)[0]
        train, val = train.iloc[a].reset_index(drop=True), train.iloc[b].reset_index(drop=True)
        print("REHEARSAL on training ships. These numbers mean nothing.")
    else:
        val = T.load("validate")
    known_ships, result = set(train.mmsi), {}

    # ---------- time ----------
    tt, tv = (d[d.enters_48h == 1].reset_index(drop=True) for d in (train, val))
    medians = B.band_medians(tt, CFG)

    def time_all(d):
        base = B.time_predictions(d, medians, CFG)
        p = {SPEED: base[SPEED], MEDIAN: base[MEDIAN], SWITCH: B.switched(d, medians, S["switch_km"], CFG)}
        return p | {n: T.predict(models[f"time_{k}"], "time", d) for k, n in T.KINDS.items()}

    models = {k: joblib.load(T.OUT / f"{k}.joblib") for k in S["models"]}
    P = time_all(tv)
    moving, new = (tv.speed > KNOTS).to_numpy(), ~tv.mmsi.isin(known_ships).to_numpy()
    groups = {"all": np.ones(len(tv), bool), "moving": moving, "stopped": ~moving, "new ships": new}
    rows = [dict(group=g, method=n, **B.scores(p[m], tv[m])) for g, m in groups.items() for n, p in P.items() if m.any()]
    table("TIME: hours until entry", rows)
    result["time"] = rows
    bands = B.bands(tv, CFG)
    rows = [dict(band_km=str(b), method=n, **B.scores(p[m], tv[m])) for b in bands.cat.categories
            for m in [(bands == b).to_numpy()] if m.any() for n, p in P.items()]
    table("TIME by distance band", rows)
    result["time_bands"] = rows
    rows = []
    for g in ("all", "new ships"):
        m = groups[g]
        for n in T.KINDS.values():
            for base in (MEDIAN, SWITCH):
                x, (lo, hi) = mae_difference(P[n][m], P[base][m], tv[m].reset_index(drop=True), M["seed"])
                rows.append(dict(group=g, model=n, minus=base, MAE_difference=x, low=lo, high=hi, clearly_better=hi < 0))
    table("TIME: MAE difference, 95% interval (below 0 = model better)", rows)
    result["time_difference"] = rows

    # ---------- arrival ----------
    k, a = S["rule"]
    truth, w = (val.enters_48h == 1).to_numpy(), B.trip_weights(val)
    rule = B.arrival_rule(val, k, a, CFG)
    prob = {n: T.predict(models[f"arrival_{kind}"], "arrival", val) for kind, n in T.KINDS.items()}
    yes = {n: prob[n] >= S["models"][f"arrival_{kind}"]["threshold"] for kind, n in T.KINDS.items()}
    moving, new = (val.speed > KNOTS).to_numpy(), ~val.mmsi.isin(known_ships).to_numpy()
    rows = []
    for g, m in {"all": np.ones(len(val), bool), "moving": moving, "stopped": (val.speed <= KNOTS).to_numpy(), "new ships": new}.items():
        d = val[m]
        v, rr = B.trip_weights(d), B.precision_recall(rule[m], truth[m], B.trip_weights(d))[1]
        rows.append(dict(group=g, trips=d.trip_id.nunique(), method=RULE, **arrival_scores(rule[m], None, truth[m], v, rr)))
        rows += [dict(group=g, trips=d.trip_id.nunique(), method=n, **arrival_scores(yes[n][m], prob[n][m], truth[m], v, rr)) for n in prob]
    table(f"ARRIVAL within 48 h (share that really enter: {np.average(truth, weights=w):.3f})", rows, 3)
    result["arrival"] = rows
    rows = []
    for g, m in (("all", np.ones(len(val), bool)), ("new ships", new)):
        for n in prob:
            (f, fi), (q, qi) = arrival_difference(yes[n][m], prob[n][m], rule[m], truth[m], val[m].reset_index(drop=True), M["seed"])
            rows += [dict(group=g, model=n, measure="F1", difference=f, low=fi[0], high=fi[1], clearly_better=fi[0] > 0),
                     dict(group=g, model=n, measure="precision at rule's recall", difference=q, low=qi[0], high=qi[1], clearly_better=qi[0] > 0)]
    table("ARRIVAL: difference from the course rule, 95% interval (above 0 = model better)", rows, 3)
    result["arrival_difference"] = rows

    # ---------- training vs validation ----------
    Q = time_all(tt)
    rows = [dict(method=n, train_MAE=T.mae(Q[n], tt), cross_validated_MAE=S["models"].get(f"time_{k}", {}).get("cv", {}).get("MAE"), validation_MAE=T.mae(P[n], tv))
            for n, k in ((MEDIAN, None), (SWITCH, None), *((n, k) for k, n in T.KINDS.items()))]
    table("TIME: training vs validation", rows)
    result["time_fit"] = rows
    t_truth, t_w, rows = (train.enters_48h == 1).to_numpy(), B.trip_weights(train), []
    for kind, n in T.KINDS.items():
        p, cut = T.predict(models[f"arrival_{kind}"], "arrival", train), S["models"][f"arrival_{kind}"]["threshold"]
        cv = S["models"][f"arrival_{kind}"]["cv"]
        rows.append(dict(method=n, train_F1=B.f1(*B.precision_recall(p >= cut, t_truth, t_w)), cross_validated_F1=cv["F1"], validation_F1=B.f1(*B.precision_recall(yes[n], truth, w)),
                         train_PR_AUC=average_precision_score(t_truth, p, sample_weight=t_w), cross_validated_PR_AUC=cv["PR_AUC"], validation_PR_AUC=average_precision_score(truth, prob[n], sample_weight=w)))
    table("ARRIVAL: training vs validation", rows, 3)
    result["arrival_fit"] = rows

    # ---------- SHAP: the better model by cross-validation on training ----------
    result["shap"] = {}
    for task, d, sign in (("time", tv, 1), ("arrival", val, -1)):
        kind = min(T.KINDS, key=lambda x: sign * S["models"][f"{task}_{x}"]["cv_score"])
        x = T.inputs(d.sample(min(1000, len(d)), random_state=M["seed"]))
        v = np.asarray(shap.TreeExplainer(models[f"{task}_{kind}"]).shap_values(x))
        v = v[..., 1] if v.ndim == 3 else v
        size = np.abs(v).mean(0)
        rows = [dict(feature=x.columns[i], mean_size=float(size[i]), higher_value_pushes=float(x.iloc[:, i].corr(pd.Series(v[:, i], x.index), method="spearman")))
                for i in np.argsort(-size)[:10]]
        table(f"SHAP top 10, {task}, {T.KINDS[kind]} (last column: +1 = higher value raises the prediction, -1 = lowers it)", rows, 3)
        result["shap"][f"{task} {T.KINDS[kind]}"] = rows

    # ---------- worst errors ----------
    kind = min(T.KINDS, key=lambda x: S["models"][f"time_{x}"]["cv_score"])
    e = tv.assign(predicted=P[T.KINDS[kind]], error=P[T.KINDS[kind]] - tv.hours_to_entry, time=tv.time.astype(str))
    e = e.loc[e.error.abs().sort_values(ascending=False).index].drop_duplicates("trip_id").head(5)
    e = e[["trip_id", "mmsi", "time", "distance_km", "speed", "course_off_port", "hours_stopped", "recently_left_port", "hours_to_entry", "predicted", "error"]]
    table(f"5 WORST TIME ERRORS, one per trip, {T.KINDS[kind]}", e, 1)
    result["worst"] = e.to_dict("records")
    if not rehearse:
        RESULT.write_text(json.dumps(result, indent=1, default=lambda o: o.item()))
        print("\nsaved to", RESULT.name)


if __name__ == "__main__":
    main("--rehearse" in sys.argv)
