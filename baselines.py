"""Simple baselines, tuned on training and evaluated on validation only. Every trip has equal weight."""
import duckdb
import numpy as np
import pandas as pd

from trips import CFG, ROOT

KNOT = 1.852


def trip_weights(d):
    """Each trip's points share a total weight of 1."""
    return 1 / d.groupby("trip_id").trip_id.transform("size").to_numpy()


def weighted_median(x, w):
    o = np.argsort(x)
    return float(np.asarray(x)[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])


def bands(d, cfg):
    return pd.cut(d.distance_km, cfg["baseline"]["bands_km"], right=False)


# ---------- arrival ----------

def arrival_rule(d, max_km, max_deg, cfg):
    """Yes if close enough and heading for the port. Course means nothing when stopped, so then distance decides."""
    no_course = d.course_off_port.isna() | (d.speed <= cfg["points"]["stopped_knots"])
    return ((d.distance_km <= max_km) & (no_course | (d.course_off_port <= max_deg))).to_numpy()


def precision_recall(yes, truth, w):
    hit = w[yes & truth].sum()
    return hit / max(w[yes].sum(), 1e-9), hit / max(w[truth].sum(), 1e-9)


def f1(p, r):
    return 2 * p * r / max(p + r, 1e-9)


def tune_rule(train, cfg):
    w, truth = trip_weights(train), (train.enters_48h == 1).to_numpy()
    score = lambda k, a: f1(*precision_recall(arrival_rule(train, k, a, cfg), truth, w))
    return max(((k, a) for k in cfg["baseline"]["rule_km"] for a in cfg["baseline"]["rule_degrees"]), key=lambda x: score(*x))


# ---------- time ----------

def band_medians(train, cfg):
    d = train.assign(band=bands(train, cfg), w=trip_weights(train))
    return {b: weighted_median(g.hours_to_entry.to_numpy(), g.w.to_numpy()) for b, g in d.groupby("band", observed=True)}


def time_predictions(d, medians, cfg):
    """Hours until entry from each baseline. Stopped or missing speed uses the training median; capped at the horizon."""
    median = bands(d, cfg).map(medians).astype(float).to_numpy()
    out = {}
    for name, col in (("distance / current speed", "speed"), ("distance / 3 h average speed", "speed_avg_3h")):
        v = d[col].to_numpy()
        usable = v > cfg["points"]["stopped_knots"]
        hours = d.distance_km.to_numpy() / KNOT / np.where(usable, v, 1)
        out[name] = np.minimum(np.where(usable, hours, median), cfg["points"]["horizon_hours"])
    out["training median by distance"] = median
    return out


def switched(d, medians, km, cfg):
    """Distance / current speed closer than km, training median by distance further out."""
    p = time_predictions(d, medians, cfg)
    return np.where(d.distance_km < km, p["distance / current speed"], p["training median by distance"])


def scores(pred, d):
    w, e = trip_weights(d), np.abs(pred - d.hours_to_entry.to_numpy())
    return dict(trips=d.trip_id.nunique(), points=len(d), MAE=np.average(e, weights=w), median_error=weighted_median(e, w),
                within_1h=100 * np.average(e <= 1, weights=w), within_3h=100 * np.average(e <= 3, weights=w))


# ---------- run ----------

def main():
    pd.set_option("display.width", 200)
    P = duckdb.sql(f"select * from read_parquet('{(ROOT / 'data/points.parquet').as_posix()}') order by trip_id, time").df()
    P = P[P.enters_48h.notna()]
    train, val = P[P.set == "train"], P[P.set == "validate"].reset_index(drop=True)

    k, a = tune_rule(train, CFG)
    print(f"ARRIVAL within 48 h. Rule chosen on training: within {k} km and course within {a} degrees of the port")
    rows = []
    groups = dict(all=np.ones(len(val), bool), moving=(val.speed > CFG["points"]["stopped_knots"]).to_numpy(),
                  stopped=(val.speed <= CFG["points"]["stopped_knots"]).to_numpy(),
                  not_recently_left=(val.recently_left_port == 0).to_numpy())
    for g, m in groups.items():
        d = val[m]
        w, truth = trip_weights(d), (d.enters_48h == 1).to_numpy()
        p, r = precision_recall(arrival_rule(d, k, a, CFG), truth, w)
        rows.append(dict(group=g, trips=d.trip_id.nunique(), points=len(d), really_enter=100 * np.average(truth, weights=w),
                         precision=100 * p, recall=100 * r, F1=100 * f1(p, r)))
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    med = band_medians(train[train.enters_48h == 1], CFG)
    print("\nTraining median hours by distance band:", {str(b): round(v, 1) for b, v in med.items()})
    v = val[val.enters_48h == 1].reset_index(drop=True)
    preds = time_predictions(v, med, CFG)
    moving = (v.speed > CFG["points"]["stopped_knots"]).to_numpy()
    print("\nHOURS UNTIL ENTRY, validation points that enter within 48 h")
    rows = []
    for name, p in preds.items():
        for g, m in (("all", np.ones(len(v), bool)), ("moving", moving), ("stopped", ~moving)):
            rows.append(dict(baseline=name, group=g, **scores(p[m], v[m])))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nBY DISTANCE BAND")
    b = bands(v, CFG)
    rows = [dict(baseline=name, band_km=str(x), ships=g, **scores(p[m & (b == x)], v[m & (b == x)]))
            for name, p in preds.items() for x in b.cat.categories for g, m in (("moving", moving), ("stopped", ~moving))
            if (m & (b == x)).any()]
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    best = min(preds, key=lambda n: scores(preds[n], v)["MAE"])
    e = v.assign(predicted=preds[best], error=preds[best] - v.hours_to_entry)
    e["time"] = e.time.astype(str)
    e = e.loc[e.error.abs().sort_values(ascending=False).index].drop_duplicates("trip_id").head(5)
    print(f"\n5 WORST ERRORS, one per trip, for the best baseline overall ({best})")
    print(e[["trip_id", "mmsi", "time", "distance_km", "speed", "speed_avg_3h", "course_off_port", "hours_stopped", "status",
             "hours_since_message", "hours_to_entry", "predicted", "error"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
