"""The one final test on weeks 7-8 with the frozen models. Refuses to run twice.

python final_test.py            writes data/models/test.json
python final_test.py --check    same code on validation, whose answers are already known
"""
import json
import sys

import duckdb
import joblib
import numpy as np
import pandas as pd

import baselines as B
import evaluate as E
import freeze
import train as T
from trips import CFG, ROOT

TIME, ARRIVAL = "Random Forest", "XGBoost"
KNOTS, SEED = CFG["points"]["stopped_knots"], CFG["models"]["seed"]
RESULT = T.OUT / "test.json"


def groups(d, known_ships):
    return {"all": np.ones(len(d), bool), "moving": (d.speed > KNOTS).to_numpy(), "stopped": (d.speed <= KNOTS).to_numpy(),
            "new ships": ~d.mmsi.isin(known_ships).to_numpy()}


def main(check):
    if RESULT.exists() and not check:
        sys.exit(f"STOP: the final test was already run, see {RESULT}")
    if freeze.changed():
        sys.exit(f"STOP: changed since the freeze: {freeze.changed()}")
    pd.set_option("display.width", 220)
    S = json.loads((T.OUT / "settings.json").read_text())
    F = json.loads(freeze.PATH.read_text())
    old = json.loads(E.RESULT.read_text())
    time_model, arrival_model = (joblib.load(T.OUT / f"{n}.joblib") for n in ("time_random_forest", "arrival_xgboost"))
    train = T.load("train")
    ships = set(train.mmsi)
    medians = B.band_medians(train[train.enters_48h == 1], CFG)
    if check:
        d = T.load("validate")
        print("CHECK on validation: must repeat the validation results")
    else:
        d = duckdb.sql(f"select * from read_parquet('{(ROOT / 'data/points_test.parquet').as_posix()}') where enters_48h is not null order by trip_id, time").df()
    out = {}

    # ---------- time ----------
    def time_all(x):
        p = B.time_predictions(x, medians, CFG)
        return {E.MEDIAN: p[E.MEDIAN], E.SWITCH: B.switched(x, medians, S["switch_km"], CFG), TIME: T.predict(time_model, "time", x)}

    v = d[d.enters_48h == 1].reset_index(drop=True)
    P = time_all(v)
    out["time"] = [dict(group=g, method=n, **B.scores(p[m], v[m])) for g, m in groups(v, ships).items() for n, p in P.items()]
    E.table("TIME: hours until entry", out["time"])
    bands = B.bands(v, CFG)
    out["time_bands"] = [dict(band_km=str(b), method=n, **B.scores(p[m], v[m])) for b in bands.cat.categories
                         for m in [(bands == b).to_numpy()] if m.any() for n, p in P.items()]
    E.table("TIME by distance band", out["time_bands"])
    rows = []
    for g, m in groups(v, ships).items():
        for base in (E.MEDIAN, E.SWITCH):
            x, (lo, hi) = E.mae_difference(P[TIME][m], P[base][m], v[m].reset_index(drop=True), SEED)
            rows.append(dict(group=g, minus=base, MAE_difference=x, low=lo, high=hi, clearly_better=hi < 0))
    out["time_difference"] = rows
    E.table(f"TIME: {TIME} minus baseline, 95% interval (below 0 = model better)", rows)

    # ---------- arrival ----------
    truth, w = (d.enters_48h == 1).to_numpy(), B.trip_weights(d)
    rule, prob = B.arrival_rule(d, *S["rule"], CFG), T.predict(arrival_model, "arrival", d)
    yes = prob >= F["arrival_threshold"]
    rows, diffs = [], []
    for g, m in groups(d, ships).items():
        x, u = d[m].reset_index(drop=True), B.trip_weights(d[m])
        rr = B.precision_recall(rule[m], truth[m], u)[1]
        n = dict(group=g, trips=x.trip_id.nunique(), points=len(x), really_enter=float(np.average(truth[m], weights=u)))
        rows += [dict(n, method=E.RULE, **E.arrival_scores(rule[m], None, truth[m], u, rr)),
                 dict(n, method=ARRIVAL, **E.arrival_scores(yes[m], prob[m], truth[m], u, rr))]
        for name, (y, ci) in zip(("F1", "precision at rule's recall"), E.arrival_difference(yes[m], prob[m], rule[m], truth[m], x, SEED)):
            diffs.append(dict(group=g, measure=name, difference=y, low=ci[0], high=ci[1], clearly_better=ci[0] > 0))
    out["arrival"], out["arrival_difference"] = rows, diffs
    E.table("ARRIVAL within 48 h", rows, 3)
    E.table(f"ARRIVAL: {ARRIVAL} minus course rule, 95% interval (above 0 = model better)", diffs, 3)

    # ---------- real use: only the ships the arrival model says yes to ----------
    labels = pd.read_csv(ROOT / "data/trips.csv").set_index("trip_id").label
    ever = d.trip_id.map(labels).eq("arrived").to_numpy()
    a = d[yes].assign(entered=truth[yes], later=(~truth & ever)[yes])
    u = B.trip_weights(a)
    trip = a.groupby("trip_id").agg(entered=("entered", "max"), ever=("later", "max"))
    said_yes = yes[truth]                                    # same rows and order as v
    use = dict(points_yes=len(a), trips_yes=a.trip_id.nunique(), points_entered=int(a.entered.sum()), trips_entered=int(trip.entered.sum()),
               share_entered=float(np.average(a.entered, weights=u)), share_entered_later=float(np.average(a.later, weights=u)),
               trips_never_entered=int((~trip.entered & ~trip.ever).sum()),
               trips_that_entered=v.trip_id.nunique(), trips_missed_completely=int(v.trip_id.nunique() - v[said_yes].trip_id.nunique()))
    out["real_use"] = use
    print("\nREAL USE: ships the arrival model says yes to\n" + "\n".join(f"  {k}: {round(x, 3)}" for k, x in use.items()))
    out["real_use_time"] = [dict(ships=g, method=n, **B.scores(p[m], v[m])) for g, m in (("said yes and entered", said_yes), ("entered but said no", ~said_yes))
                            if m.any() for n, p in P.items()]
    E.table("REAL USE: time error", out["real_use_time"])

    # ---------- training, validation, test ----------
    get = lambda rows, **k: next(r for r in rows if all(r.get(a) == b for a, b in k.items()))
    now = "validation again" if check else "test"
    rows = [dict(measure=f"time MAE, {n}", training=get(old["time_fit"], method=n)["train_MAE"], cross_validation=get(old["time_fit"], method=n)["cross_validated_MAE"],
                 validation=get(old["time"], group="all", method=n)["MAE"], **{now: get(out["time"], group="all", method=n)["MAE"]}) for n in P]
    f = get(old["arrival_fit"], method=ARRIVAL)
    for k in ("F1", "PR_AUC", "precision", "recall"):
        rows.append(dict(measure=f"arrival {k}, {ARRIVAL}", training=f.get(f"train_{k}"), cross_validation=S["models"]["arrival_xgboost"]["cv"][k],
                         validation=get(old["arrival"], group="all", method=ARRIVAL)[k], **{now: get(out["arrival"], group="all", method=ARRIVAL)[k]}))
    rows.append(dict(measure="arrival F1, course rule", validation=get(old["arrival"], group="all", method=E.RULE)["F1"], **{now: get(out["arrival"], group="all", method=E.RULE)["F1"]}))
    out["compare"] = rows
    E.table("TRAINING, VALIDATION, TEST", rows, 3)

    e = v.assign(predicted=P[TIME], error=P[TIME] - v.hours_to_entry, said_yes=said_yes, time=v.time.astype(str))
    e = e.loc[e.error.abs().sort_values(ascending=False).index].drop_duplicates("trip_id").head(5)
    e = e[["trip_id", "mmsi", "time", "distance_km", "speed", "course_off_port", "hours_stopped", "recently_left_port", "said_yes", "hours_to_entry", "predicted", "error"]]
    out["worst"] = e.to_dict("records")
    E.table(f"5 WORST TIME ERRORS, one per trip, {TIME}", e, 1)
    if not check:
        RESULT.write_text(json.dumps(out, indent=1, default=lambda o: o.item()))
        print("\nsaved to", RESULT.name)
    else:
        json.dumps(out, default=lambda o: o.item())


if __name__ == "__main__":
    main("--check" in sys.argv)
