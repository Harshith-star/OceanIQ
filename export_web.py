"""Export the frozen models' test-week predictions for the website, and check them against the final test.

Writes frontend/public/replay/. No training. Stops without writing anything if the scores do not match
data/models/test.json.
"""
import json
import shutil
import sys

import duckdb
import joblib
import numpy as np
import pandas as pd

import baselines as B
import evaluate as E
import features as F
import final_test
import freeze
import train as T
from trips import CFG, H, ROOT

OUT = ROOT / "frontend/public/replay"
MAX_MB = 15
FIELDS = ["trip", "hour", "lat", "lon", "speed", "distance_km", "message_age_h", "probability", "yes", "predicted_h",
          "rule_yes", "baseline_h", "entered_48h", "actual_h"]
DIGITS = dict(lat=4, lon=4, speed=1, distance_km=4, message_age_h=2, probability=5, predicted_h=4, baseline_h=4, actual_h=4)


def predictions():
    """Every test point, unknown outcomes included, with frozen-model and baseline predictions and its position."""
    d = duckdb.execute("select * from read_parquet(?) order by trip_id, time", [(ROOT / "data/points_test.parquet").as_posix()]).df()
    s = json.loads((T.OUT / "settings.json").read_text())
    train = T.load("train")
    medians = B.band_medians(train[train.enters_48h == 1], CFG)
    p = T.predict(joblib.load(T.OUT / "arrival_xgboost.joblib"), "arrival", d)
    d["t"] = d.time.astype("datetime64[s]").astype("int64")
    ships = F.load_ships(F.set_ends()["test"], start=int(d.t.min()) - 5 * 24 * H)
    d["lat"] = d["lon"] = np.nan
    for m, g in d.groupby("mmsi"):
        i = F.last_message(ships[m]["t"], g.t.to_numpy())
        d.loc[g.index, ["lat", "lon"]] = np.c_[ships[m]["lat"][i], ships[m]["lon"][i]]
    return d.assign(probability=p, yes=(p >= json.loads(freeze.PATH.read_text())["arrival_threshold"]).astype(int),
                    predicted_h=T.predict(joblib.load(T.OUT / "time_random_forest.joblib"), "time", d),
                    rule_yes=B.arrival_rule(d, *s["rule"], CFG).astype(int),
                    baseline_h=B.time_predictions(d, medians, CFG)[E.MEDIAN],
                    message_age_h=d.hours_since_message, entered_48h=d.enters_48h, actual_h=d.hours_to_entry), set(train.mmsi)


def day_files(d, trip_ids):
    number = {t: i for i, t in enumerate(trip_ids)}
    x = d.assign(trip=d.trip_id.map(number), hour=d.time.dt.hour, day=d.time.dt.strftime("%Y-%m-%d")).sort_values(["time", "trip"])
    files = {}
    for day, g in x.groupby("day"):
        columns = []
        for f in FIELDS:
            v = g[f].tolist()
            columns.append([None if pd.isna(a) else round(float(a), DIGITS[f]) if f in DIGITS else int(a) for a in v])
        files[day] = [list(r) for r in zip(*columns)]
    return files


def check(files, trips, known_ships):
    """Recompute the final-test scores from the exported numbers. Returns (name, saved, exported, difference)."""
    saved = json.loads(final_test.RESULT.read_text())
    d = pd.DataFrame([r for rows in files.values() for r in rows], columns=FIELDS)
    d["trip_id"], d["mmsi"] = d.trip, d.trip.map(lambda i: trips[i]["mmsi"])
    d["hours_to_entry"] = d.actual_h.astype(float)
    d = d[d.entered_48h.notna()].reset_index(drop=True)
    truth, out = (d.entered_48h == 1).to_numpy(), []
    v = d[truth].reset_index(drop=True)

    def compare(table, key, new):
        old = next(r for r in saved[table] if all(r[k] == x for k, x in key.items()))
        out.extend((f"{table} {' '.join(key.values())} {k}", old[k], float(x), abs(old[k] - float(x))) for k, x in new.items() if k in old)

    for method, col in ((final_test.TIME, "predicted_h"), (E.MEDIAN, "baseline_h")):
        for g, m in final_test.groups(v, known_ships).items():
            compare("time", dict(group=g, method=method), B.scores(v[col].to_numpy()[m], v[m]))
        bands = B.bands(v, CFG)
        for b in bands.cat.categories:
            m = (bands == b).to_numpy()
            compare("time_bands", dict(band_km=str(b), method=method), B.scores(v[col].to_numpy()[m], v[m]))
    for g, m in final_test.groups(d, known_ships).items():
        w = B.trip_weights(d[m])
        rule, yes = (d[c].to_numpy()[m] == 1 for c in ("rule_yes", "yes"))
        rr = B.precision_recall(rule, truth[m], w)[1]
        compare("arrival", dict(group=g, method=E.RULE), E.arrival_scores(rule, None, truth[m], w, rr))
        compare("arrival", dict(group=g, method=final_test.ARRIVAL), E.arrival_scores(yes, d.probability.to_numpy()[m], truth[m], w, rr))
    a = d[d.yes == 1]
    for k, x in dict(points_yes=len(a), trips_yes=a.trip.nunique(), points_entered=(a.entered_48h == 1).sum(), trips_entered=a[a.entered_48h == 1].trip.nunique()).items():
        out.append((f"real use {k}", saved["real_use"][k], float(x), abs(saved["real_use"][k] - float(x))))
    return out


def main():
    if freeze.changed():
        sys.exit(f"STOP: changed since the freeze: {freeze.changed()}")
    d, known_ships = predictions()
    labels = pd.read_csv(ROOT / "data/trips.csv", parse_dates=["arrival"]).set_index("trip_id")
    names = duckdb.sql(f"select mmsi, any_value(vessel_name) n from read_parquet('{(ROOT / 'data/clean.parquet').as_posix()}') group by 1").df().set_index("mmsi").n
    trips = []
    for t, g in d.groupby("trip_id"):
        r, name = labels.loc[t], names.get(g.mmsi.iloc[0])
        trips.append(dict(id=int(t), mmsi=int(r.mmsi), name=None if pd.isna(name) else str(name), type=int(g.ship_type.iloc[0]), length=int(g.length.iloc[0]),
                          first=g.time.min().strftime("%Y-%m-%dT%H:00Z"), last=g.time.max().strftime("%Y-%m-%dT%H:00Z"),
                          outcome=r.label, entered=None if pd.isna(r.arrival) else r.arrival.strftime("%Y-%m-%dT%H:%M:%SZ")))
    files = day_files(d, [t["id"] for t in trips])

    rows = check(files, trips, known_ships)
    worst = max(rows, key=lambda r: r[3])
    print(f"{len(rows)} scores compared with the final test. Largest difference: {worst[3]:.6f} ({worst[0]}: {worst[1]:.6f} vs {worst[2]:.6f})")
    if worst[3] > 0.005:                                     # half of the last digit shown in the reports
        sys.exit("STOP: exported predictions do not match the final test:\n" + "\n".join(map(str, [r for r in rows if r[3] > 0.005])))

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    save = lambda name, x: (OUT / name).write_text(json.dumps(x, separators=(",", ":"), default=lambda o: o.item()))
    save("index.json", dict(days=list(files), fields=FIELDS, port_area=CFG["area"]["polygon"], trips=trips))
    for day, r in files.items():
        save(f"{day}.json", r)
    test, val = json.loads(final_test.RESULT.read_text()), json.loads(E.RESULT.read_text())
    save("results.json", {k: test[k] for k in ("time", "time_bands", "time_difference", "arrival", "arrival_difference", "real_use", "real_use_time", "compare")} | dict(shap=val["shap"]))
    size = sum(f.stat().st_size for f in OUT.iterdir()) / 1e6
    print(f"{len(d)} points, {len(trips)} trips, {len(files)} days, {size:.2f} MB, unknown-outcome points: {int(d.entered_48h.isna().sum())}")
    if size > MAX_MB:
        sys.exit(f"STOP: over {MAX_MB} MB")


if __name__ == "__main__":
    main()
