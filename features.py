"""Hourly prediction points, features from past messages only, and targets.

Reads data/clean.parquet and data/trips.csv.
python features.py        writes data/points.parquet (train and validation)
python features.py test   writes data/points_test.parquet, once, after freeze.py
"""
import sys
from datetime import datetime, time, timedelta, timezone

import duckdb
import numpy as np
import pandas as pd

from trips import CFG, H, ROOT, inside

FEATURES = ["distance_km", "speed", "speed_avg_1h", "speed_avg_3h", "speed_change_1h", "speed_change_3h",
            "course_off_port", "hours_stopped", "recently_left_port", "hours_since_message", "status",
            "ship_type", "length", "draft", "hour_of_day", "ships_waiting"]


# ---------- geometry on arrays ----------

def km_to(lat, lon, lat2, lon2):
    a, b, p = np.radians(lat), np.radians(lat2), np.radians(lon2 - lon) / 2
    return 12742 * np.arcsin(np.sqrt(np.clip(np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(p) ** 2, 0, 1)))


def km_to_area(lat, lon, poly):
    """Distance to the nearest point on the port-area boundary (boundary sampled at 200 points a side)."""
    p = np.array(poly + poly[:1])
    f = np.linspace(0, 1, 200)[:, None]
    edge = np.concatenate([a + f * (b - a) for a, b in zip(p, p[1:])])
    return np.array([km_to(y, x, edge[:, 0], edge[:, 1]).min() for y, x in zip(lat, lon)])


def degrees_off(lat, lon, cog, port):
    """Angle between the ship's course and the direction to the port: 0 = straight at it, 180 = away."""
    a, b, d = np.radians(lat), np.radians(port[0]), np.radians(port[1] - lon)
    to_port = np.degrees(np.arctan2(np.sin(d) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(d)))
    return np.abs((cog - to_port + 180) % 360 - 180)


def in_area(lat, lon, poly):
    p = np.array(poly)
    near = (lat >= p[:, 0].min()) & (lat <= p[:, 0].max()) & (lon >= p[:, 1].min()) & (lon <= p[:, 1].max())
    out = np.zeros(len(lat), bool)
    out[near] = [inside(a, b, poly) for a, b in zip(lat[near], lon[near])]
    return out


# ---------- features ----------

def last_message(t, hours):
    """Index of the latest message at or before each hour (-1 if none). Nothing after it is ever used."""
    return np.searchsorted(t, hours, "right") - 1


def ship_features(s, hours, trip_start, cfg):
    """Features for one ship at the given hours. s: dict of arrays sorted by time, t in seconds."""
    c, t, sog = cfg["points"], s["t"], s["sog"]
    i = last_message(t, hours)
    f = {"distance_km": km_to_area(s["lat"][i], s["lon"][i], cfg["area"]["polygon"]), "speed": sog[i]}

    ok = ~np.isnan(sog)
    total, count = np.r_[0, np.cumsum(np.where(ok, sog, 0))], np.r_[0, np.cumsum(ok)]
    age = (hours - t[i]) / H
    for w in (1, 3):
        lo = np.searchsorted(t, hours - w * H, "right")
        n = count[i + 1] - count[lo]
        f[f"speed_avg_{w}h"] = np.where(n > 0, (total[i + 1] - total[lo]) / np.maximum(n, 1), np.nan)
        then = lo - 1                         # last message at least w hours ago, itself at most 1 h older
        usable = (then >= 0) & (age <= 1) & (hours - w * H - t[np.maximum(then, 0)] <= H)
        f[f"speed_change_{w}h"] = np.where(usable, sog[i] - sog[np.maximum(then, 0)], np.nan)

    f["course_off_port"] = degrees_off(s["lat"][i], s["lon"][i], s["cog"][i], cfg["ships"]["port"])
    stopped, cap = sog <= c["stopped_knots"], c["stop_gap_hours"] * H
    steps = np.r_[0, np.cumsum(np.where(stopped[:-1], np.minimum(np.diff(t), cap), 0))]
    first = np.searchsorted(t, trip_start)
    f["hours_stopped"] = (steps[i] - steps[first] + np.where(stopped[i], np.minimum(hours - t[i], cap), 0)) / H
    seen_in = np.maximum.accumulate(np.where(s["port"], t, -10 ** 12))
    f["recently_left_port"] = (hours - seen_in[i] <= c["recent_port_hours"] * H).astype(int)
    f["hours_since_message"] = age
    for name, col in (("status", "status"), ("ship_type", "vessel_type"), ("length", "length"), ("draft", "draft")):
        f[name] = s[col][i]
    f["hour_of_day"] = hours // H % 24
    return f


def waiting(s, hours, cfg):
    """True at each hour when this ship is waiting near the port: stopped, and at anchor or outside the area."""
    c, i = cfg["points"], last_message(s["t"], hours)
    k = np.maximum(i, 0)
    return ((i >= 0) & (hours - s["t"][k] <= c["waiting_max_age_hours"] * H) & (s["sog"][k] <= c["stopped_knots"])
            & (km_to(s["lat"][k], s["lon"][k], *cfg["ships"]["port"]) <= c["waiting_km"])
            & ((s["status"][k] == 1) | ~s["port"][k]))


# ---------- points and targets ----------

def point_hours(s, trip, window_end, cfg):
    """Whole hours when the latest message is from this trip and at most max_gap_hours old, before arrival."""
    stop = min(trip["last"] + cfg["trips"]["max_gap_hours"] * H, window_end - 1)
    if trip["arrival"] is not None:
        stop = min(stop, trip["arrival"] - 1)
    h = np.arange(-(-trip["start"] // H) * H, stop + 1, H)
    if not len(h):
        return h
    i = last_message(s["t"], h)
    return h[(i >= 0) & (h - s["t"][i] <= cfg["trips"]["max_gap_hours"] * H)]


def targets(trip, hours, horizon_h):
    """(enters within the horizon: 1, 0 or NaN if unknown), (hours until entry, only when it is 1)."""
    if trip["label"] == "arrived":
        left = (trip["arrival"] - hours) / H
        enters = (left <= horizon_h).astype(float)
        return enters, np.where(enters == 1, left, np.nan)
    known = (trip["label"] == "did_not_arrive") | (trip["last"] >= hours + horizon_h * H)
    return np.where(known, 0.0, np.nan), np.full(len(hours), np.nan)


def build_points(ships, trips, ends, cfg):
    """ships: {mmsi: arrays}, trips: list of dicts, ends: {set: end of its weeks}. One row per point."""
    lo, hi = min(t["start"] for t in trips) // H * H, max(ends.values())
    grid = np.arange(lo, hi + H, H)
    wait = {m: waiting(s, grid, cfg) for m, s in ships.items()}
    total = np.sum(list(wait.values()), axis=0)
    out = []
    for trip in trips:
        s = ships[trip["mmsi"]]
        h = point_hours(s, trip, ends[trip["set"]], cfg)
        if not len(h):
            continue
        g = (h - lo) // H
        f = ship_features(s, h, trip["start"], cfg)
        f["ships_waiting"] = total[g] - wait[trip["mmsi"]][g]
        enters, left = targets(trip, h, cfg["points"]["horizon_hours"])
        out.append(pd.DataFrame(dict(trip_id=trip["trip_id"], mmsi=trip["mmsi"], set=trip["set"], time=h,
                                     **{k: f[k] for k in FEATURES}, enters_48h=enters, hours_to_entry=left)))
    return pd.concat(out, ignore_index=True)


# ---------- run ----------

def set_ends(cfg=CFG):
    day0 = datetime.combine(cfg["download"]["start"], time(), timezone.utc)
    return {s: int((day0 + timedelta(weeks=cfg["split"][s][1])).timestamp()) for s in cfg["split"]}


def load_ships(end, cfg=CFG, start=0):
    """Clean tracks from `start` until just before `end` as {mmsi: arrays}."""
    since, until = (datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") for x in (start, end))
    d = duckdb.sql(f"""select mmsi, epoch(ts)::bigint t, lat, lon, sog::double sog, cog::double cog, status::double status,
        vessel_type::double vessel_type, length::double length, draft::double draft
        from read_parquet('{(ROOT / 'data/clean.parquet').as_posix()}') where ts >= '{since}' and ts < '{until}' order by mmsi, t""").df()
    ships = {}
    for m, g in d.groupby("mmsi", sort=False):
        s = {k: g[k].to_numpy() for k in g.columns if k != "mmsi"}
        s["port"] = in_area(s["lat"], s["lon"], cfg["area"]["polygon"])
        ships[m] = s
    return ships


def load_trips(sets=("train", "validate")):
    T = pd.read_csv(ROOT / "data/trips.csv", parse_dates=["start", "last", "arrival"])
    T = T[T.set.isin(sets)]
    sec = lambda x: None if pd.isna(x) else int(x.timestamp())
    return [dict(trip_id=r.trip_id, mmsi=r.mmsi, set=r.set, label=r.label, start=sec(r.start), last=sec(r.last),
                 arrival=sec(r.arrival)) for r in T.itertuples()]


def make_points(sets, history_days=None):
    """Points for the given sets. history_days: how far back to read (all features look back 3 days at most,
    or to the start of the trip)."""
    ends = set_ends()
    trips = load_trips(sets)
    start = min(t["start"] for t in trips) - history_days * 24 * H if history_days else 0
    ships = load_ships(max(ends[s] for s in sets), start=start)
    return build_points(ships, trips, {s: ends[s] for s in sets}, CFG), trips


def main(test):
    out_file = ROOT / ("data/points_test.parquet" if test else "data/points.parquet")
    if test and (out_file.exists() or not (ROOT / "freeze.json").exists()):
        sys.exit("STOP: run freeze.py first, and build test points only once")
    P, trips = make_points(("test",), history_days=5) if test else make_points(("train", "validate"))
    out = P.assign(time=pd.to_datetime(P.time, unit="s"))
    duckdb.sql("select * from out order by trip_id, time").write_parquet(out_file.as_posix())

    n = P.groupby("set").agg(points=("time", "size"), trips=("trip_id", "nunique"), enters=("enters_48h", lambda x: int((x == 1).sum())),
                             does_not=("enters_48h", lambda x: int((x == 0).sum())), unknown=("enters_48h", lambda x: int(x.isna().sum())))
    n["trips_without_a_point"] = pd.Series([t["set"] for t in trips]).value_counts() - n.trips
    print("POINTS\n" + n.to_string())
    print("\nMISSING VALUES, % of points")
    print((100 * P.groupby("set")[FEATURES].agg(lambda x: x.isna().mean())).T.round(2).to_string())


if __name__ == "__main__":
    main("test" in sys.argv[1:])
