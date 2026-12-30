"""Clean the daily files, build trips to Los Angeles/Long Beach, label them and split by time.

Writes data/clean.parquet and data/trips.csv. Test weeks: only the number of trips is printed.
"""
import math
import tomllib
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).parent
CFG = tomllib.loads((ROOT / "config.toml").read_text())
H = 3600


# ---------- geometry ----------

def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(min(1, a)))


def inside(lat, lon, poly):
    hit = False
    for (y1, x1), (y2, x2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def crossing(a, b, poly):
    """Fraction of the way from a (outside) to b (inside) where the line first meets the boundary."""
    dy, dx = b[0] - a[0], b[1] - a[1]
    found = []
    for (y1, x1), (y2, x2) in zip(poly, poly[1:] + poly[:1]):
        ey, ex = y2 - y1, x2 - x1
        den = dx * ey - dy * ex
        if den:
            f = ((x1 - a[1]) * ey - (y1 - a[0]) * ex) / den
            g = ((x1 - a[1]) * dy - (y1 - a[0]) * dx) / den
            if 0 <= f <= 1 and 0 <= g <= 1:
                found.append(f)
    return min(found) if found else 1.0


# ---------- cleaning ----------

def drop_jumps(t, lat, lon, c):
    """Indexes to keep. Each decision uses only this position and earlier ones."""
    def reachable(i, j):
        d = km(lat[i], lon[i], lat[j], lon[j])
        return d < c["min_jump_km"] or d / 1.852 / (max(t[j] - t[i], 1) / H) <= c["max_knots"]

    keep, rejected = [0], []
    for i in range(1, len(t)):
        if reachable(keep[-1], i):
            keep.append(i)
            rejected = []
            continue
        if rejected and not reachable(rejected[-1], i):
            rejected = []
        rejected.append(i)
        if len(rejected) >= c["reset_fixes"] and t[i] - t[rejected[0]] >= c["reset_minutes"] * 60:
            keep.append(i)
            rejected = []
    return keep


# ---------- trips ----------

def ship_trips(t, lat, lon, data_end, poly, c):
    """Split one ship's cleaned track into trips made outside the port area, and label each one."""
    n, long_gap, follow = len(t), c["max_gap_hours"] * H, c["follow_up_hours"] * H
    y0, y1 = min(p[0] for p in poly), max(p[0] for p in poly)
    x0, x1 = min(p[1] for p in poly), max(p[1] for p in poly)
    port = [y0 <= a <= y1 and x0 <= b <= x1 and inside(a, b, poly) for a, b in zip(lat, lon)]
    # a short step outside between two port positions is still the same port visit
    was_in = [i for i in range(n) if port[i]]
    for i, j in zip(was_in, was_in[1:]):
        if j > i + 1 and t[j] - t[i] < c["min_hours_outside"] * H:
            port[i:j] = [True] * (j - i)
    next_in, nxt = [None] * n, None           # time of the next port position after each position
    for i in range(n - 1, -1, -1):
        next_in[i] = nxt
        if port[i]:
            nxt = t[i]

    out, i = [], 0
    while i < n:
        if port[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not port[j + 1] and t[j + 1] - t[j] <= long_gap:
            j += 1
        trip = dict(start=t[i], last=t[j], end=t[j], arrival=None, arrival_gap_min=None, fixes=j - i + 1, drop=False,
                    start_type="first_seen" if i == 0 else "left_port" if port[i - 1] else "after_gap")
        gap = t[j + 1] - t[j] if j + 1 < n else None
        if gap is not None and port[j + 1] and gap <= follow:
            trip.update(label="arrived", end=t[j + 1], arrival_gap_min=round(gap / 60, 1))
            if gap > c["max_arrival_gap_minutes"] * 60:
                trip.update(drop=True, reason="arrived during a gap too long to estimate the time")
            else:
                f = crossing((lat[j], lon[j]), (lat[j + 1], lon[j + 1]), poly)
                trip["arrival"] = trip["end"] = round(t[j] + f * gap)
                trip["reason"] = ("entered during a reporting gap, time estimated"
                                  if gap > c["reporting_gap_minutes"] * 60 else "entered port area")
        elif next_in[j] is not None and next_in[j] - t[j] <= follow:
            trip.update(label="unknown", reason="lost in a long gap, seen again, then entered port")
        elif t[j] + follow <= data_end:
            trip.update(label="did_not_arrive", reason=f"signal ended outside, not in port within {c['follow_up_hours']} h")
        else:
            trip.update(label="unknown", reason="data ended before the outcome was known")
        if trip["fixes"] < c["min_fixes"] and not trip["drop"]:
            trip.update(drop=True, reason="too few positions")
        out.append(trip)
        i = j + 1
    return out


# ---------- split ----------

def set_of(ts, cfg):
    """Set name for a UTC timestamp; None after the last test week."""
    day0 = datetime.combine(cfg["download"]["start"], time(), timezone.utc).timestamp()
    week = int((ts - day0) // (7 * 24 * H)) + 1
    return next((s for s, (a, b) in cfg["split"].items() if a <= week <= b), None)


def assign_set(trip, cfg):
    """A trip belongs to the week it starts in, so it can only be in one set.

    Training trips must also finish in training. Validation and test trips may finish later: their
    prediction points stop at the end of their own weeks (features.py) and later data only gives the label.
    """
    a = set_of(trip["start"], cfg)
    if a is None:
        return "dropped", "starts in the extra days"
    if a == "train" and set_of(trip["end"], cfg) != "train":
        return "dropped", "crosses a split boundary"
    if trip["drop"]:
        return "dropped", trip["reason"]
    return a, trip["reason"]


# ---------- run ----------

def load_clean(files, cfg=CFG):
    """Read daily files, remove duplicates and jumps. Returns the clean rows and counts per day."""
    df = duckdb.sql(f"select mmsi, ts, lat, lon, sog from read_parquet({files}) order by all").df()
    df["t"] = df.ts.astype("datetime64[s]").astype("int64")
    df["dup"] = df.duplicated(["mmsi", "t"])
    d = df[~df.dup]
    keep = []
    for _, g in d.groupby("mmsi", sort=False):
        k = drop_jumps(g.t.tolist(), g.lat.tolist(), g.lon.tolist(), cfg["clean"])
        keep.extend(g.index[k])
    df["kept"] = False
    df.loc[keep, "kept"] = True
    counts = df.groupby(df.t // 86400 * 86400).agg(rows=("t", "size"), duplicates=("dup", "sum"), kept=("kept", "sum"))
    counts["jumps"] = counts.rows - counts.duplicates - counts.kept
    return df[df.kept].drop(columns=["dup", "kept"]), counts


def day_files(cfg=CFG, last_week=None):
    d = cfg["download"]
    n = last_week * 7 if last_week else d["weeks"] * 7 + d["extra_days"]
    files = [ROOT / f"data/daily/{d['start'] + timedelta(days=i)}.parquet" for i in range(n)]
    missing = [f.stem for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"STOP: missing days {missing}")
    return [f.as_posix() for f in files]


def build_trips(df, cfg=CFG):
    end = int(df.t.max())
    rows = []
    for m, g in df.groupby("mmsi", sort=False):
        for k in ship_trips(g.t.tolist(), g.lat.tolist(), g.lon.tolist(), end, cfg["area"]["polygon"], cfg["trips"]):
            k["set"], k["reason"] = assign_set(k, cfg)
            rows.append(dict(mmsi=m, **k))
    T = pd.DataFrame(rows).sort_values(["start", "mmsi"]).reset_index(drop=True)
    T.insert(0, "trip_id", T.index + 1)
    T["hours_visible"] = ((T.arrival - T.start) / H).round(2)
    return T


def main():
    files = day_files()
    df, counts = load_clean(files)
    counts["set"] = [set_of(t, CFG) for t in counts.index]
    clean = ROOT / "data/clean.parquet"
    duckdb.sql(f"""select distinct on (mmsi, ts) * from read_parquet({files}) semi join df using (mmsi, ts, lat, lon)
        order by mmsi, ts""").write_parquet(clean.as_posix(), compression="zstd")
    n = duckdb.sql(f"select count(*) from read_parquet('{clean.as_posix()}')").fetchall()[0][0]
    if n != len(df):
        raise SystemExit(f"STOP: clean file has {n} rows, expected {len(df)}")
    T = build_trips(df)
    out = T.drop(columns=["drop", "end"])
    for c in ("start", "last", "arrival"):
        out[c] = pd.to_datetime(out[c], unit="s")
    out.to_csv(ROOT / "data/trips.csv", index=False)

    print(f"days loaded: {len(counts)}")
    print("\nCLEANING (test weeks and extra days withheld)")
    c = counts.groupby("set")[["rows", "duplicates", "jumps", "kept"]].sum().reindex(["train", "validate"])
    print(c.to_string())
    print("\nTRIPS PER SET AND LABEL")
    print(T[T.set.isin(["train", "validate"])].groupby(["set", "label"]).size().unstack(fill_value=0).to_string())
    print("test: trips =", int((T.set == "test").sum()), "(labels withheld)")
    print("\nREASONS, train and validate")
    print(T[T.set.isin(["train", "validate"])].groupby(["set", "label", "reason"]).size().to_string())
    print("\nDROPPED TRIPS that start in train or validation weeks")
    d = T[(T.set == "dropped") & T.start.map(lambda x: set_of(x, CFG)).isin(["train", "validate"])]
    print(d.assign(starts_in=d.start.map(lambda x: set_of(x, CFG))).groupby(["starts_in", "reason"]).size().to_string())
    a = T[(T.set == "train") & (T.label == "arrived")]
    print("\nHOURS VISIBLE BEFORE ARRIVAL, training only")
    print(a.groupby("start_type").hours_visible.describe(percentiles=[.1, .5, .9]).round(1).to_string())
    print(a.hours_visible.describe(percentiles=[.1, .5, .9]).round(1).to_string())


if __name__ == "__main__":
    main()
