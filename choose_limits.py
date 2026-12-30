"""Evidence for the gap limits, from training weeks 1-5 only. Prints tables; the choice goes in config.toml."""
import numpy as np
import pandas as pd

from trips import CFG, H, crossing, day_files, inside, km, load_clean

df, _ = load_clean(day_files(last_week=CFG["split"]["train"][1]))
poly = CFG["area"]["polygon"]
gaps, entries = [], []
for _, g in df.groupby("mmsi", sort=False):
    t, y, x, s = (g[c].tolist() for c in ("t", "lat", "lon", "sog"))
    near = [33.5 < a < 33.85 and -118.35 < b < -118.05 and inside(a, b, poly) for a, b in zip(y, x)]
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        if dt > 600 and not near[i] and s[i] > 5:
            gaps.append((dt / H, km(y[i], x[i], y[i + 1], x[i + 1]) / 1.852 / (dt / H) / s[i]))
        if not near[i] and near[i + 1] and dt <= 180 and i > 0:
            entries.append((g.iloc[i - 200 if i > 200 else 0:i + 200][["t", "lat", "lon"]].to_numpy(),
                            t[i] + crossing((y[i], x[i]), (y[i + 1], x[i + 1]), poly) * dt))

G = pd.DataFrame(gaps, columns=["hours", "ratio"])
G["bin"] = pd.cut(G.hours, [1/6, .5, 1, 2, 3, 4, 6, 8, 12, 24, 48, 96, 1000])
G["kept_sailing"] = G.ratio > .7
print("Gaps over 10 min while under way outside the port area.")
print("kept_sailing = straight-line speed across the gap is over 70% of the speed before it.")
r = G.groupby("bin", observed=True).agg(gaps=("hours", "size"), median_speed_ratio=("ratio", "median"), kept_sailing=("kept_sailing", "mean"))
print(r.round(2).to_string())

rng = np.random.default_rng(0)
print(f"\nError when a gap is cut around {len(entries)} well-observed entries and the time is estimated (minutes)")
for w in (15, 30, 60, 90, 120, 180, 240):
    err = []
    for a, true in entries:
        lo = true - rng.uniform(0, w * 60)
        k = a[(a[:, 0] <= lo) | (a[:, 0] >= lo + w * 60)]
        b, c = k[k[:, 0] <= lo], k[k[:, 0] >= lo + w * 60]
        if len(b) and len(c) and not inside(b[-1, 1], b[-1, 2], poly) and inside(c[0, 1], c[0, 2], poly):
            dt = c[0, 0] - b[-1, 0]
            err.append(abs(b[-1, 0] + crossing(b[-1, 1:], c[0, 1:], poly) * dt - true) / 60)
    print(f"  gap {w:3d} min: n={len(err):3d} median {np.median(err):5.1f}  p90 {np.percentile(err, 90):5.1f}")
