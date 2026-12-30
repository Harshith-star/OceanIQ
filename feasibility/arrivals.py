"""Arrival definitions (a) port area, (b) anchor stop, (c) berth stop, from position, speed and status only.

3-day feasibility check. These hand-drawn areas are NOT used by the project; see [area] in config.toml.
"""
import sys, time, pickle, math
from bisect import bisect_right
from pathlib import Path
import duckdb, numpy as np, pandas as pd
DATA = (Path.home() / "OceanIQ_raw/feasibility").as_posix()
P = O = DATA; T0 = time.time()
H = 3600
AREA = {"LA/LB": lambda y, x: 33.59 <= y <= 33.80 and -118.30 <= x <= -118.00,
        "Houston": lambda y, x: (28.95 <= y <= 29.30 and -94.85 <= x <= -94.35) or (29.30 < y <= 29.80 and -95.32 <= x <= -94.35),
        "New York": lambda y, x: 40.36 <= y <= 40.95 and -74.28 <= x <= -73.55 and not (x > -73.90 and y > 40.60)}
BERTH = {"LA/LB": lambda y, x: (x < -118.238 and y > 33.72) or (-118.238 <= x < -118.205 and y > 33.7425) or (-118.205 <= x < -118.18 and y > 33.736),
         "Houston": lambda y, x: y > 29.59 and x < -94.93,
         "New York": lambda y, x: (x < -74.075 and y > 40.48) or y > 40.657}
OTHER = lambda y, x: (29.295 < y < 29.325 and -94.85 < x < -94.77) or (29.34 < y < 29.39 and -94.94 < x < -94.87)  # Galveston, Texas City
REF = {"LA/LB": (33.74, -118.21), "Houston": (29.68, -95.00), "New York": (40.67, -74.14)}

def hav(a, b, c, d):
    p = math.pi / 180
    return 12742 * math.asin(math.sqrt(min(1, math.sin((c-a)*p/2)**2 + math.cos(a*p)*math.cos(c*p)*math.sin((d-b)*p/2)**2)))

def clean(t, y, x):
    """Causal filter: drop fixes needing >40 kn from the last kept fix; reset after 5 agreeing rejects over 10 min."""
    keep, rej = [0], []
    for i in range(1, len(t)):
        k = keep[-1]; d = hav(y[k], x[k], y[i], x[i])
        if d < 1 or d/1.852/(max(t[i]-t[k], 1)/H) <= 40: keep.append(i); rej = []; continue
        if rej:
            r = rej[-1]; d = hav(y[r], x[r], y[i], x[i])
            if not (d < 1 or d/1.852/(max(t[i]-t[r], 1)/H) <= 40): rej = []
        rej.append(i)
        if len(rej) >= 5 and t[i]-t[rej[0]] >= 600: keep += [i]; rej = []
    return keep

c = duckdb.connect(); c.sql("set threads=6; set memory_limit='5GB'")
df = c.sql(f"""select mmsi, epoch(ts)::bigint t, lat, lon, coalesce(sog,-1) sog, coalesce(status,-1) st, length, vessel_name from
  (select distinct on (mmsi,ts) * from '{P}/d*.parquet' where vtype between 70 and 89 order by mmsi,ts,lat,lon) order by mmsi, t""").df()
start, end = int(df.t.min()), int(df.t.max())
ev, tracks, nrej, ntot, stale, big = [], {}, 0, 0, 0, 0
for m, g in df.groupby("mmsi", sort=False):
    t, y, x, s, st = (g[k].tolist() for k in ("t", "lat", "lon", "sog", "st"))
    keep = clean(t, y, x); ntot += len(t); nrej += len(t)-len(keep)
    ks = set(keep); kt = [t[i] for i in keep]
    for i in range(len(t)):                      # are rejected fixes the ship's own older positions?
        if i not in ks:
            big += 1; j = bisect_right(kt, t[i]-300)
            near = any(hav(y[k], x[k], y[i], x[i]) < 3 for k in keep[max(0, j-600):j])
            stale += near
    L = g.length.iloc[0]
    t, y, x, s, st = ([v[i] for i in keep] for v in (t, y, x, s, st))
    n = len(t)
    for port in AREA:
        A = [AREA[port](a, b) for a, b in zip(y, x)]
        if not any(A): continue
        # stops: speed <=0.5 kn starts, >1 kn or a 1 h gap ends, at least 30 min
        stops, i = [], 0
        while i < n:
            if A[i] and 0 <= s[i] <= .5:
                j = i
                while j+1 < n and A[j+1] and s[j+1] <= 1 and t[j+1]-t[j] <= H: j += 1
                if t[j]-t[i] >= 1800:
                    yy, xx = np.median(y[i:j+1]), np.median(x[i:j+1]); f1 = np.mean([q == 1 for q in st[i:j+1]])
                    kind = "other" if port == "Houston" and OTHER(yy, xx) and f1 < .5 else "berth" if BERTH[port](yy, xx) and f1 < .5 else "anchor"
                    mode = max(set(st[i:j+1]), key=st[i:j+1].count)
                    stops.append((t[i], t[j], kind, i, mode))
                i = j+1
            else: i += 1
        ins = [i for i in range(n) if A[i]]
        # visits: split when the ship is away from the area for 6 h or more
        visits, a = [], ins[0]
        for p, q in zip(ins, ins[1:]):
            if t[q]-t[p] >= 6*H and any(not A[k] for k in range(p, q)): visits.append((a, p)); a = q
        visits.append((a, ins[-1]))
        for a, b in visits:
            seen_out = a > 0 and not A[a-1] and t[a]-t[a-1] <= 6*H
            k = a                                 # start of the continuous track (no gap over 6 h)
            while k > 0 and t[k]-t[k-1] <= 6*H: k -= 1
            sv = [q for q in stops if t[a] <= q[0] <= t[b]]
            be = next((q for q in sv if q[2] == "berth"), None); an = next((q for q in sv if q[2] == "anchor" and (be is None or q[0] < be[0])), None)
            ot = next((q for q in sv if q[2] == "other"), None)
            if be and not seen_out and be[3]-a < 5: be_new = False   # already at berth when first seen
            else: be_new = be is not None
            ev.append(dict(port=port, mmsi=m, length=L, entry=t[a] if seen_out else None, t_in=t[a], last_in=t[b], t0=t[k], first_out=not A[k],
                km0=hav(y[k], x[k], *REF[port]), anchor=an[0] if an and (seen_out or an[3]-a >= 5) else None, anchor_any=an is not None,
                berth=be[0] if be_new else None, berth_status=be[4] if be else None, berth_any=be is not None, other=ot[0] if ot else None))
            if be_new and seen_out: tracks[(port, m, t[a])] = (t[k:], y[k:], x[k:], s[k:], st[k:], g.vessel_name.iloc[0])
E_ = pd.DataFrame(ev); pickle.dump((E_, tracks, start, end), open(f"{O}/ev.pkl", "wb"))
print(f"cleaning: {nrej} of {ntot} fixes rejected ({100*nrej/ntot:.2f}%); {100*stale/max(big,1):.0f}% of them lie within 3 km of the same ship's older track")
print("events", len(E_), "seconds", round(time.time()-T0))

# ---------- report ----------
E, tr = E_, tracks
H=3600; pd.set_option("display.width",220); pd.set_option("display.max_columns",40)
q=lambda s:"n=0" if len(s)==0 else f"{s.median():.1f} [{s.quantile(.1):.1f}-{s.quantile(.9):.1f}]"
for nm,D in (("ALL SIZES",E),(">=100 m",E[E.length>=100])):
    print("\n=====",nm); rows=[]
    for p,g in D.groupby("port",sort=False):
        for d in ("entry","anchor","berth"):
            a=g[g[d].notna()]; f=a[a.first_out]; hrs=(f[d]-f.t0)/H; d3=f[f[d]>=start+48*H]; h3=(d3[d]-d3.t0)/H
            rows.append(dict(port=p,defn=d,arrivals=len(a),per_day=round(len(a)/3,1),entry_also_seen=int(a.entry.notna().sum()),first_seen_outside=len(f),km_first_seen=q(f.km0),hrs_visible=q(hrs),
              start_censored=int((f.t0<start+H).sum()),day3_n=len(d3),day3_hrs=q(h3),day3_ge6h=f"{100*(h3>=6).mean():.0f}%",day3_ge12h=f"{100*(h3>=12).mean():.0f}%",day3_ge24h=f"{100*(h3>=24).mean():.0f}%"))
    print(pd.DataFrame(rows).to_string(index=False))
D=E[E.length>=100]
print("\n===== what happened after an observed entry (>=100 m)")
for p,g in D[D.entry.notna()].groupby("port",sort=False):
    o=np.where(g.berth.notna(),"berth",np.where(g.other.notna(),"Galveston/Texas City berth",np.where(g.anchor_any,"anchored, no berth in window",np.where(g.last_in>=end-H,"still moving at end of data","left or lost, no stop"))))
    print(p,pd.Series(o).value_counts().to_dict())
    b=g[g.berth.notna()]; v=(b.berth-b.entry)/H; w=b.anchor.notna()
    print("   hours entry->berth: direct",q(v[~w]),"n",(~w).sum(),"| anchored first",q(v[w]),"n",w.sum())
    print("   entries by day",pd.to_datetime(g.entry,unit="s").dt.day.value_counts().sort_index().to_dict())
print("\nships already inside at first sight (not counted as arrivals)",D[D.entry.isna()].groupby("port").size().to_dict())
b=D[D.berth_any]; print("status most often sent during berth stop:",b.groupby("port").berth_status.value_counts().unstack(fill_value=0).to_string())
