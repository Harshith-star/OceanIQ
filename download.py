"""Download NOAA AIS one day at a time and keep only the ships we need.

Each day: download, verify MD5, filter, save Parquet, delete the raw file, record it in
data/manifest.csv. Run again to resume. Stops at the first day that fails, or if disk is low.
"""
import base64
import csv
import hashlib
import os
import shutil
import sys
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import duckdb

ROOT = Path(__file__).parent
CFG = tomllib.loads((ROOT / "config.toml").read_text())
D, S = CFG["download"], CFG["ships"]
RAW = Path(D["raw_dir"]).expanduser()
DAILY, MANIFEST = ROOT / "data/daily", ROOT / "data/manifest.csv"
FIELDS = ["date", "file", "bytes", "md5", "rows_raw", "rows_kept", "parquet_bytes", "tries", "seconds", "status"]
CHUNK = 4_000_000


def days():
    n = D["weeks"] * 7 + D["extra_days"]
    return [D["start"] + timedelta(days=i) for i in range(n)]


def check_disk(needed=0):
    free = min(shutil.disk_usage(p).free for p in (ROOT, RAW))
    if free - needed < D["min_free_gb"] * 1e9:
        sys.exit(f"STOP: {free/1e9:.1f} GB free; {needed/1e9:.1f} GB more would go below {D['min_free_gb']} GB")


def head(url):
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"]), r.headers["Content-MD5"]


def md5(path):
    with open(path, "rb") as f:
        return base64.b64encode(hashlib.file_digest(f, "md5").digest()).decode()


def fetch(url, path, size, done):
    """Fetch the missing chunks. `done` survives a failed try, so the next try carries on."""
    if not path.exists() or path.stat().st_size != size:
        done.clear()
        with open(path, "wb") as f:
            f.truncate(size)

    def get(a):
        b = min(a + CHUNK, size) - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if len(data) != b - a + 1:
            raise OSError(f"short read at byte {a}")
        with open(path, "r+b") as f:
            f.seek(a)
            f.write(data)
        done.add(a)

    with ThreadPoolExecutor(D["connections"]) as ex:
        jobs = [ex.submit(get, a) for a in range(0, size, CHUNK) if a not in done]
    for j in jobs:
        j.result()


def keep_ships(raw, out):
    """Filter one raw file to Parquet. Returns raw and kept row counts."""
    lat, lon = S["port"]
    lo, hi = S["vessel_types"]
    c = duckdb.connect()
    c.execute("set threads=6; set memory_limit='4GB'")
    c.execute(f"create view raw as select * from read_csv('{raw.as_posix()}', header=true, all_varchar=true)")
    tmp = out.with_suffix(".tmp")
    c.execute(f"""copy (
        select * from (
          select mmsi::bigint mmsi, base_date_time::timestamp ts, latitude::double lat, longitude::double lon,
            sog::float sog, cog::float cog, heading::float heading, status::int status, draft::float draft,
            vessel_name, imo, vessel_type::int vessel_type, length::float length, width::float width
          from raw where vessel_type::int between {lo} and {hi} and length::float >= {S['min_length_m']})
        where 12742 * asin(sqrt(sin(radians(lat - ({lat})) / 2)^2
          + cos(radians(lat)) * cos(radians({lat})) * sin(radians(lon - ({lon})) / 2)^2)) <= {S['max_km']}
        order by mmsi, ts, lat, lon) to '{tmp.as_posix()}' (format parquet, compression zstd)""")
    counts = [c.execute(q).fetchall()[0][0] for q in
              ("select count(*) from raw", f"select count(*) from read_parquet('{tmp.as_posix()}')")]
    c.close()
    os.replace(tmp, out)
    return counts


def read_manifest():
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="") as f:
        return {r["date"]: r for r in csv.DictReader(f)}


def write_manifest(rows):
    tmp = MANIFEST.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(tmp, MANIFEST)


def one_day(day, rows):
    name = f"ais-{day}.csv.zst"
    raw, out = RAW / name, DAILY / f"{day}.parquet"
    t0, done, error = time.time(), set(), None
    for attempt in range(1, D["tries"] + 1):
        try:
            size, want = head(D["base_url"] + name)
            if not want:
                raise OSError("server gave no checksum")
            if not (raw.exists() and raw.stat().st_size == size and md5(raw) == want):
                check_disk(size)
                fetch(D["base_url"] + name, raw, size, done)
                if md5(raw) != want:
                    done.clear()
                    raise OSError("checksum mismatch")
            n_raw, n_kept = keep_ships(raw, out)
            if not n_kept:
                raise ValueError("no rows kept")
            raw.unlink()
            rows[str(day)] = dict(date=day, file=name, bytes=size, md5=want, rows_raw=n_raw, rows_kept=n_kept,
                                  parquet_bytes=out.stat().st_size, tries=attempt, seconds=round(time.time() - t0),
                                  status="ok")
            write_manifest(rows)
            return
        except Exception as e:
            error = e
            print(f"{day} try {attempt} failed: {type(e).__name__}: {e}", flush=True)
            if attempt < D["tries"]:
                time.sleep(30 * attempt)
    rows[str(day)] = dict(date=day, file=name, tries=D["tries"], status=f"failed: {error}")
    write_manifest(rows)
    sys.exit(f"STOP: {day} failed after {D['tries']} tries: {error}")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    DAILY.mkdir(parents=True, exist_ok=True)
    rows, todo = read_manifest(), days()
    for i, day in enumerate(todo, 1):
        r = rows.get(str(day))
        if r and r["status"] == "ok" and (DAILY / f"{day}.parquet").exists():
            continue
        check_disk()
        one_day(day, rows)
        r = rows[str(day)]
        print(f"{i}/{len(todo)} {day} ok, {r['tries']} tries, {r['seconds']} s", flush=True)
    print("ALL DAYS OK")


if __name__ == "__main__":
    main()
