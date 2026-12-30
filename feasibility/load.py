"""3-day feasibility check (10-12 June 2025): one raw NOAA file to Parquet, all ships.

Usage: python feasibility/load.py <folder with raw .csv.zst files> <day: 10, 11 or 12>
"""
import sys
import time
from pathlib import Path

import duckdb

DATA = (Path.home() / "OceanIQ_raw/feasibility").as_posix()
raw, day, out = sys.argv[1], sys.argv[2], DATA
Path(out).mkdir(parents=True, exist_ok=True)
t = time.time()
c = duckdb.connect(); c.sql("set threads=6; set memory_limit='5GB'; set preserve_insertion_order=false")
c.sql(f"set temp_directory='{out}/tmp{day}'")
c.sql(f"""copy (select try_cast(mmsi as bigint) mmsi, mmsi mmsi_raw, try_cast(base_date_time as timestamp) ts,
 try_cast(longitude as double) lon, try_cast(latitude as double) lat, try_cast(sog as double) sog, try_cast(cog as double) cog,
 try_cast(heading as double) heading, vessel_name, imo, call_sign, try_cast(vessel_type as int) vtype, try_cast(status as int) status,
 try_cast(length as double) length, try_cast(width as double) width, try_cast(draft as double) draft, try_cast(cargo as int) cargo, transceiver,
 (sog is not null and try_cast(sog as double) is null) or (status is not null and try_cast(status as int) is null)
  or (vessel_type is not null and try_cast(vessel_type as int) is null) badcast
 from read_csv('{raw}/ais-2025-06-{day}.csv.zst', all_varchar=true, header=true)) to '{out}/d{day}.parquet' (format parquet, compression zstd)""")
print(day, c.sql(f"select count(*) from '{out}/d{day}.parquet'").fetchall()[0][0], "rows", round(time.time()-t), "s")
