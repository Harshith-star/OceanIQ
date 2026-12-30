"""3-day feasibility check: data quality, ship identity, jumps and message gaps.

Usage: python feasibility/checks.py data|id|jump|gap
"""
import sys
from pathlib import Path

import duckdb

DATA = (Path.home() / "OceanIQ_raw/feasibility").as_posix()
P, which = DATA, sys.argv[1]
c = duckdb.connect(); c.sql("set threads=6; set memory_limit='6GB'; set preserve_insertion_order=false")
c.sql(f"set temp_directory='{P}/tmp_{which}'"); c.sql(f"create view a as select * from '{P}/d*.parquet'")
def show(t, q): print("\n--", t); r = c.sql(q); print(r.df().to_string(index=False))
HAV = "2*6371.0088*asin(sqrt(least(1,sin(radians(lat-plat)/2)^2+cos(radians(lat))*cos(radians(plat))*sin(radians(lon-plon)/2)^2)))"
if which == "data":
    show("rows/day", "select ts::date d, count(*) n, count(distinct mmsi) mmsi, min(ts) a, max(ts) b from a group by all order by 1")
    show("nulls %, all rows", """select count(*) n, sum(badcast::int) badcast, """ + ",".join(
      f"round(100*avg(({x} is null)::int),2) {x}" for x in "mmsi ts lon lat sog cog heading vessel_name imo call_sign vtype status length width draft cargo transceiver".split()) + " from a")
    show("nulls %, cargo+tanker rows", """select count(*) n, """ + ",".join(
      f"round(100*avg(({x} is null)::int),2) {x}" for x in "sog cog heading vessel_name imo status length draft".split()) + " from a where vtype between 70 and 89")
    show("range problems", """select sum((abs(lat)>90 or abs(lon)>180)::int) bad_pos, sum((lat=0 and lon=0)::int) zero_pos, sum((sog>=102.2)::int) sog_na,
      sum((sog>40)::int) sog_gt40, sum((cog>=360)::int) cog_na, sum((heading>=360)::int) hdg_na, sum((lat not between 5 and 75 or lon between -60 and 130)::int) outside_us from a""")
    show("duplicates", """select sum(n-1) dup_mmsi_ts, round(100*sum(n-1)/sum(n),3) pct, sum((n>1 and np>1)::int) same_time_diff_pos from
      (select mmsi,ts,count(*) n, count(distinct (lon,lat)) np from a group by all)""")
    show("hours with low volume", "select date_trunc('hour',ts) h, count(*) n from a group by 1 order by n limit 4")
if which == "id":
    c.sql("""create table m as select mmsi, any_value(mmsi_raw) raw, count(*) n, count(distinct nullif(upper(trim(vessel_name)),'')) names,
      count(distinct case when regexp_matches(imo,'^IMO[0-9]{7}$') and imo<>'IMO0000000' then imo end) imos, mode(vtype) vt, max(transceiver) cls from a group by 1""")
    ok = "(length(raw)=9 and mmsi//1000000 between 201 and 775 and mmsi%111111111<>0 and mmsi not in (123456789,234567890,345678901))"
    for nm, w in (("ALL","true"),("CARGO+TANKER","vt between 70 and 89")):
        show(f"MMSI {nm}", f"""select count(*) mmsis, sum((not {ok})::int) invalid, round(100*avg((not {ok})::int),2) pct_invalid,
          round(100*sum(case when not {ok} then n end)/sum(n),2) pct_rows_invalid, sum((length(raw)<>9)::int) not9,
          sum((names>1)::int) multi_name, round(100*avg((names>1)::int),2) pct_mn, sum((imos>1)::int) multi_imo, round(100*avg((imos>1)::int),2) pct_mi,
          sum((names>1 or imos>1)::int) either from m where {w}""")
    show("invalid prefixes", f"select left(raw,2) p, count(*) mmsis, sum(n) nrows from m where not {ok} group by 1 order by 2 desc limit 8")
    show("examples multi", "select mmsi, names, imos, vt, n from m where vt between 70 and 89 and (names>1 or imos>1) order by names+imos desc limit 8")
    d="cast(substr(imo,{},1) as int)"
    show("IMO, cargo+tanker", f"""with i as (select distinct mmsi, imo from a where vtype between 70 and 89 and imo is not null)
      select count(*) pairs, sum((not regexp_matches(imo,'^IMO[0-9]{{7}}$'))::int) bad_format,
      sum((regexp_matches(imo,'^IMO[0-9]{{7}}$') and ({'+'.join(f"coalesce(try_cast(substr(imo,{4+k},1) as int),0)*{7-k}" for k in range(6))})%10 <> try_cast(right(imo,1) as int))::int) bad_checkdigit,
      (select count(*) from (select imo from i where imo<>'IMO0000000' group by 1 having count(distinct mmsi)>1)) imo_with_multi_mmsi from i""")
if which in ("jump", "gap"):
    c.sql(f"""create table s as select * , date_diff('second',pts,ts) dt from (select mmsi, ts, lat, lon, vt, sog,
       lag(ts) over w pts, lag(lat) over w plat, lag(lon) over w plon
       from (select distinct on (mmsi,ts) mmsi,ts,lat,lon,sog from a order by mmsi,ts,lat,lon) join (select mmsi, mode(vtype) vt from a group by 1) using(mmsi)
       {"where vt between 70 and 89" if which=="gap" else ""} window w as (partition by mmsi order by ts))""")
if which == "jump":
    c.sql(f"create table j as select *, {HAV} km from s where pts is not null")
    for nm,w in (("ALL","true"),("CARGO+TANKER","vt between 70 and 89")):
        show(f"jumps {nm}: implied speed > 60 kn and > 1 km", f"""select count(*) steps, sum(x::int) jumps, round(100*avg(x::int),4) pct, count(distinct case when x then mmsi end) mmsis,
          round(100.0*count(distinct case when x then mmsi end)/count(distinct mmsi),2) pct_mmsis, max(case when x then km end) max_km,
          count(distinct case when x and km>50 then mmsi end) mmsis_gt50km from (select *, km>1 and km/1.852/(greatest(dt,1)/3600.0)>60 x from j where {w})""")
if which == "gap":
    show("gap between messages, cargo+tanker (minutes)", """select count(distinct mmsi) vessels, count(dt) gaps, median(dt)/60 med, quantile_cont(dt,.95)/60 p95, quantile_cont(dt,.99)/60 p99, max(dt)/60 mx from s""")
    show("same, moving (sog>1)", "select median(dt)/60 med, quantile_cont(dt,.95)/60 p95 from s where sog>1")
    show("daily tracks (one ship, one day)", """select count(*) tracks, sum((g>3600)::int) gap_gt1h, round(100*avg((g>3600)::int),1) pct from
      (select mmsi, ts::date d, max(case when pts::date=ts::date then dt end) g from s group by all)""")
    show("3-day tracks (one ship)", "select count(*) tracks, sum((g>3600)::int) gap_gt1h, round(100*avg((g>3600)::int),1) pct from (select mmsi, max(dt) g from s group by 1)")
    show("across midnight", """with d as (select mmsi, ts::date d, min(ts) a, max(ts) b from s group by all)
      select x.d as day, count(*) seen_that_day, count(y.mmsi) seen_next_day, sum((date_diff('second',x.b,y.a)<=3600)::int) continue_within_1h,
      round(100*sum((date_diff('second',x.b,y.a)<=3600)::int)/count(*),1) pct from d x left join d y on y.mmsi=x.mmsi and y.d=x.d+1 where x.d<'2025-06-12' group by 1 order by 1""")
