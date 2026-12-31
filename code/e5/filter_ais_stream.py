#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stream-filter one NOAA AIS day into a small 30 s Puget Sound CSV.

Pure stdlib (the cluster env has no pandas).  The daily zip is ~313 MB and
contains ~8.3M rows; we only keep one box/time window and resample to 30 s.
"""

import argparse
import csv
import datetime as dt
import io
import os
import zipfile
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--member", default="AIS_2023_06_15.csv")
    ap.add_argument("--out", default="ais_puget_30s.csv")
    ap.add_argument("--t0", default="2023-06-15T12:00:00")
    ap.add_argument("--t1", default="2023-06-15T18:00:00")
    ap.add_argument("--lat", nargs=2, type=float, default=[47.0, 48.5])
    ap.add_argument("--lon", nargs=2, type=float, default=[-123.5, -122.0])
    ap.add_argument("--min-fix", type=int, default=8)
    args = ap.parse_args()

    t0 = dt.datetime.fromisoformat(args.t0)
    t1 = dt.datetime.fromisoformat(args.t1)
    lo_lat, hi_lat = args.lat
    lo_lon, hi_lon = args.lon

    latest = {}  # (mmsi, 30s bucket) -> row
    n_rows = n_kept = 0
    with zipfile.ZipFile(args.zip) as zf:
        with zf.open(args.member) as fh:
            text = io.TextIOWrapper(fh, encoding="utf-8", errors="ignore")
            reader = csv.DictReader(text)
            for row in reader:
                n_rows += 1
                ts = row["BaseDateTime"]
                if not (args.t0 <= ts < args.t1):
                    continue
                try:
                    lat = float(row["LAT"])
                    lon = float(row["LON"])
                except (TypeError, ValueError):
                    continue
                if not (lo_lat <= lat <= hi_lat and lo_lon <= lon <= hi_lon):
                    continue
                try:
                    t = dt.datetime.fromisoformat(ts)
                except ValueError:
                    continue
                if not (t0 <= t < t1):
                    continue
                bucket = int((t - dt.datetime(1970, 1, 1)).total_seconds() // 30)
                snapped = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=bucket * 30)
                mmsi = row["MMSI"]
                latest[(mmsi, bucket)] = (
                    mmsi,
                    snapped.strftime("%Y-%m-%dT%H:%M:%S"),
                    row["LAT"],
                    row["LON"],
                    row["SOG"],
                    row["COG"],
                )
                n_kept += 1
                if n_rows % 1000000 == 0:
                    print(f"  scanned {n_rows:,} kept {n_kept:,}", flush=True)

    by_vessel = defaultdict(list)
    for (mmsi, bucket), row in latest.items():
        by_vessel[mmsi].append((bucket, row))
    good = {m for m, rows in by_vessel.items() if len(rows) >= args.min_fix}

    out_rows = []
    for mmsi in good:
        for bucket, row in sorted(by_vessel[mmsi]):
            out_rows.append(row)
    out_rows.sort(key=lambda r: (r[0], r[1]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
        w.writerows(out_rows)
    print(f"scanned {n_rows:,}; kept {n_kept:,}; vessels >= {args.min_fix} fixes: {len(good)}; "
          f"rows {len(out_rows):,}; wrote {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
