#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Cut a usable E0 dataset out of one NOAA MarineCadastre AIS day.

The raw daily file is ~330 MB zipped and ~10M rows for all US waters.  E0 only
needs: one coastal box, one time window, and a uniform 30 s sampling grid
(the scene builder assumes uniform frames).

    python filter_ais.py --zip D:\ais\AIS_2023_06_15.zip
    python filter_ais.py --zip ... --lat 57.8 59.0 --lon -135.5 -133.0

Output columns match what e0_calib.load_ais expects:
    MMSI, BaseDateTime, LAT, LON, SOG, COG
"""

import argparse
import os

import pandas as pd

COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default=r"D:\ais\ais_juneau_30s.csv")
    ap.add_argument("--lat", nargs=2, type=float, default=[57.8, 59.0],
                    help="south north")
    ap.add_argument("--lon", nargs=2, type=float, default=[-135.5, -133.0],
                    help="west east")
    ap.add_argument("--t0", default="2023-06-15 12:00:00")
    ap.add_argument("--t1", default="2023-06-15 18:00:00")
    ap.add_argument("--min-fix", type=int, default=80,
                    help="drop vessels with fewer samples than this")
    args = ap.parse_args()

    t0 = pd.Timestamp(args.t0)
    t1 = pd.Timestamp(args.t1)
    keep = []
    total = 0
    print("reading zip in chunks ...")
    reader = pd.read_csv(args.zip, compression="zip", usecols=COLS,
                         chunksize=1_000_000, low_memory=False)
    for i, ch in enumerate(reader):
        total += len(ch)
        ch["BaseDateTime"] = pd.to_datetime(ch["BaseDateTime"], errors="coerce")
        ch = ch.dropna(subset=["BaseDateTime", "LAT", "LON"])
        m = (
            ch["LAT"].between(*args.lat)
            & ch["LON"].between(*args.lon)
            & ch["BaseDateTime"].between(t0, t1)
        )
        sub = ch[m]
        keep.append(sub)
        print(f"  chunk {i}: {len(ch):>9,} rows -> kept {len(sub):>7,}")

    if not keep:
        raise SystemExit("nothing matched -- widen the box or the window")

    df = pd.concat(keep, ignore_index=True)
    print(f"total {total:,} rows, box+time subset {len(df):,}")

    # resample onto a 30 s grid: one fix per vessel per bucket (last wins),
    # and SNAP the timestamp to the bucket so all vessels share the grid
    df = df.sort_values(["MMSI", "BaseDateTime"])
    epoch = (df["BaseDateTime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    df = df.assign(_bucket=(epoch // 30 * 30).astype("int64"))
    df = df.drop_duplicates(subset=["MMSI", "_bucket"], keep="last")
    df = df.assign(BaseDateTime=pd.to_datetime(df["_bucket"], unit="s"))
    df = df.drop(columns=["_bucket"])

    counts = df.groupby("MMSI").size()
    good = counts[counts >= args.min_fix].index
    df = df[df["MMSI"].isin(good)]
    print(f"after 30 s resample: {len(df):,} rows, {len(good)} vessels "
          f"with >= {args.min_fix} fixes")

    if df.empty:
        raise SystemExit("empty after resampling -- check the time window")

    span = (df["BaseDateTime"].max() - df["BaseDateTime"].min()).total_seconds()
    print(f"time span {span/3600:.1f} h, "
          f"{df['BaseDateTime'].nunique()} distinct timestamps")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df[COLS].to_csv(args.out, index=False)
    mb = os.path.getsize(args.out) / 1e6
    print(f"wrote {args.out}  ({mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
