#!/usr/bin/env python3
"""Build latest-session RS Short/Long snapshot for 5-minute updates.

Same formulas/liquidity gate as build_rs.py, but only the newest
session is ranked, fetching ~600 calendar days per ticker (enough for
252 sessions + MA10, and to test BarCount > 250 for the heatmap).
Output data/rs-latest.json:
{"date","updated_at","valid_short","valid_long","rs":{SYM:[short,long]},
 "heatmap":[{"s","rs","v","shift"} x60], "heatmap_date"}
null where a ticker's rank is undefined on that date.
Fail-visible: >20% universe fetch failures -> exit non-zero, write
nothing. Heatmap failure keeps the previous heatmap (never an empty
or partial board) while the RS snapshot still updates.

RS Heatmap (Van's AFL, 2026-12-09): all listed tickers, code length
exactly 3, BarCount > 250, MA(V,20) >= 100000, Close >= 5 (thousand
VND). RSraw = 2*C/Ref(C,-5) + C/Ref(C,-10) + C/Ref(C,-20) +
C/Ref(C,-30). Top 60 by RSraw; v=1 if last Volume >= MA(V,20)*1.5;
shift UP/DN when the ticker's rank group (1-10/11-30/31-60) improves
or worsens vs the previous heatmap in the old rs-latest.json.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

from build_rs import (HISTORY_URL, LONG_PERIODS, SHORT_PERIODS,
                      UNIVERSE_PATH, percentile, raw_series, session)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "data", "rs-latest.json")
ICT = timezone(timedelta(hours=7))
TICKER_LIST_URL = "https://api-finfo.vndirect.com.vn/v4/stocks"
EXCHANGES = ("HOSE", "HNX", "UPCOM")
HEATMAP_MAX = 60
HEATMAP_MIN_VOL_MA20 = 100000
HEATMAP_MIN_PRICE = 5
HEATMAP_VOL_SPIKE = 1.5


def fetch_recent(code, retries=3):
    now = int(time.time()) + 86400
    start = now - 600 * 86400
    last = None
    for attempt in range(retries):
        try:
            r = session().get(
                HISTORY_URL,
                params={"symbol": code, "resolution": "D",
                        "from": start, "to": now},
                timeout=30,
            )
            r.raise_for_status()
            d = r.json()
            if d.get("s") != "ok" or not d.get("t"):
                return None
            bars = {}
            for i, ts in enumerate(d["t"]):
                day = datetime.fromtimestamp(ts, timezone.utc).date().isoformat()
                bars[day] = (d["c"][i], d["v"][i])
            return bars
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"WARNING: fetch failed for {code}: {last}", file=sys.stderr)
    return None


def fetch_all_codes(retries=5):
    last = None
    for attempt in range(retries):
        try:
            r = session().get(
                TICKER_LIST_URL,
                params={"q": "type:STOCK~status:LISTED", "size": 3000,
                        "page": 1},
                timeout=30,
            )
            r.raise_for_status()
            codes = [d["code"] for d in r.json().get("data", [])
                     if d.get("code") and d.get("floor") in EXCHANGES]
            if len(codes) < 500:
                raise ValueError(f"ticker list too small: {len(codes)}")
            return sorted(set(codes))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"ticker list fetch failed: {last}")


def heatmap_group(rank):
    return 1 if rank <= 10 else 2 if rank <= 30 else 3


def build_heatmap(histories, old_heatmap):
    """Top-60 RS heatmap per Van's AFL; None if not enough candidates."""
    scored = []
    for code, bars in histories.items():
        if len(code) != 3 or len(bars) <= 250:
            continue
        days = sorted(bars)
        closes = [bars[d][0] for d in days]
        volumes = [bars[d][1] for d in days]
        vol_ma20 = sum(volumes[-20:]) / 20.0
        if vol_ma20 < HEATMAP_MIN_VOL_MA20 or closes[-1] < HEATMAP_MIN_PRICE:
            continue
        refs = (closes[-6], closes[-11], closes[-21], closes[-31])
        if any(r <= 0 for r in refs):
            continue
        c = closes[-1]
        rs_raw = (2 * (c / refs[0]) + (c / refs[1]) + (c / refs[2])
                  + (c / refs[3]))
        scored.append((code, rs_raw,
                       1 if volumes[-1] >= vol_ma20 * HEATMAP_VOL_SPIKE else 0,
                       days[-1]))
    print(f"Heatmap candidates passing filters: {len(scored)}")
    if len(scored) < HEATMAP_MAX:
        return None, None
    scored.sort(key=lambda x: x[1], reverse=True)
    old_group = {}
    for i, cell in enumerate(old_heatmap or [], start=1):
        if isinstance(cell, dict) and cell.get("s"):
            old_group[cell["s"]] = heatmap_group(i)
    heatmap, dates = [], []
    for rank, (code, rs_raw, spike, day) in enumerate(
            scored[:HEATMAP_MAX], start=1):
        shift = ""
        prev = old_group.get(code)
        if prev is not None and prev != heatmap_group(rank):
            shift = "UP" if heatmap_group(rank) < prev else "DN"
        heatmap.append({"s": code, "rs": round(rs_raw, 4),
                        "v": spike, "shift": shift})
        dates.append(day)
    return heatmap, max(dates)


def main():
    started = time.time()
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        universe = [ln.strip() for ln in fh if ln.strip()]
    print(f"Universe: {len(universe)} tickers")

    histories, failures = {}, []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_recent, c): c for c in universe}
        for fut in as_completed(futs):
            code = futs[fut]
            bars = fut.result()
            if bars:
                histories[code] = bars
            else:
                failures.append(code)
    print(f"Fetched {len(histories)}/{len(universe)}; failures: {sorted(failures)}")
    if len(failures) > 0.2 * len(universe):
        print("ERROR: >20% fetch failures; writing nothing.", file=sys.stderr)
        return 1

    latest = max(max(b) for b in histories.values())
    print(f"Latest data date: {latest}")

    raw = {"short": {}, "long": {}}
    for code, bars in histories.items():
        days = sorted(bars)
        if days[-1] != latest:
            continue  # no bar on latest session -> rank undefined
        closes = [bars[d][0] for d in days]
        volumes = [bars[d][1] for d in days]
        for kind, periods in (("short", SHORT_PERIODS), ("long", LONG_PERIODS)):
            val = raw_series(days, closes, volumes, periods)[-1]
            if val is not None:
                raw[kind][code] = val

    rs = {code: [None, None] for code in universe}
    valid = {}
    for idx, kind in enumerate(("short", "long")):
        entries = sorted(raw[kind].items(), key=lambda kv: kv[1], reverse=True)
        qty = len(entries)
        valid[kind] = qty
        for rank, (code, _val) in enumerate(entries, start=1):
            rs[code][idx] = percentile(qty, rank)
        print(f"{kind}: ValidCount on {latest} = {qty}")

    # --- RS Heatmap over ALL listed tickers (reuse universe histories) ---
    old_heatmap, old_heatmap_date = None, None
    try:
        with open(OUT_PATH, encoding="utf-8") as fh:
            old = json.load(fh)
        if isinstance(old.get("heatmap"), list) and len(old["heatmap"]) == HEATMAP_MAX:
            old_heatmap = old["heatmap"]
            old_heatmap_date = old.get("heatmap_date")
    except Exception:  # noqa: BLE001 - no/invalid old file: no UP/DN base
        pass
    heatmap, heatmap_date = None, None
    try:
        all_codes = fetch_all_codes()
        missing = [c for c in all_codes if c not in histories]
        print(f"Heatmap scan: {len(all_codes)} listed, "
              f"fetching {len(missing)} beyond universe")
        hm_failures = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {pool.submit(fetch_recent, c): c for c in missing}
            for fut in as_completed(futs):
                code = futs[fut]
                bars = fut.result()
                if bars:
                    histories[code] = bars
                else:
                    hm_failures.append(code)
        print(f"Heatmap fetch failures: {len(hm_failures)}/{len(missing)}")
        if len(hm_failures) > 0.2 * max(1, len(missing)):
            print("WARNING: heatmap scan too incomplete; keeping old "
                  "heatmap.", file=sys.stderr)
        else:
            heatmap, heatmap_date = build_heatmap(histories, old_heatmap)
            if heatmap is None:
                print("WARNING: fewer than 60 heatmap candidates; keeping "
                      "old heatmap.", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - RS snapshot must still update
        print(f"WARNING: heatmap scan failed ({exc}); keeping old heatmap.",
              file=sys.stderr)
    if heatmap is None:
        heatmap, heatmap_date = old_heatmap, old_heatmap_date
    if heatmap:
        print(f"Heatmap date {heatmap_date}; top 10: " + ", ".join(
            f"{c['s']} {c['rs']:.2f}" for c in heatmap[:10]))

    payload = {
        "date": latest,
        "updated_at": datetime.now(ICT).isoformat(timespec="seconds"),
        "valid_short": valid["short"],
        "valid_long": valid["long"],
        "rs": rs,
        "heatmap": heatmap,
        "heatmap_date": heatmap_date,
    }
    text = json.dumps(payload, separators=(",", ":"))
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, OUT_PATH)
    print(f"GVR {latest}: Short={rs['GVR'][0]} Long={rs['GVR'][1]}")
    print(f"Wrote {OUT_PATH} ({len(text)} bytes) in {time.time()-started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
