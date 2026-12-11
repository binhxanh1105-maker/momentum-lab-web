#!/usr/bin/env python3
"""Build RS Short/Long percentile history for Van's 364-ticker universe.

Formulas (Van's AmiBroker code; liquidity gate removed 2026-12-09):
  Short periods 21/42/63/126, Long periods 63/126/189/252.
  q_i = % return of Close vs Ref(C,-p_i); Raw = q1*2 + q2 + q3 + q4.
  Raw is valid whenever Volume > 0 and enough price history exists;
  no liquidity filter applies to Short or Long.
  Cross-sectional rank per session over data/universe.txt, rank 1 =
  highest Raw; percentile = round(((Qty-Rank)/Qty)*100), Qty = number
  of tickers with valid Raw that session.

Output: data/rs/<SYMBOL>.json {"symbol","last","short","long"} with
null where the rank is undefined; arrays align to the ticker's own
consecutive bars ending at "last" (compact: no repeated date strings). Fail-visible: if >20% of tickers fail
to fetch or the newest data date is stale, exit non-zero and write
nothing, so good data is never overwritten by partial data.
"""

import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

import requests

HISTORY_URL = "https://dchart-api.vndirect.com.vn/dchart/history"
HISTORY_FROM = 1356998400  # 2013-01-01 UTC; VNDirect has nothing earlier
SHORT_PERIODS = (21, 42, 63, 126)
LONG_PERIODS = (63, 126, 189, 252)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNIVERSE_PATH = os.path.join(ROOT, "data", "universe.txt")
OUT_DIR = os.path.join(ROOT, "data", "rs")

_thread = threading.local()


def session():
    if not hasattr(_thread, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "momentum-lab-rs/1.0"})
        _thread.s = s
    return _thread.s


def fetch_history(code, retries=3):
    now = int(time.time()) + 86400
    last = None
    for attempt in range(retries):
        try:
            r = session().get(
                HISTORY_URL,
                params={"symbol": code, "resolution": "D",
                        "from": HISTORY_FROM, "to": now},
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
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"WARNING: fetch failed for {code}: {last}", file=sys.stderr)
    return None


def raw_series(days, closes, volumes, periods):
    """Raw score per bar index, None where undefined/filtered out."""
    n = len(days)
    out = [None] * n
    p1, p2, p3, p4 = periods
    for i in range(n):
        if volumes[i] <= 0:
            continue
        if i < p4:
            continue
        refs = (closes[i - p1], closes[i - p2], closes[i - p3], closes[i - p4])
        if any(r <= 0 for r in refs):
            continue
        q = [(closes[i] - r) / r * 100.0 for r in refs]
        out[i] = q[0] * 2 + q[1] + q[2] + q[3]
    return out


def percentile(qty, rank):
    return int(math.floor(((qty - rank) / qty) * 100 + 0.5))


def main():
    started = time.time()
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        universe = [ln.strip() for ln in fh if ln.strip()]
    print(f"Universe: {len(universe)} tickers")

    histories = {}
    failures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(fetch_history, code): code for code in universe}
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

    latest = max(max(bars) for bars in histories.values())
    print(f"Latest data date: {latest}")
    if date.fromisoformat(latest) < date.today() - timedelta(days=7):
        print("ERROR: latest data date is stale; writing nothing.", file=sys.stderr)
        return 1

    # Per-ticker sorted series + raw scores
    series = {}
    for code, bars in histories.items():
        days = sorted(bars)
        closes = [bars[d][0] for d in days]
        volumes = [bars[d][1] for d in days]
        series[code] = {
            "days": days,
            "short_raw": raw_series(days, closes, volumes, SHORT_PERIODS),
            "long_raw": raw_series(days, closes, volumes, LONG_PERIODS),
            "short": [None] * len(days),
            "long": [None] * len(days),
        }

    # Cross-sectional rank per calendar date
    for kind in ("short", "long"):
        by_date = {}
        for code, s in series.items():
            for i, day in enumerate(s["days"]):
                raw = s[kind + "_raw"][i]
                if raw is not None:
                    by_date.setdefault(day, []).append((raw, code, i))
        for day, entries in by_date.items():
            entries.sort(key=lambda e: e[0], reverse=True)
            qty = len(entries)
            for rank, (_raw, code, i) in enumerate(entries, start=1):
                series[code][kind][i] = percentile(qty, rank)
        valid_latest = len(by_date.get(latest, []))
        print(f"{kind}: ValidCount on {latest} = {valid_latest}")

    # Write outputs (only after all validation passed)
    os.makedirs(OUT_DIR, exist_ok=True)
    total_bytes = 0
    for code in universe:
        s = series.get(code)
        if s is None:
            payload = {"symbol": code, "last": None, "short": [], "long": []}
        else:
            payload = {"symbol": code, "last": s["days"][-1],
                       "short": s["short"], "long": s["long"]}
        text = json.dumps(payload, separators=(",", ":"))
        path = os.path.join(OUT_DIR, code + ".json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
        total_bytes += len(text)

    # Market Core history rides along daily: the existing workflow
    # commits data/rs, and build_market_core writes a copy to
    # data/rs/market-core.json, so no workflow edit is needed.
    try:
        from build_market_core import build_market_core_history
        if build_market_core_history() != 0:
            print("WARNING: market core history not updated; "
                  "keeping previous file.", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - RS history already written
        print(f"WARNING: market core history failed ({exc}); "
              "keeping previous file.", file=sys.stderr)
    # Sector indexes ride along the same way (copy in data/rs).
    try:
        from build_sectors import build_sectors_history
        if build_sectors_history() != 0:
            print("WARNING: sector history not updated; "
                  "keeping previous file.", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - RS history already written
        print(f"WARNING: sector history failed ({exc}); "
              "keeping previous file.", file=sys.stderr)

    gvr = series.get("GVR")
    if gvr:
        for probe in ("2026-12-08", latest):
            if probe in gvr["days"]:
                i = gvr["days"].index(probe)
                print(f"GVR {probe}: Short={gvr['short'][i]} Long={gvr['long'][i]}")
    print(f"Wrote {len(universe)} files, {total_bytes/1e6:.1f} MB total, "
          f"in {time.time()-started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
