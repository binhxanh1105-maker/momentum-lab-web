#!/usr/bin/env python3
"""Build latest-session RS Short/Long snapshot for 5-minute updates.

Same formulas/liquidity gate as build_rs.py, but only the newest
session is ranked, fetching ~400 calendar days per ticker (enough for
252 sessions + MA10). Output data/rs-latest.json:
{"date","updated_at","valid_short","valid_long","rs":{SYM:[short,long]}}
null where a ticker's rank is undefined on that date.
Fail-visible: >20% fetch failures -> exit non-zero, write nothing.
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


def fetch_recent(code, retries=3):
    now = int(time.time()) + 86400
    start = now - 400 * 86400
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


def main():
    started = time.time()
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        universe = [ln.strip() for ln in fh if ln.strip()]
    print(f"Universe: {len(universe)} tickers")

    histories, failures = {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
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

    payload = {
        "date": latest,
        "updated_at": datetime.now(ICT).isoformat(timespec="seconds"),
        "valid_short": valid["short"],
        "valid_long": valid["long"],
        "rs": rs,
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
