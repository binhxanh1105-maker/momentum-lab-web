#!/usr/bin/env python3
"""Build Market Core history data/market-core.json.

Fetches ~1800 calendar days for every listed ticker so EMA100 has a
long warm-up, then writes counts from 2023-01-01 onward (over 3
years). A copy is also written to data/rs/market-core.json because
the existing daily GitHub workflow commits data/rs (build_rs.py
calls this module), letting history update daily without Van having
to edit the workflow. Fail-visible: >20% fetch failures writes
nothing.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rs import HISTORY_URL, session  # noqa: E402
from build_rs_latest import fetch_all_codes  # noqa: E402
from market_core import CORE_EMAS, compute_market_core  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATHS = [os.path.join(ROOT, "data", "market-core.json"),
             os.path.join(ROOT, "data", "rs", "market-core.json")]
START_DATE = "2023-01-01"
FETCH_DAYS = 1800


def fetch_long(code, retries=3):
    now = int(time.time()) + 86400
    start = now - FETCH_DAYS * 86400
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
                day = datetime.fromtimestamp(
                    ts, timezone.utc).date().isoformat()
                bars[day] = (d["o"][i], d["h"][i], d["l"][i],
                             d["c"][i], d["v"][i])
            return bars
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"WARNING: fetch failed for {code}: {last}", file=sys.stderr)
    return None


def build_market_core_history():
    started = time.time()
    codes = fetch_all_codes()
    histories, failures = {}, []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_long, c): c for c in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            bars = fut.result()
            if bars:
                histories[code] = bars
            else:
                failures.append(code)
    print(f"Market core fetched {len(histories)}/{len(codes)}; "
          f"failures {len(failures)}")
    if len(failures) > 0.2 * len(codes):
        print("ERROR: >20% fetch failures; writing nothing.",
              file=sys.stderr)
        return 1
    core = compute_market_core(histories, start_date=START_DATE)
    if not core["dates"]:
        print("ERROR: no market core dates; writing nothing.",
              file=sys.stderr)
        return 1
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        **core,
    }
    text = json.dumps(payload, separators=(",", ":"))
    for path in OUT_PATHS:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    latest = core["dates"][-1]
    print(f"Market core {core['dates'][0]}..{latest} "
          f"({len(core['dates'])} sessions)")
    for length in CORE_EMAS:
        above = core[f"ema{length}"]["above"][-1]
        under = core[f"ema{length}"]["under"][-1]
        print(f"EMA{length} {latest}: Above={above} Under={under} "
              f"Total={above + under}")
    print(f"Wrote market-core.json ({len(text)} bytes) "
          f"in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(build_market_core_history())
