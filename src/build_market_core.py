#!/usr/bin/env python3
"""Build Market Core history data/market-core.json.

Fetches the full VNDirect history (from 2013-01-01, the earliest the
source has) for every listed ticker and writes counts from
2013-01-01 onward; a ticker enters the counts once it has >=100 bars
and passes the liquidity gate, so the first written session is the
first day any ticker qualifies. Index bars on the page only start
2017-08-24, but the core panes use this longer history. A copy is
also written to data/rs/market-core.json because
the existing daily GitHub workflow commits data/rs (build_rs.py
calls this module), letting history update daily without Van having
to edit the workflow. Fail-visible: >20% fetch failures writes
nothing. Momentum counts (Van, 2026-12-28) cover exactly the
364-ticker universe in data/universe.txt with no liquidity gate;
>20% of that universe failing to fetch also writes nothing, so the
pane never silently undercounts.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rs import HISTORY_FROM, HISTORY_URL, session  # noqa: E402
from build_rs_latest import fetch_all_codes  # noqa: E402
from market_core import (CORE_EMAS, VNMIDCAP_CODES,  # noqa: E402
                         VNMIDCAP_SOURCE, compute_market_core)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATHS = [os.path.join(ROOT, "data", "market-core.json"),
             os.path.join(ROOT, "data", "rs", "market-core.json")]
UNIVERSE_PATH = os.path.join(ROOT, "data", "universe.txt")
START_DATE = "2013-01-01"


def fetch_long(code, retries=3):
    now = int(time.time()) + 86400
    start = HISTORY_FROM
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
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        momentum_universe = frozenset(
            ln.strip() for ln in fh if ln.strip())
    print(f"Momentum universe: {len(momentum_universe)} tickers")
    # Stream: full history for ~1500 tickers is too much to hold at
    # once, so count each ticker as it arrives and merge the counts.
    merged = {length: {} for length in CORE_EMAS}  # day -> [above, under]
    merged_mid = {length: {} for length in CORE_EMAS}
    merged_buyab = {}  # day -> [total, a, b]
    merged_momentum = {}  # day -> [gt85, gt60, lt60, total]
    fetched, failures = 0, []
    universe_fetched = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_long, c): c for c in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            bars = fut.result()
            if not bars:
                failures.append(code)
                continue
            fetched += 1
            if code in momentum_universe:
                universe_fetched += 1
            part = compute_market_core(
                {code: bars}, start_date=START_DATE,
                momentum_universe=momentum_universe)
            for length in CORE_EMAS:
                slot = merged[length]
                for i, day in enumerate(part["dates"]):
                    cur = slot.setdefault(day, [0, 0])
                    cur[0] += part[f"ema{length}"]["above"][i]
                    cur[1] += part[f"ema{length}"]["under"][i]
            for length in CORE_EMAS:
                slot = merged_mid[length]
                for i, day in enumerate(part["dates"]):
                    cur = slot.setdefault(day, [0, 0])
                    cur[0] += part["midcap"][f"ema{length}"]["above"][i]
                    cur[1] += part["midcap"][f"ema{length}"]["under"][i]
            for i, day in enumerate(part["dates"]):
                cur = merged_buyab.setdefault(day, [0, 0, 0])
                cur[0] += part["buyab"]["total"][i]
                cur[1] += part["buyab"]["a"][i]
                cur[2] += part["buyab"]["b"][i]
            for i, day in enumerate(part["dates"]):
                total = part["momentum"]["total"][i]
                if not total:
                    continue
                cur = merged_momentum.setdefault(day, [0, 0, 0, 0])
                cur[0] += part["momentum"]["gt85"][i]
                cur[1] += part["momentum"]["gt60"][i]
                cur[2] += part["momentum"]["lt60"][i]
                cur[3] += total
    print(f"Market core fetched {fetched}/{len(codes)}; "
          f"failures {len(failures)}")
    print(f"Momentum universe fetched {universe_fetched}/"
          f"{len(momentum_universe)}")
    if len(failures) > 0.2 * len(codes):
        print("ERROR: >20% fetch failures; writing nothing.",
              file=sys.stderr)
        return 1
    if universe_fetched < 0.8 * len(momentum_universe):
        print("ERROR: >20% of Momentum universe failed to fetch; "
              "writing nothing.", file=sys.stderr)
        return 1
    dates = sorted({d for length in CORE_EMAS for d in merged[length]}
                   | set(merged_buyab) | set(merged_momentum))
    core = {"dates": dates}
    for length in CORE_EMAS:
        core[f"ema{length}"] = {
            "above": [merged[length].get(d, [0, 0])[0] for d in dates],
            "under": [merged[length].get(d, [0, 0])[1] for d in dates],
        }
    core["midcap"] = {}
    for length in CORE_EMAS:
        core["midcap"][f"ema{length}"] = {
            "above": [merged_mid[length].get(d, [0, 0])[0] for d in dates],
            "under": [merged_mid[length].get(d, [0, 0])[1] for d in dates],
        }
    core["midcap_universe"] = list(VNMIDCAP_CODES)
    core["midcap_source"] = VNMIDCAP_SOURCE
    core["buyab"] = {
        "total": [merged_buyab.get(d, [0, 0, 0])[0] for d in dates],
        "a": [merged_buyab.get(d, [0, 0, 0])[1] for d in dates],
        "b": [merged_buyab.get(d, [0, 0, 0])[2] for d in dates],
    }
    core["momentum"] = {
        key: [(merged_momentum[d][idx] if d in merged_momentum
               else None) for d in dates]
        for idx, key in enumerate(("gt85", "gt60", "lt60", "total"))
    }
    core["momentum_universe_size"] = len(momentum_universe)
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
    for length in CORE_EMAS:
        above = core["midcap"][f"ema{length}"]["above"][-1]
        under = core["midcap"][f"ema{length}"]["under"][-1]
        print(f"VNMIDCAP EMA{length} {latest}: Above={above} "
              f"Under={under} Total={above + under}")
    print(f"BuyAB {latest}: Total={core['buyab']['total'][-1]} "
          f"A={core['buyab']['a'][-1]} B={core['buyab']['b'][-1]}")
    print(f"Momentum {latest}: >85={core['momentum']['gt85'][-1]} "
          f">60={core['momentum']['gt60'][-1]} "
          f"<60={core['momentum']['lt60'][-1]} "
          f"Total={core['momentum']['total'][-1]}/"
          f"{len(momentum_universe)}")
    print(f"Wrote market-core.json ({len(text)} bytes) "
          f"in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(build_market_core_history())
