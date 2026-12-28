#!/usr/bin/env python3
"""Build latest-session RS Short/Long snapshot for 5-minute updates.

Same formulas as build_rs.py (no liquidity gate), but only the newest
session is ranked, fetching ~1000 calendar days per ticker (enough
for Momentum PercentRank: 252 raw values each needing Ref(C,-252),
plus MA10 breadth history).
Output data/rs-latest.json:
{"date","updated_at","valid_short","valid_long","rs":{SYM:[short,long]},
 "heatmap":[{"s","rs","v","shift"} x60], "heatmap_date",
 "heatmap_long":[... x60], "heatmap_long_date",
 "cho_mua_1":[{"s","chg","h10"}], "cho_mua_2":[{"s","chg"}],
 "market_up": bool,
 "momentum_counts": {"date","gt85","gt60","lt60","total"} or null}
Momentum counts (Van, 2026-12-28): tickers of the exact 364-ticker
universe by Momentum RS_Line (>85 / >60 incl. >85 / <60; =60 in
neither), no liquidity gate, only insufficient history (~505 bars)
or no bar that session excludes; also inside market_core.momentum
as [gt85, gt60, lt60, total].
null where a ticker's rank is undefined on that date.
Fail-visible: >20% universe fetch failures -> exit non-zero, write
nothing. Heatmap / Cho mua scan failure keeps the previous boards
(never empty or partial boards) while the RS snapshot still updates.

RS Heatmap "Top 60 co phieu manh" (Van's AFL, 2026-12-09): all listed
tickers, code length exactly 3, BarCount > 250, MA(V,20) >= 100000,
Close >= 5 (thousand VND). RSraw = 2*C/Ref(C,-5) + C/Ref(C,-10) +
C/Ref(C,-20) + C/Ref(C,-30). Top 60 by RSraw; v=1 if last Volume >=
MA(V,20)*1.5; shift UP/DN when the ticker's rank group (1-10/11-30/
31-60) improves or worsens vs the previous heatmap. Since
2026-12-21 there are two Top-60 boards with a UI toggle: "short term"
is the 6-week board above; "long term" ranks over 3/4 of a year with
RSraw_long = 2*C/Ref(C,-32) + C/Ref(C,-63) + C/Ref(C,-126) +
C/Ref(C,-189), same filters/colors/spike/shift (shift vs the previous
long-term board), stored as heatmap_long.

Cho mua 1 = "Minervini Dashboard - 5 Filters (Add 10-Day Peak)"
(M5F_): Liquidity C>=4.5 &
MA(V,10)>=40000, TrendUp EMA8>EMA22, InBase (HHV/LLV 5 or 13,
depth<=22%), ConfirmBreak H >= prev HHV * 1.005, RS > 80,
StrongVol U/D 19 > 1, ZScore breadth < 1, Resistance room >= 10%
(or above it), C > MA(C,10). Sorted by chg% desc, max 60, with
H10 = HHV(H,10). Substitutions vs AFL: SavedRS_ cache -> RS Long
percentile over Van's 364-ticker universe computed in this run
(tickers outside the universe have no cached RS and are excluded,
like an empty cache); Foreign above10/under10 -> breadth counted
from this scan (3-char tickers vs their own MA(C,10)).

Cho mua 2 = "Minervini Dashboard - 5 Filters" (MMDash_): turnover MA(C*V,20)*1000 >= 5*100000000 (kept exactly as coded;
that is 0.5 ty VND, not the 5 ty in the AFL comment), StrongVol
U/D 15 > 0.95, TrendUp EMA8>EMA20, Momentum RS_Line > 70.
cond_Res is computed in the AFL but NOT in the final save condition,
so it is not applied here either. Sorted by chg% desc, max 60.

Per Van 2026-12-09 the MarketUp gate (VNINDEX EMA8>EMA20) is NOT
applied to either board; market_up is still recorded in the JSON
for reference only. The ZScore breadth gate in Cho mua 1 remains.
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

from build_rs import (HISTORY_URL, LONG_PERIODS, SHORT_PERIODS,
                      UNIVERSE_PATH, percentile, raw_series, session)
from market_core import latest_market_core
from build_sectors import latest_sector_returns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "data", "rs-latest.json")
ICT = timezone(timedelta(hours=7))
TICKER_LIST_URL = "https://api-finfo.vndirect.com.vn/v4/stocks"
EXCHANGES = ("HOSE", "HNX", "UPCOM")
HEATMAP_MAX = 60
HEATMAP_MIN_VOL_MA20 = 100000
HEATMAP_MIN_PRICE = 5
HEATMAP_VOL_SPIKE = 1.5
HEATMAP_PERIODS_SHORT = (5, 10, 20, 30)      # 6 weeks
HEATMAP_PERIODS_LONG = (32, 63, 126, 189)    # 3/4 year


def fetch_recent(code, retries=3):
    """OHLCV bars {day: (o,h,l,c,v)} for the last ~1000 calendar days."""
    now = int(time.time()) + 86400
    start = now - 1000 * 86400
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
                bars[day] = (d["o"][i], d["h"][i], d["l"][i],
                             d["c"][i], d["v"][i])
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


def build_heatmap(histories, old_heatmap, periods=HEATMAP_PERIODS_SHORT,
                  label="short term"):
    """Top-60 RS heatmap per Van's AFL; None if not enough candidates."""
    scored = []
    for code, bars in histories.items():
        if len(code) != 3 or len(bars) <= 250:
            continue
        days = sorted(bars)
        closes = [bars[d][3] for d in days]
        volumes = [bars[d][4] for d in days]
        vol_ma20 = sum(volumes[-20:]) / 20.0
        if vol_ma20 < HEATMAP_MIN_VOL_MA20 or closes[-1] < HEATMAP_MIN_PRICE:
            continue
        refs = tuple(closes[-p - 1] for p in periods)
        if any(r <= 0 for r in refs):
            continue
        c = closes[-1]
        rs_raw = (2 * (c / refs[0]) + (c / refs[1]) + (c / refs[2])
                  + (c / refs[3]))
        scored.append((code, rs_raw,
                       1 if volumes[-1] >= vol_ma20 * HEATMAP_VOL_SPIKE else 0,
                       days[-1]))
    print(f"Heatmap ({label}) candidates passing filters: {len(scored)}")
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


def ema_last(values, length):
    k = 2.0 / (length + 1)
    ema = values[0]
    for v in values[1:]:
        ema += (v - ema) * k
    return ema


def rs_line_last(closes):
    """Momentum RS_Line = EMA(PercentRank(RS_Raw,252),5), last value.

    AmiBroker PercentRank: 100 * count of the 252 preceding RS_Raw
    values below the current one / 252. RS_Raw needs Ref(C,-252), so
    a full window needs 505 bars; None before that (same as the web
    chart). Only the last 80 percentiles are computed: EMA(5) weight
    of older values is (2/3)^80, negligible.
    """
    n = len(closes)
    if n < 505:
        return None
    raw = [None] * n
    for i in range(252, n):
        refs = (closes[i - 63], closes[i - 126],
                closes[i - 189], closes[i - 252])
        if any(r <= 0 for r in refs):
            continue
        c = closes[i]
        raw[i] = (0.4 * c / refs[0] + 0.2 * c / refs[1]
                  + 0.2 * c / refs[2] + 0.2 * c / refs[3])
    pcts = []
    for i in range(max(504, n - 80), n):
        if raw[i] is None:
            continue
        window = raw[i - 252:i]
        if any(w is None for w in window):
            continue
        pcts.append(100.0 * sum(1 for w in window if w < raw[i]) / 252)
    if not pcts:
        return None
    return ema_last(pcts, 5)


def ud_ratio(opens, closes, volumes, period):
    up = sum(v for o, c, v in zip(opens[-period:], closes[-period:],
                                  volumes[-period:]) if c > o)
    down = sum(v for o, c, v in zip(opens[-period:], closes[-period:],
                                    volumes[-period:]) if c < o)
    return up / max(down, 1)


def breadth_zscore_pass(histories):
    """Z < 1 gate, breadth counted from the scan (above10/under10
    substitute): for each of the last 50 sessions, Breadth =
    100*above/(above+under+0.0001) over 3-char tickers vs MA(C,10);
    Z = (Breadth - MA(Breadth,50)) / Max(StDev(Breadth,50), 0.0001).
    Returns (passed, z) or (None, None) if history is too short.
    """
    all_days = sorted({d for bars in histories.values() for d in bars})
    if len(all_days) < 50:
        return None, None
    recent = all_days[-50:]
    recent_set = set(recent)
    above = dict.fromkeys(recent, 0)
    under = dict.fromkeys(recent, 0)
    for code, bars in histories.items():
        if len(code) != 3:
            continue
        days = sorted(bars)
        closes = [bars[d][3] for d in days]
        run = 0.0
        for i, day in enumerate(days):
            run += closes[i]
            if i >= 10:
                run -= closes[i - 10]
            if i >= 9 and day in recent_set:
                ma10 = run / 10.0
                if closes[i] > ma10:
                    above[day] += 1
                elif closes[i] < ma10:
                    under[day] += 1
    breadth = [100.0 * above[d] / (above[d] + under[d] + 0.0001)
               for d in recent]
    mean = sum(breadth) / len(breadth)
    var = sum((b - mean) ** 2 for b in breadth) / len(breadth)
    z = (breadth[-1] - mean) / max(math.sqrt(var), 0.0001)
    return z < 1, z


def build_cho_mua(histories, rs_long):
    """Cho mua 1 (M5F_) and Cho mua 2 (MMDash_) boards.

    Returns (cho_mua_1, cho_mua_2, market_up). MarketUp is recorded
    for reference only and does not gate either board (Van 2026-12-09);
    a VNINDEX fetch failure leaves market_up=None, boards still build.
    """
    market_up = None
    index_bars = fetch_recent("VNINDEX")
    if index_bars and len(index_bars) >= 20:
        idx_days = sorted(index_bars)
        idx_closes = [index_bars[d][3] for d in idx_days]
        market_up = ema_last(idx_closes, 8) > ema_last(idx_closes, 20)
        print(f"VNINDEX {idx_days[-1]} close={idx_closes[-1]} "
              f"EMA8={ema_last(idx_closes, 8):.2f} "
              f"EMA20={ema_last(idx_closes, 20):.2f} market_up={market_up} "
              "(reference only, not a gate)")
    else:
        print("WARNING: VNINDEX fetch failed; market_up=None, "
              "cho mua boards still computed.", file=sys.stderr)

    z_pass, z_val = breadth_zscore_pass(histories)
    print(f"Breadth Z={z_val if z_val is None else round(z_val, 3)} "
          f"pass={z_pass}")

    cho1, cho2 = [], []
    for code, bars in histories.items():
        if len(code) != 3 or len(bars) <= 252:
            continue
        days = sorted(bars)
        opens = [bars[d][0] for d in days]
        highs = [bars[d][1] for d in days]
        lows = [bars[d][2] for d in days]
        closes = [bars[d][3] for d in days]
        volumes = [bars[d][4] for d in days]
        c, h = closes[-1], highs[-1]
        if closes[-2] <= 0:
            continue
        chg = 100.0 * (c - closes[-2]) / closes[-2]

        # --- Cho mua 2 (MMDash_) ---
        turnover = sum(closes[i] * volumes[i]
                       for i in range(len(days) - 20, len(days))) / 20.0
        if (turnover * 1000 >= 5 * 100000000
                and ud_ratio(opens, closes, volumes, 15) > 0.95
                and ema_last(closes, 8) > ema_last(closes, 20)):
            line = rs_line_last(closes)
            if line is not None and line > 70:
                cho2.append({"s": code, "chg": round(chg, 4)})

        # --- Cho mua 1 (M5F_) ---
        rs_val = rs_long.get(code)
        if rs_val is None or rs_val <= 80 or not z_pass:
            continue
        if c < 4.5 or sum(volumes[-10:]) / 10.0 < 40000:
            continue
        if ema_last(closes, 8) <= ema_last(closes, 22):
            continue
        hh1, ll1 = max(highs[-5:]), min(lows[-5:])
        hh2, ll2 = max(highs[-13:]), min(lows[-13:])
        base1 = ll1 > 0 and 100.0 * (hh1 - ll1) / ll1 <= 22
        base2 = ll2 > 0 and 100.0 * (hh2 - ll2) / ll2 <= 22
        if not (base1 or base2):
            continue
        break_line = (max(highs[-6:-1]) if base1
                      else max(highs[-14:-1]))
        if break_line <= 0 or h < break_line * 1.005:
            continue
        if ud_ratio(opens, closes, volumes, 19) <= 1:
            continue
        recent_res = max(highs[-11:-1])
        if not (c > recent_res
                or 100.0 * (recent_res - c) / c >= 10):
            continue
        if c <= sum(closes[-10:]) / 10.0:
            continue
        cho1.append({"s": code, "chg": round(chg, 4),
                     "h10": round(max(highs[-10:]), 2)})

    cho1.sort(key=lambda x: x["chg"], reverse=True)
    cho2.sort(key=lambda x: x["chg"], reverse=True)
    return cho1[:60], cho2[:60], market_up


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
        closes = [bars[d][3] for d in days]
        volumes = [bars[d][4] for d in days]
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

    # --- Boards over ALL listed tickers (reuse universe histories) ---
    old_heatmap, old_heatmap_date = None, None
    old_heatmap_long, old_heatmap_long_date = None, None
    old_cho1 = old_cho2 = old_market_up = None
    old_market_core = None
    old_momentum_counts = None
    old_sectors = None
    try:
        with open(OUT_PATH, encoding="utf-8") as fh:
            old = json.load(fh)
        if isinstance(old.get("heatmap"), list) and len(old["heatmap"]) == HEATMAP_MAX:
            old_heatmap = old["heatmap"]
            old_heatmap_date = old.get("heatmap_date")
        if isinstance(old.get("heatmap_long"), list) and len(old["heatmap_long"]) == HEATMAP_MAX:
            old_heatmap_long = old["heatmap_long"]
            old_heatmap_long_date = old.get("heatmap_long_date")
        if isinstance(old.get("cho_mua_1"), list):
            old_cho1 = old["cho_mua_1"]
        if isinstance(old.get("cho_mua_2"), list):
            old_cho2 = old["cho_mua_2"]
        if isinstance(old.get("market_up"), bool):
            old_market_up = old["market_up"]
        if isinstance(old.get("market_core"), dict):
            old_market_core = old["market_core"]
        if isinstance(old.get("momentum_counts"), dict):
            old_momentum_counts = old["momentum_counts"]
        if isinstance(old.get("sectors"), dict):
            old_sectors = old["sectors"]
    except Exception:  # noqa: BLE001 - no/invalid old file: no UP/DN base
        pass
    heatmap, heatmap_date = None, None
    heatmap_long, heatmap_long_date = None, None
    cho1 = cho2 = market_up = None
    scan_ok = False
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
        print(f"Board scan fetch failures: {len(hm_failures)}/{len(missing)}")
        if len(hm_failures) > 0.2 * max(1, len(missing)):
            print("WARNING: board scan too incomplete; keeping old "
                  "boards.", file=sys.stderr)
        else:
            scan_ok = True
            heatmap, heatmap_date = build_heatmap(histories, old_heatmap)
            if heatmap is None:
                print("WARNING: fewer than 60 heatmap candidates; keeping "
                      "old heatmap.", file=sys.stderr)
            heatmap_long, heatmap_long_date = build_heatmap(
                histories, old_heatmap_long, HEATMAP_PERIODS_LONG,
                "long term")
            if heatmap_long is None:
                print("WARNING: fewer than 60 long-term heatmap "
                      "candidates; keeping old long-term heatmap.",
                      file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - RS snapshot must still update
        print(f"WARNING: board scan failed ({exc}); keeping old boards.",
              file=sys.stderr)
    if heatmap is None:
        heatmap, heatmap_date = old_heatmap, old_heatmap_date
    if heatmap_long is None:
        heatmap_long, heatmap_long_date = (old_heatmap_long,
                                           old_heatmap_long_date)
    if heatmap:
        print(f"Heatmap short term date {heatmap_date}; top 10: " +
              ", ".join(f"{c['s']} {c['rs']:.2f}" for c in heatmap[:10]))
    if heatmap_long:
        print(f"Heatmap long term date {heatmap_long_date}; top 10: " +
              ", ".join(f"{c['s']} {c['rs']:.2f}"
                        for c in heatmap_long[:10]))

    # --- Cho mua 1 / Cho mua 2 boards ---
    if scan_ok:
        try:
            rs_long = {code: rs[code][1] for code in universe}
            cho1, cho2, market_up = build_cho_mua(histories, rs_long)
        except Exception as exc:  # noqa: BLE001 - keep old boards
            print(f"WARNING: cho mua scan failed ({exc}); keeping old "
                  "cho mua boards.", file=sys.stderr)
            cho1 = cho2 = market_up = None
    if cho1 is None:
        cho1, cho2, market_up = old_cho1, old_cho2, old_market_up
    market_core = None
    if scan_ok:
        try:
            market_core = latest_market_core(histories, set(universe))
        except Exception as exc:  # noqa: BLE001 - keep old core point
            print(f"WARNING: market core failed ({exc}); keeping old.",
                  file=sys.stderr)
    if market_core is None:
        market_core = old_market_core
    momentum_counts = None
    if (isinstance(market_core, dict)
            and isinstance(market_core.get("momentum"), list)
            and market_core.get("date")):
        gt85, gt60, lt60, total = market_core["momentum"]
        momentum_counts = {"date": market_core["date"], "gt85": gt85,
                           "gt60": gt60, "lt60": lt60, "total": total}
    if momentum_counts is None:
        momentum_counts = old_momentum_counts
    print(f"momentum_counts={momentum_counts}")
    sectors = None
    if scan_ok:
        try:
            sectors = latest_sector_returns(histories, latest)
        except Exception as exc:  # noqa: BLE001 - keep old sector point
            print(f"WARNING: sectors failed ({exc}); keeping old.",
                  file=sys.stderr)
    if sectors is None:
        sectors = old_sectors
    print(f"market_core={market_core}")
    print(f"market_up={market_up} cho_mua_1={None if cho1 is None else len(cho1)} "
          f"cho_mua_2={None if cho2 is None else len(cho2)}")
    if cho1:
        print("Cho mua 1: " + ", ".join(
            f"{c['s']} {c['chg']:.1f}% H10:{c['h10']:.2f}" for c in cho1))
    if cho2:
        print("Cho mua 2: " + ", ".join(
            f"{c['s']} {c['chg']:.1f}%" for c in cho2))

    payload = {
        "date": latest,
        "updated_at": datetime.now(ICT).isoformat(timespec="seconds"),
        "valid_short": valid["short"],
        "valid_long": valid["long"],
        "rs": rs,
        "heatmap": heatmap,
        "heatmap_date": heatmap_date,
        "heatmap_long": heatmap_long,
        "heatmap_long_date": heatmap_long_date,
        "cho_mua_1": cho1,
        "cho_mua_2": cho2,
        "market_up": market_up,
        "market_core": market_core,
        "momentum_counts": momentum_counts,
        "sectors": sectors,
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
