#!/usr/bin/env python3
"""Build equal-weight sector indexes for MomentumLab's "Nganh" sheet.

Baskets come from data/sectors-draft.csv (ICB-based, 24 main sectors
plus the "Dau tu cong" theme), with Van's 2026-12-11 edits:
  - Bat dong san: PDR DXG DIG HDC NTL CEO forced in, VIC removed.
  - Ngan hang: BID CTG ACB STB LPB MSB EIB OCB VIB forced in.
  - Chung khoan: FTS BSI CTS VDS ORS forced in.
  - HPG stays in Thep, never in Dau tu cong.
Default basket rule per main sector: GTGD TB20 >= 1 ty VND (as recorded
in the draft CSV); a thin sector instead takes its 8 most liquid
tickers (or all of them if fewer). Forced tickers are added on top.
The Dau tu cong theme keeps all 22 proposed tickers. The final baskets
are written to data/sectors.json.

Index: equal-weight. Each session a sector's return is the mean return
of basket tickers that have a close that session and a previous own
bar no more than 10 calendar days earlier; single-ticker returns with
|r| > 30% are dropped as source/adjustment outliers (not clamped).
Returns compound from 100. History is the full VNDirect range (2013+);
a ticker joins when its data starts. Only tickers still listed today
are in the baskets, so history carries survivorship bias.

Output data/sectors-index.json plus a copy in data/rs/ because the
existing daily workflow commits data/rs (build_rs.py calls this
module), so history updates daily without a workflow edit. The
5-minute point rides in rs-latest.json ("sectors" key, computed by
build_rs_latest.py from its whole-market scan) and in the page's
in-browser fallback scan. Fail-visible: >20% basket fetch failures
writes nothing.
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rs import HISTORY_FROM, HISTORY_URL, session  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFT_CSV = os.path.join(ROOT, "data", "sectors-draft.csv")
BASKETS_PATH = os.path.join(ROOT, "data", "sectors.json")
OUT_PATHS = [os.path.join(ROOT, "data", "sectors-index.json"),
             os.path.join(ROOT, "data", "rs", "sectors-index.json")]
THEME = "Đầu tư công"
MIN_GTGD_TY = 1.0
MIN_BASKET = 8
MAX_ABS_RETURN = 0.30
MAX_GAP_DAYS = 10
FORCED = {
    "Bất động sản": ["PDR", "DXG", "DIG", "HDC", "NTL", "CEO"],
    "Ngân hàng": ["BID", "CTG", "ACB", "STB", "LPB", "MSB", "EIB",
                  "OCB", "VIB"],
    "Chứng khoán & tài chính khác": ["FTS", "BSI", "CTS", "VDS", "ORS"],
}
EXCLUDED = {"Bất động sản": {"VIC"}, THEME: {"HPG"}}


def load_baskets():
    """Ordered {sector: [tickers]} per the rules in the docstring."""
    with open(DRAFT_CSV, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sectors, theme = {}, []
    for r in rows:
        sectors.setdefault(r["nganh"], []).append(r)
        if r.get("dau_tu_cong"):
            theme.append(r["ma"])
    baskets = {}
    for name, members in sectors.items():
        members = [r for r in members
                   if r["ma"] not in EXCLUDED.get(name, set())]
        members.sort(key=lambda r: -float(r["gtdg_tb20_ty"] or 0))
        picked = [r["ma"] for r in members
                  if float(r["gtdg_tb20_ty"] or 0) >= MIN_GTGD_TY]
        if len(picked) < MIN_BASKET:
            picked = [r["ma"] for r in members[:MIN_BASKET]]
        for code in FORCED.get(name, []):
            if code not in picked:
                picked.append(code)
        baskets[name] = picked
    baskets[THEME] = [c for c in theme if c not in EXCLUDED[THEME]]
    return baskets


def ticker_return(prev_day, prev_close, day, close):
    if not (prev_close and close) or prev_close <= 0 or close <= 0:
        return None
    gap = (date.fromisoformat(day) - date.fromisoformat(prev_day)).days
    if gap <= 0 or gap > MAX_GAP_DAYS:
        return None
    r = close / prev_close - 1.0
    return r if abs(r) <= MAX_ABS_RETURN else None


def latest_sector_returns(histories, target_date, baskets=None):
    """{"date", "returns": {sector: r}} for one session.

    histories: {code: {day: (o,h,l,c,v)}} as in build_rs_latest.py.
    A sector is omitted when no basket ticker has a usable return.
    """
    baskets = baskets or load_baskets()
    returns = {}
    for name, codes in baskets.items():
        vals = []
        for code in codes:
            bars = histories.get(code)
            if not bars or target_date not in bars:
                continue
            days = sorted(d for d in bars if d < target_date)
            if not days:
                continue
            r = ticker_return(days[-1], bars[days[-1]][3],
                              target_date, bars[target_date][3])
            if r is not None:
                vals.append(r)
        if vals:
            returns[name] = round(sum(vals) / len(vals), 6)
    return {"date": target_date, "returns": returns} if returns else None


def fetch_closes(code, retries=3):
    now = int(time.time()) + 86400
    last = None
    for attempt in range(retries):
        try:
            r = session().get(
                HISTORY_URL,
                params={"symbol": code, "resolution": "D",
                        "from": HISTORY_FROM, "to": now},
                timeout=30)
            r.raise_for_status()
            d = r.json()
            if d.get("s") != "ok" or not d.get("t"):
                return None
            bars = {}
            for i, ts in enumerate(d["t"]):
                day = datetime.fromtimestamp(
                    ts, timezone.utc).date().isoformat()
                bars[day] = d["c"][i]
            return bars
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"WARNING: fetch failed for {code}: {last}", file=sys.stderr)
    return None


def build_sectors_history():
    started = time.time()
    baskets = load_baskets()
    codes = sorted({c for v in baskets.values() for c in v})
    closes, failures = {}, []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_closes, c): c for c in codes}
        for fut in as_completed(futs):
            bars = fut.result()
            if bars:
                closes[futs[fut]] = bars
            else:
                failures.append(futs[fut])
    print(f"Sectors fetched {len(closes)}/{len(codes)}; "
          f"failures {sorted(failures)}")
    if len(failures) > 0.2 * len(codes):
        print("ERROR: >20% fetch failures; writing nothing.",
              file=sys.stderr)
        return 1
    # Per-ticker usable returns by date, then sector means.
    rets = {}
    for code, bars in closes.items():
        days = sorted(bars)
        out = {}
        for prev, day in zip(days, days[1:]):
            r = ticker_return(prev, bars[prev], day, bars[day])
            if r is not None:
                out[day] = r
        rets[code] = out
    dates = sorted({d for out in rets.values() for d in out})
    if not dates:
        print("ERROR: no sector dates; writing nothing.", file=sys.stderr)
        return 1
    series = {}
    for name, members in baskets.items():
        values, level = [], None
        for day in dates:
            vals = [rets[c][day] for c in members
                    if c in rets and day in rets[c]]
            if vals:
                level = (100.0 if level is None else level) * \
                    (1.0 + sum(vals) / len(vals))
            values.append(None if level is None else round(level, 3))
        series[name] = values
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "dates": dates,
        "sectors": series,
        "baskets": baskets,
    }
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    for path in OUT_PATHS:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    basket_doc = {
        "updated_at": payload["updated_at"],
        "rule": ("GTGD TB20 >= 1 ty; thin sector = 8 most liquid; "
                 "Van forced tickers added; VIC out of Bat dong san; "
                 "Dau tu cong = all 22 theme tickers, no HPG"),
        "baskets": baskets,
    }
    tmp = BASKETS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(basket_doc, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, BASKETS_PATH)
    print(f"Sectors {dates[0]}..{dates[-1]} ({len(dates)} sessions), "
          f"{len(baskets)} lines, {len(text)} bytes, "
          f"{time.time() - started:.0f}s")
    for name, members in baskets.items():
        print(f"  {name}: {len(members)} ma")
    return 0


if __name__ == "__main__":
    sys.exit(build_sectors_history())
