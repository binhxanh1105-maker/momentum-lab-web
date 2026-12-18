#!/usr/bin/env python3
"""Build IBD-style fundamental data for Van's 364-ticker universe.

Source: Vietcap IQ public company endpoints (the same backend vnstock's
VCI source uses):
  - /v1/company/{SYM}/financial-statement?section=INCOME_STATEMENT
    returns both annual (lengthReport=5) and quarterly rows, with
    standardized fields: isa3 net sales, isb38 bank total operating
    income, isi64 insurance net sales, isa16 pre-tax profit,
    isa20 profit after tax, isa22 parent profit, isa23 basic EPS.
  - /v1/company/{SYM}/statistics-financial: TTM ratios (PE, ROE,
    margins), shares used for market cap by period.
  - /v1/company/{SYM}/shareholder-structure: total shares and
    institution percentage ("Funds" in the IBD box).
  - /v2/company/search-bar: ICB industry group + company type for all
    tickers in one call.

Output data/fundamentals.json, one entry per universe ticker:
  annual:   [[year, eps_vnd, sales_bn, parent_profit_bn], ...] (8y)
  quarters: [[year, q, eps_vnd, sales_bn, parent_profit_bn,
              pretax_bn, public_date], ...] (last 12 quarters)
  eps_rating 1-99, smr_score 1-99, smr_rating A-E(+/-),
  growth_rate (annual EPS CAGR 3y, %), eps_ttm, shares, funds_pct,
  group (ICB level-3), roe, pretax/aftertax margins (TTM).

Rating method (IBD-like, proprietary IBD formulas are not public):
  EPS Rating: percentile rank across the 364 universe of a weighted
    score of latest-quarter parent-profit YoY (30%), prior-quarter
    YoY (20%), TTM parent-profit YoY (25%), 3y annual EPS CAGR (15%)
    and EPS stability (10%). Each component is percentile-ranked
    first, missing components are re-normalized out.
  SMR: percentile score of sales growth (avg YoY of last 3 quarters,
    40%), pre-tax margin TTM (20%), after-tax margin TTM (20%) and
    ROE TTM (20%); letter by quintile with +/- halves.
Quarterly EPS is derived as parent profit / shares outstanding that
quarter (reported quarterly EPS is 0 for securities firms and is
distorted by fund appropriations for some issuers). Annual EPS uses
the reported basic EPS, falling back to parent profit / shares.

Fail-visible: if >20% of the universe fails AND has no previous data
to keep, exit non-zero and write nothing.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNIVERSE_PATH = os.path.join(ROOT, "data", "universe.txt")
OUT_PATH = os.path.join(ROOT, "data", "fundamentals.json")
ICT = timezone(timedelta(hours=7))
BASE = "https://iq.vietcap.com.vn/api/iq-insight-service"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Origin": "https://trading.vietcap.com.vn",
    "Referer": "https://trading.vietcap.com.vn/",
}

_thread_local = __import__("threading").local()


def session():
    s = getattr(_thread_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        _thread_local.s = s
    return s


def fetch_json(url, params=None, retries=3):
    last = None
    for attempt in range(retries):
        try:
            r = session().get(url, params=params, timeout=25)
            r.raise_for_status()
            j = r.json()
            if isinstance(j, dict) and j.get("successful") is False:
                raise ValueError(f"API unsuccessful: {j.get('msg')}")
            return j.get("data") if isinstance(j, dict) else j
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"fetch failed {url}: {last}")


def num(row, field):
    v = row.get(field)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0


def sales_of(row, com_type):
    if com_type == "NH":
        fields = ("isb38", "isa3", "isa1")
    elif com_type == "BH":
        fields = ("isi64", "isi105", "isa3", "isa1")
    else:
        fields = ("isa3", "isa1", "isb38", "isi64")
    for f in fields:
        v = num(row, f)
        if v != 0:
            return v
    return 0.0


def parent_profit(row):
    v = num(row, "isa22")
    if v != 0:
        return v
    pat = num(row, "isa20")
    if pat != 0:
        return pat - num(row, "isa21")
    return 0.0


def pct_change(cur, prev, cap=500.0):
    if prev == 0 or cur is None or prev is None:
        return None
    v = (cur - prev) / abs(prev) * 100.0
    return max(-cap, min(cap, v))


def cagr(latest, old, years):
    if latest is None or old is None or latest <= 0 or old <= 0:
        return None
    v = ((latest / old) ** (1.0 / years) - 1.0) * 100.0
    return max(-90.0, v)  # display value uncapped; scoring caps at 200


def percentile_scores(values):
    """{key: raw} -> {key: 1..99 percentile, average ranks for ties}."""
    items = [(k, v) for k, v in values.items() if v is not None
             and isinstance(v, (int, float)) and math.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    out = {}
    n = len(items)
    if n == 0:
        return out
    if n == 1:
        return {items[0][0]: 50.0}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0  # 0-based
        score = 1.0 + 98.0 * avg_rank / (n - 1)
        for k in range(i, j + 1):
            out[items[k][0]] = score
        i = j + 1
    return out


def weighted_percentile(component_maps, weights):
    """component_maps: list of {ticker: raw}; returns {ticker: score}."""
    pct_maps = [percentile_scores(m) for m in component_maps]
    tickers = set()
    for m in pct_maps:
        tickers.update(m)
    out = {}
    for t in tickers:
        total_w = 0.0
        total = 0.0
        for pct, w in zip(pct_maps, weights):
            if t in pct:
                total += pct[t] * w
                total_w += w
        if total_w > 0:
            out[t] = total / total_w
    return out


def letter_from_score(score):
    if score is None:
        return None
    for threshold, letter in ((90, "A+"), (80, "A"), (70, "B+"),
                              (60, "B"), (50, "C+"), (40, "C"),
                              (30, "D+"), (20, "D"), (10, "E+")):
        if score >= threshold:
            return letter
    return "E"


def dedupe_rows(rows, today):
    """Keep the newest row per (yearReport, lengthReport); drop rows
    whose publicDate is still in the future."""
    best = {}
    for row in rows or []:
        year = row.get("yearReport")
        length = row.get("lengthReport")
        if not isinstance(year, int) or not isinstance(length, int):
            continue
        public = (row.get("publicDate") or "")[:10]
        if public and public > today:
            continue
        key = (year, length)
        stamp = (public, row.get("updateDate") or "")
        if key not in best or stamp >= best[key][0]:
            best[key] = (stamp, row)
    return [best[k][1] for k in sorted(best)]


def fetch_ticker(sym, meta, today):
    income = fetch_json(
        f"{BASE}/v1/company/{sym}/financial-statement",
        params={"section": "INCOME_STATEMENT", "period": "Q"})
    stats = fetch_json(f"{BASE}/v1/company/{sym}/statistics-financial")
    shstruct = fetch_json(f"{BASE}/v1/company/{sym}/shareholder-structure")
    if not isinstance(income, dict):
        raise ValueError("bad income payload")
    com_type = (meta or {}).get("comTypeCode") or "CT"

    shares_by_period = {}
    latest_stat = None
    for row in stats or []:
        year, quarter = row.get("yearReport"), row.get("quarter")
        shares = row.get("numberOfSharesMktCap")
        if isinstance(year, int) and isinstance(quarter, int) and shares:
            shares_by_period[(year, quarter)] = float(shares)
            if quarter <= 4 and (latest_stat is None or
                                 (year, quarter) > (latest_stat["yearReport"],
                                                     latest_stat["quarter"])):
                latest_stat = row
    shares_current = 0.0
    if isinstance(shstruct, dict) and shstruct.get("totalShares"):
        shares_current = float(shstruct["totalShares"])
    elif latest_stat and latest_stat.get("numberOfSharesMktCap"):
        shares_current = float(latest_stat["numberOfSharesMktCap"])
    funds_pct = None
    if isinstance(shstruct, dict) and isinstance(
            shstruct.get("institutionPercentage"), (int, float)):
        funds_pct = round(float(shstruct["institutionPercentage"]) * 100, 1)

    annual_rows = dedupe_rows(income.get("years"), today)
    quarter_rows = [r for r in dedupe_rows(income.get("quarters"), today)
                    if 1 <= r["lengthReport"] <= 4]

    annual = []
    for row in annual_rows[-8:]:
        year = row["yearReport"]
        parent = parent_profit(row)
        eps = num(row, "isa23")
        if eps == 0:
            shares = (shares_by_period.get((year, 5)) or
                      shares_by_period.get((year, 4)) or shares_current)
            eps = parent / shares if shares else 0.0
        annual.append([year, round(eps), round(sales_of(row, com_type) / 1e9, 1),
                       round(parent / 1e9, 1)])

    quarters = []
    qmap = {}
    for row in quarter_rows:
        year, q = row["yearReport"], row["lengthReport"]
        parent = parent_profit(row)
        shares = shares_by_period.get((year, q)) or shares_current
        eps = parent / shares if shares else 0.0
        entry = {
            "year": year, "q": q, "eps": eps,
            "sales": sales_of(row, com_type), "parent": parent,
            "pretax": num(row, "isa16"),
            "public": (row.get("publicDate") or "")[:10],
        }
        qmap[(year, q)] = entry
        quarters.append(entry)
    quarters_out = [[e["year"], e["q"], round(e["eps"]),
                     round(e["sales"] / 1e9, 1), round(e["parent"] / 1e9, 1),
                     round(e["pretax"] / 1e9, 1), e["public"]]
                    for e in quarters[-12:]]

    def q_at(offset):
        return quarters[offset] if len(quarters) >= -offset else None

    def yoy(entry, field):
        if not entry:
            return None
        prev = qmap.get((entry["year"] - 1, entry["q"]))
        return pct_change(entry[field], prev[field]) if prev else None

    latest_q = quarters[-1] if quarters else None
    prior_q = quarters[-2] if len(quarters) >= 2 else None
    ttm = quarters[-4:] if len(quarters) >= 4 else []
    ttm_prev = quarters[-8:-4] if len(quarters) >= 8 else []
    parent_ttm = sum(e["parent"] for e in ttm) if ttm else None
    parent_ttm_prev = sum(e["parent"] for e in ttm_prev) if ttm_prev else None
    sales_ttm = sum(e["sales"] for e in ttm) if ttm else None
    pretax_ttm = sum(e["pretax"] for e in ttm) if ttm else None

    eps_by_year = {a[0]: a[1] for a in annual}
    growth_rate = None
    if annual:
        last_year = annual[-1][0]
        growth_rate = cagr(eps_by_year.get(last_year),
                           eps_by_year.get(last_year - 3), 3)
        if growth_rate is None:
            growth_rate = cagr(eps_by_year.get(last_year),
                               eps_by_year.get(last_year - 5), 5)
    # EPS stability: steadier annual EPS growth scores higher.
    stability = None
    eps_series = [a[1] for a in annual[-6:]]
    growths = [pct_change(eps_series[i], eps_series[i - 1], cap=200.0)
               for i in range(1, len(eps_series)) if eps_series[i - 1] > 0]
    growths = [g for g in growths if g is not None]
    if len(growths) >= 2:
        positive_share = sum(1 for g in growths if g > 0) / len(growths)
        stability = -statistics.pstdev(growths) + 40.0 * positive_share

    sales_growths = [yoy(e, "sales") for e in quarters[-3:]]
    sales_growths = [g for g in sales_growths if g is not None]
    sales_growth_3q = (sum(sales_growths) / len(sales_growths)
                       if sales_growths else None)
    pretax_margin = (pretax_ttm / sales_ttm * 100
                     if sales_ttm and pretax_ttm is not None else None)
    aftertax_margin = (parent_ttm / sales_ttm * 100
                       if sales_ttm and parent_ttm is not None else None)
    if pretax_margin is not None:
        pretax_margin = max(-100.0, min(100.0, pretax_margin))
    if aftertax_margin is not None:
        aftertax_margin = max(-100.0, min(100.0, aftertax_margin))
    roe = None
    if latest_stat and isinstance(latest_stat.get("roe"), (int, float)):
        roe = max(-100.0, min(100.0, float(latest_stat["roe"]) * 100))
        if roe == 0:
            roe = None
    pe_stat = None
    if latest_stat and isinstance(latest_stat.get("pe"), (int, float)):
        pe_stat = float(latest_stat["pe"])

    group = ((meta or {}).get("icbLv3") or {}).get("name") or \
        ((meta or {}).get("icbLv2") or {}).get("name") or ""
    group2 = ((meta or {}).get("icbLv2") or {}).get("name") or group
    return {
        "annual": annual,
        "quarters": quarters_out,
        "growth_rate": round(growth_rate, 1) if growth_rate is not None else None,
        "eps_ttm": round(parent_ttm / shares_current)
                   if parent_ttm is not None and shares_current else None,
        "shares": int(shares_current) if shares_current else None,
        "funds_pct": funds_pct,
        "group": group,
        "group2": group2,
        "com_type": com_type,
        "latest_period": (f"Q{latest_q['q']}/{latest_q['year']}"
                          if latest_q else None),
        "roe": round(roe, 1) if roe is not None else None,
        "pretax_margin": round(pretax_margin, 1)
                         if pretax_margin is not None else None,
        "aftertax_margin": round(aftertax_margin, 1)
                           if aftertax_margin is not None else None,
        "_eps_components": [
            yoy(latest_q, "parent"),
            yoy(prior_q, "parent"),
            pct_change(parent_ttm, parent_ttm_prev)
            if parent_ttm is not None and parent_ttm_prev else None,
            min(growth_rate, 200.0) if growth_rate is not None else None,
            stability,
        ],
        "_smr_components": [sales_growth_3q, pretax_margin,
                            aftertax_margin, roe],
        "_pe_stat": pe_stat,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--symbols", default="")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        universe = [line.strip().upper() for line in fh if line.strip()]
    if args.symbols:
        universe = [s.strip().upper() for s in args.symbols.split(",")
                    if s.strip()]
    if args.limit:
        universe = universe[:args.limit]
    today = datetime.now(ICT).date().isoformat()

    search = fetch_json(f"{BASE}/v2/company/search-bar",
                        params={"language": 1})
    meta_by_code = {}
    for item in search or []:
        code = (item.get("code") or "").upper()
        if code:
            meta_by_code[code] = item

    old = {}
    if os.path.exists(OUT_PATH):
        try:
            with open(OUT_PATH, encoding="utf-8") as fh:
                old = (json.load(fh) or {}).get("tickers") or {}
        except Exception:  # noqa: BLE001
            old = {}

    results = {}
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_ticker, sym, meta_by_code.get(sym),
                               today): sym for sym in universe}
        done = 0
        for fut in as_completed(futures):
            sym = futures[fut]
            done += 1
            try:
                results[sym] = fut.result()
            except Exception as exc:  # noqa: BLE001
                failures.append(sym)
                print(f"WARNING: {sym} failed: {exc}", file=sys.stderr)
            if done % 50 == 0 or done == len(universe):
                print(f"fundamentals {done}/{len(universe)} "
                      f"ok={len(results)} fail={len(failures)}")

    missing = [s for s in failures if s not in old]
    if len(missing) > 0.2 * len(universe):
        print(f"ERROR: {len(missing)}/{len(universe)} tickers failed with "
              f"no previous data; writing nothing", file=sys.stderr)
        return 1
    for sym in failures:
        if sym in old:
            kept = dict(old[sym])
            kept["_eps_components"] = [None] * 5
            kept["_smr_components"] = [None] * 4
            kept["_pe_stat"] = None
            kept["stale"] = True
            results[sym] = kept

    eps_maps = [{s: results[s]["_eps_components"][i] for s in results}
                for i in range(5)]
    eps_scores = weighted_percentile(eps_maps, [30, 20, 25, 15, 10])
    eps_ratings = percentile_scores(eps_scores)
    smr_maps = [{s: results[s]["_smr_components"][i] for s in results}
                for i in range(4)]
    smr_scores = weighted_percentile(smr_maps, [40, 20, 20, 20])
    smr_percentiles = percentile_scores(smr_scores)

    pes = [r["_pe_stat"] for r in results.values()
           if r.get("_pe_stat") and 0 < r["_pe_stat"] < 100]
    median_pe = round(statistics.median(pes), 2) if pes else None

    # Ratings from financials more than 2 quarters behind the freshest
    # reporter in the universe are stale: null them, keep raw data.
    def period_key(text):
        if not text:
            return None
        q, year = text[1:].split("/")
        return int(year) * 4 + int(q)
    freshest = max((period_key(r.get("latest_period")) or 0
                    for r in results.values()), default=0)
    tickers = {}
    for sym in universe:
        if sym not in results:
            continue
        entry = {k: v for k, v in results[sym].items()
                 if not k.startswith("_")}
        rating = eps_ratings.get(sym)
        entry["eps_rating"] = int(round(rating)) if rating else None
        smr = smr_percentiles.get(sym)
        entry["smr_score"] = int(round(smr)) if smr else None
        entry["smr_rating"] = letter_from_score(smr)
        lag = freshest - (period_key(entry.get("latest_period")) or 0)
        if lag > 2:
            entry["stale"] = True
            entry["eps_rating"] = None
            entry["smr_score"] = None
            entry["smr_rating"] = None
        tickers[sym] = entry

    payload = {
        "updated_at": datetime.now(ICT).isoformat(timespec="seconds"),
        "source": "Vietcap IQ",
        "universe": len(universe),
        "count": len(tickers),
        "median_pe": median_pe,
        "tickers": tickers,
    }
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, OUT_PATH)
    print(f"wrote {OUT_PATH}: {len(tickers)} tickers, "
          f"failures={len(failures)}, median_pe={median_pe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
