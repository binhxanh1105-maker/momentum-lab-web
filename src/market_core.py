#!/usr/bin/env python3
"""Market Core breadth counts + Buy A/B bottom-signal counts.

Market Core (Van, 2026-12-09): universe all listed 3-character
tickers; counted only when 10-session average traded value is
strictly above 10 billion VND: MA(C*V,10) > 10,000,000 in VNDirect
units (C in thousand VND, V in shares). For EMA20/50/100 counted
above when Close > EMA, under when Close < EMA; equal in neither.

VNMIDCAP side (Van, 2026-12-18): counted ONLY on the 70 VNMIDCAP
constituents below (HOSE size-index constituents, ky thang 10/2026,
published 02/11/2026, effective 16/11/2026), with NO liquidity gate
(Van chose "dem du 70 ma"): every constituent with >=100 bars counts
above/below EMA20/50/100, so the latest-session total is 70 unless a
close exactly equals its EMA. The current basket is applied to the whole history
(the basket changes over time, like the sector baskets), so old
sessions are an approximation with today's constituents. Buy A & B
stays whole-market.

Buy A & B (Van's "Buy A & B Dashboard Ranked by RS" AFL, counted
per session instead of shown as cards): 3-char tickers, BarCount >
100 at the session, liquidity MA(C*1000*V,20) >= 1 billion VND,
i.e. MA(C*V,20) >= 1,000,000 in VNDirect units.
  Buy A: stoch = (C-LLV(L,27))/(HHV(H,27)-LLV(L,27))*100;
    trend = 5*EMA(stoch,5) - 3*EMA(EMA(stoch,5),3)
            - EMA(EMA(EMA(stoch,5),3),2);
    signal when trend crosses above 5 that session.
  Buy B: VARA1 = the AFL close-comparison expression (AND binds
    tighter than OR, as written); VARA4 = EMA(stoch5,4) with
    stoch5 over LLV/HHV 5; VARA5 = EMA(0.66699999*Ref(VARA4,-1)
    + 0.333*VARA4, 2); VARA6 = VARA5 < 24 AND O < MA(C,20);
    signal = VARA1 AND VARA6.
Counts per session: total (A or B, both counted once), a, b.
No RS/rank. EMA seeded with first value; a flat HHV==LLV window
carries the previous stochastic value (0 before the first).

Histories use the build_rs_latest.py shape:
{code: {day: (open, high, low, close, volume)}}.
"""

from collections import deque

CORE_EMAS = (20, 50, 100)
CORE_LIQ_MIN = 10_000_000  # strictly greater than 10 ty VND
BUYAB_LIQ_MIN = 1_000_000  # MA(C*V,20) >= 1 ty VND

VNMIDCAP_SOURCE = ("HOSE VNAllshare size-index constituents, "
                   "ky thang 10/2026, published 02/11/2026, "
                   "effective 16/11/2026")
VNMIDCAP_CODES = (
    "ANV", "BAF", "BMP", "BSI", "BVH", "BWE", "CII",
    "CMG", "CTD", "CTR", "CTS", "DBC", "DCM", "DGW",
    "DIG", "DPM", "DSE", "DXG", "EIB", "EVF", "FRT",
    "FTS", "GEE", "GEX", "GMD", "HAG", "HAH", "HCM",
    "HDG", "HHV", "HSG", "HT1", "KBC", "KDC", "KDH",
    "KOS", "MSB", "NAB", "NKG", "NLG", "NT2", "NVL",
    "OCB", "PAN", "PC1", "PDR", "PHR", "PLX", "PNJ",
    "POW", "PVD", "PVT", "REE", "SBT", "SIP", "SJS",
    "TAL", "TCH", "TPB", "VCG", "VCI", "VCK", "VGC",
    "VHC", "VIX", "VND", "VPI", "VPX", "VSC", "VTP",
)
_VNMIDCAP_SET = frozenset(VNMIDCAP_CODES)


def _ema(prev, value, length):
    if prev is None:
        return value
    return prev + (value - prev) * (2.0 / (length + 1))


def _push_extreme(dq, i, value, window, want_max):
    while dq and dq[0][0] <= i - window:
        dq.popleft()
    if want_max:
        while dq and dq[-1][1] <= value:
            dq.pop()
    else:
        while dq and dq[-1][1] >= value:
            dq.pop()
    dq.append((i, value))
    return dq[0][1]


def compute_market_core(histories, start_date=None):
    """Return {dates, ema20:{above,under}, ..., buyab:{total,a,b}}.

    Core counts start once a ticker has at least 100 bars and a full
    10-bar liquidity window. Buy A/B counts start at BarCount > 100.
    """
    counts = {length: {} for length in CORE_EMAS}  # day -> [above, under]
    counts_mid = {length: {} for length in CORE_EMAS}
    buyab = {}  # day -> [total, a, b]
    for code, bars in histories.items():
        if len(code) != 3 or not bars:
            continue
        days = sorted(bars)
        opens = [bars[d][0] for d in days]
        highs = [bars[d][1] for d in days]
        lows = [bars[d][2] for d in days]
        closes = [bars[d][3] for d in days]
        volumes = [bars[d][4] for d in days]
        emas = {length: None for length in CORE_EMAS}
        turnover10 = 0.0
        turnover20 = 0.0
        close20 = 0.0
        hh27, ll27, hh5, ll5 = deque(), deque(), deque(), deque()
        stoch27_prev = 0.0
        stoch5_prev = 0.0
        ema_s5 = ema_s5_3 = ema_s5_3_2 = None
        trend_prev = None
        vara4 = vara4_prev = vara5 = None
        for i, day in enumerate(days):
            close = closes[i]
            if not close or close <= 0:
                continue
            for length in CORE_EMAS:
                emas[length] = _ema(emas[length], close, length)
            turnover10 += close * volumes[i]
            if i >= 10:
                turnover10 -= closes[i - 10] * volumes[i - 10]
            turnover20 += close * volumes[i]
            if i >= 20:
                turnover20 -= closes[i - 20] * volumes[i - 20]
            close20 += close
            if i >= 20:
                close20 -= closes[i - 20]

            # --- Buy A trend ---
            hi27 = _push_extreme(hh27, i, highs[i], 27, True)
            lo27 = _push_extreme(ll27, i, lows[i], 27, False)
            stoch27 = (100.0 * (close - lo27) / (hi27 - lo27)
                       if hi27 > lo27 else stoch27_prev)
            stoch27_prev = stoch27
            ema_s5 = _ema(ema_s5, stoch27, 5)
            ema_s5_3 = _ema(ema_s5_3, ema_s5, 3)
            ema_s5_3_2 = _ema(ema_s5_3_2, ema_s5_3, 2)
            trend = 5 * ema_s5 - 3 * ema_s5_3 - ema_s5_3_2
            buy_a = (trend_prev is not None and trend_prev <= 5 < trend)
            trend_prev = trend

            # --- Buy B VARA ---
            hi5 = _push_extreme(hh5, i, highs[i], 5, True)
            lo5 = _push_extreme(ll5, i, lows[i], 5, False)
            stoch5 = (100.0 * (close - lo5) / (hi5 - lo5)
                      if hi5 > lo5 else stoch5_prev)
            stoch5_prev = stoch5
            vara4_prev = vara4
            vara4 = _ema(vara4, stoch5, 4)
            if vara4_prev is not None:
                vara5 = _ema(vara5,
                             0.66699999 * vara4_prev + 0.333 * vara4, 2)
            buy_b = False
            if i >= 5 and vara5 is not None and i >= 19:
                c1, c2 = closes[i - 1], closes[i - 2]
                c3, c4, c5 = closes[i - 3], closes[i - 4], closes[i - 5]
                vara1 = (
                    (close >= c1 and c1 >= c2 and c1 <= c3 and c2 <= c3
                     and (c4 > c2 or (c4 <= c2 and c5 >= c3)))
                    or (close >= c1 and c1 <= c2 and close >= c2
                        and (c3 > c1 or (c3 <= c1 and c4 >= c2)))
                )
                vara6 = vara5 < 24 and opens[i] < close20 / 20.0
                buy_b = bool(vara1 and vara6)

            if start_date and day < start_date:
                continue
            if i >= 99:
                # Midcap: all 70 constituents, no liquidity gate.
                if code in _VNMIDCAP_SET:
                    for length in CORE_EMAS:
                        mslot = counts_mid[length].setdefault(day, [0, 0])
                        if close > emas[length]:
                            mslot[0] += 1
                        elif close < emas[length]:
                            mslot[1] += 1
                # Whole market: liquidity gate applies.
                if turnover10 / 10.0 > CORE_LIQ_MIN:
                    for length in CORE_EMAS:
                        slot = counts[length].setdefault(day, [0, 0])
                        if close > emas[length]:
                            slot[0] += 1
                        elif close < emas[length]:
                            slot[1] += 1
            if (i >= 100 and (buy_a or buy_b)
                    and turnover20 / 20.0 >= BUYAB_LIQ_MIN):
                slot = buyab.setdefault(day, [0, 0, 0])
                slot[0] += 1
                if buy_a:
                    slot[1] += 1
                if buy_b:
                    slot[2] += 1
    dates = sorted({d for length in CORE_EMAS for d in counts[length]}
                   | {d for length in CORE_EMAS
                      for d in counts_mid[length]}
                   | set(buyab))
    out = {"dates": dates}
    for length in CORE_EMAS:
        out[f"ema{length}"] = {
            "above": [counts[length].get(d, [0, 0])[0] for d in dates],
            "under": [counts[length].get(d, [0, 0])[1] for d in dates],
        }
    out["midcap"] = {}
    for length in CORE_EMAS:
        out["midcap"][f"ema{length}"] = {
            "above": [counts_mid[length].get(d, [0, 0])[0] for d in dates],
            "under": [counts_mid[length].get(d, [0, 0])[1] for d in dates],
        }
    out["buyab"] = {
        "total": [buyab.get(d, [0, 0, 0])[0] for d in dates],
        "a": [buyab.get(d, [0, 0, 0])[1] for d in dates],
        "b": [buyab.get(d, [0, 0, 0])[2] for d in dates],
    }
    return out


def latest_market_core(histories):
    """Latest-session core + Buy A/B point for the 5-minute snapshot."""
    core = compute_market_core(histories)
    if not core["dates"]:
        return None
    point = {"date": core["dates"][-1]}
    for length in CORE_EMAS:
        point[f"ema{length}"] = [
            core[f"ema{length}"]["above"][-1],
            core[f"ema{length}"]["under"][-1],
        ]
    point["midcap"] = {
        f"ema{length}": [core["midcap"][f"ema{length}"]["above"][-1],
                          core["midcap"][f"ema{length}"]["under"][-1]]
        for length in CORE_EMAS
    }
    point["buyab"] = [core["buyab"]["total"][-1],
                      core["buyab"]["a"][-1],
                      core["buyab"]["b"][-1]]
    return point
