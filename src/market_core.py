#!/usr/bin/env python3
"""Market Core breadth counts (Van, 2026-12-09).

Universe: all listed 3-character tickers. A ticker is counted on a
session only when its 10-session average traded value is strictly
above 10 billion VND: MA(C*V,10) > 10,000,000 in VNDirect units
(C in thousand VND, V in shares). For EMA20/50/100 it is counted as
above when Close > EMA and under when Close < EMA; exactly equal is
counted in neither. AbovePct = 100*above/(above+under).

Histories use the build_rs_latest.py shape:
{code: {day: (open, high, low, close, volume)}}.
"""

CORE_EMAS = (20, 50, 100)
CORE_LIQ_MIN = 10_000_000  # strictly greater than 10 ty VND


def compute_market_core(histories, start_date=None):
    """Return {dates, ema20:{above,under}, ema50:..., ema100:...}.

    EMA is seeded with the first close (AmiBroker-style recursive EMA
    over the fetched history). Counts start once a ticker has at
    least 100 bars and a full 10-bar liquidity window, so EMA100 is
    not counted from a handful of sessions.
    """
    counts = {length: {} for length in CORE_EMAS}  # day -> [above, under]
    for code, bars in histories.items():
        if len(code) != 3 or not bars:
            continue
        days = sorted(bars)
        closes = [bars[d][3] for d in days]
        volumes = [bars[d][4] for d in days]
        emas = {length: None for length in CORE_EMAS}
        turnover_run = 0.0
        for i, day in enumerate(days):
            close = closes[i]
            if not close or close <= 0:
                continue
            for length in CORE_EMAS:
                k = 2.0 / (length + 1)
                emas[length] = close if emas[length] is None else (
                    emas[length] + (close - emas[length]) * k)
            turnover_run += close * volumes[i]
            if i >= 10:
                turnover_run -= closes[i - 10] * volumes[i - 10]
            if i < 99 or turnover_run / 10.0 <= CORE_LIQ_MIN:
                continue
            if start_date and day < start_date:
                continue
            for length in CORE_EMAS:
                slot = counts[length].setdefault(day, [0, 0])
                if close > emas[length]:
                    slot[0] += 1
                elif close < emas[length]:
                    slot[1] += 1
    dates = sorted({d for length in CORE_EMAS for d in counts[length]})
    out = {"dates": dates}
    for length in CORE_EMAS:
        out[f"ema{length}"] = {
            "above": [counts[length].get(d, [0, 0])[0] for d in dates],
            "under": [counts[length].get(d, [0, 0])[1] for d in dates],
        }
    return out


def latest_market_core(histories):
    """Latest-session core point for the 5-minute snapshot, or None."""
    core = compute_market_core(histories)
    if not core["dates"]:
        return None
    point = {"date": core["dates"][-1]}
    for length in CORE_EMAS:
        point[f"ema{length}"] = [
            core[f"ema{length}"]["above"][-1],
            core[f"ema{length}"]["under"][-1],
        ]
    return point
