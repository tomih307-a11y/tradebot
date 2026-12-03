"""Compare my PMO (variants tv/dp/ema, len1 in 4 and 35) with TradingView hover readings supplied by the user (BTCUSDT.P MEXC 1D). Read-only; writes tv_check.json"""
import json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import pmo_lib as L, pmo_fetch as F
U = lambda y, m, d: int(pd.Timestamp(y, m, d, tz="UTC").timestamp())
now = int(time.time()) // 86400 * 86400
d = F.klines("BTC_USDT", "Day1", now - 6 * 365 * 86400, now); d = d.reset_index(drop=True)
# TradingView hover readings (PMO, Signal, O, H, L, C) from the user's screenshots (chart UTC+4, daily bar named by date)
TV = {"2025-11-28": (-2.9, -7.3, 89410.2, 93067.2, 89410.2, 91341.1),
      "2023-08-13": (-0.1, -0.3, 29440.3, 29463.0, 29258.4, 29358.9),
      "2022-01-15": (-3.7, -5.9, 42834.9, 43791.0, 42544.0, 43122.3)}
out = {"bars": len(d), "first": int(d.time.iloc[0]), "last": int(d.time.iloc[-1]), "rows": []}
for variant in ("tv", "dp", "ema"):
    for l1 in (4, 35):
        p, s = L.pmo(d.close.values, len1=l1, variant=variant)
        for k, v in TV.items():
            y, m, dd = map(int, k.split("-")); t = U(y, m, dd); i = d.index[d.time == t]
            if not len(i): out["rows"].append(dict(date=k, variant=variant, len1=l1, missing=True)); continue
            i = int(i[0]); r = d.iloc[i]
            out["rows"].append(dict(date=k, variant=variant, len1=l1, pmo=round(float(p[i]), 3), sig=round(float(s[i]), 3), tv_pmo=v[0], tv_sig=v[1],
                                    d_pmo=round(float(p[i]) - v[0], 3), d_sig=round(float(s[i]) - v[1], 3), api_ohlc=[r.open, r.high, r.low, r.close], tv_ohlc=list(v[2:])))
json.dump(out, open("tv_check.json", "w"), indent=1)
df = pd.DataFrame(out["rows"]); print(df.drop(columns=["api_ohlc", "tv_ohlc"], errors="ignore").to_string())
for r in out["rows"]:
    if r.get("variant") == "tv" and r.get("len1") == 4: print(r["date"], "API OHLC", r["api_ohlc"], "TV OHLC", r["tv_ohlc"])
