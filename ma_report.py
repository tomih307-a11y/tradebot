"""Moving-average-only read of a coin (default EVAA_USDT): SMA 5/10/20/30/60 on 1H, 2H, 4H and Daily: values, price distance, slopes, alignment, recent crosses, pullback levels."""
import sys
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import scanner as S

COIN = (sys.argv[1] if len(sys.argv) > 1 else "EVAA").upper(); SYM = COIN + "_USDT"
now = int(time.time())
dt4 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%d %H:%M")   # UTC+3 as the user's chart


def fetch(itv, days, step):
    a, b = now - days * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{SYM}?interval={itv}&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            for k in out:
                out[k] += d[k]
        a = e
    seen, keep = set(), []
    for i, t in enumerate(out["time"]):
        if t not in seen:
            seen.add(t); keep.append(i)
    return {k: np.array([out[k][i] for i in keep], float) for k in out}


def resample(m, hours):
    t = (m["time"] // (hours * 3600)).astype(int)
    O, H, L, C, T = [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600))
    return {"time": np.array(T), "open": np.array(O), "high": np.array(H), "low": np.array(L), "close": np.array(C)}


def sma(x, n):
    r = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        r[i] = x[i - n + 1:i + 1].mean()
    return r


h1 = fetch("Min60", 40, 3600)
tk = next(x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"] == SYM)
price = float(tk["lastPrice"])
print(f"==== {COIN}/USDT (MEXC) · {dt4(now)} (UTC+3) · السعر {price} · 24س {float(tk.get('riseFallRate') or 0)*100:+.1f}% · حجم {float(tk.get('amount24') or 0)/1e6:.0f}م$")
d1 = fetch("Day1", 200, 86400)
FR = {"ساعة": h1, "ساعتان": resample(h1, 2), "4 ساعات": resample(h1, 4), "يومي": d1}
PER = (5, 10, 20, 30, 60)
for nm, m in FR.items():
    C = m["close"]
    if len(C) < 65:
        print(f"\n== {nm}: بيانات قليلة"); continue
    M = {p: sma(C, p) for p in PER}
    i = len(C) - 1
    last_closed = i - 1
    print(f"\n== {nm}: آخر إغلاق مكتمل {C[last_closed]:.4g} · السعر الحالي {price:.4g}")
    order = sorted(PER, key=lambda p: -M[p][i])
    aligned = all(M[PER[k]][i] > M[PER[k + 1]][i] for k in range(len(PER) - 1))
    print("   ترتيب المتوسطات من الأعلى: " + " > ".join(f"MA{p}" for p in order) + (" (مرتبة صاعدة تماماً)" if aligned else ""))
    for p in PER:
        slope = (M[p][i] / M[p][i - 3] - 1) * 100
        print(f"   MA{p:<2d} {M[p][i]:10.4g} · السعر {'فوق' if price>M[p][i] else 'تحت'} بـ {abs(price/M[p][i]-1)*100:5.1f}% · ميل آخر 3 شموع {slope:+5.1f}%")
    # recent crosses of MA5/MA10 and MA10/MA20 in last 24 candles
    ev = []
    for a, b in ((5, 10), (10, 20)):
        for j in range(max(i - 24, 61), i + 1):
            if (M[a][j - 1] - M[b][j - 1]) * (M[a][j] - M[b][j]) < 0:
                ev.append(f"MA{a} {'فوق' if M[a][j]>M[b][j] else 'تحت'} MA{b} قبل {i-j} شمعة")
    print("   تقاطعات آخر 24 شمعة: " + ("، ".join(ev) if ev else "لا تقاطعات"))
    # last 6 candles vs MA10/MA20
    print("   آخر 6 إغلاقات: " + " ".join(f"{c:.4g}" for c in C[-6:]) + f" · قمة آخر 40 شمعة {m['high'][-40:].max():.5g} · أدنى إغلاق آخر 6 {C[-6:].min():.4g}")
    cl = [j for j in range(i - 5, i + 1) if C[j] < M[10][j]]
    print(f"   إغلاقات تحت MA10 في آخر 6 شموع: {len(cl)}")
