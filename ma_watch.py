"""Live scan with the user's 'circle' rule, NO BTC filter: 2H candles (from 1H), SMA 5/10/20/30/60 on liquid MEXC futures (24h turnover >= $1M, crypto only).
A) BROKE OUT: squeeze before (spread <= 3% on >= 10 of the 20 bars before the break) and the last closed 2H bar (or the one before) is the first close above ALL five averages with MA5 > MA10.
B) SQUEEZED, waiting: spread <= 3% now on >= 10 of the last 20 bars, price still inside/below the cluster; trigger = top of the cluster.
Entry = next open (current price), stop = lowest low of the last 10 bars (-0.3%), exit rule = first 2H close below MA10."""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
PER = (5, 10, 20, 30, 60)
u3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%d %H:%M")


def fetch(sym, days):
    a, b = now - days * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + 3600 * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval=Min60&start={a}&end={e}")["data"]; break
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


def resample(m, hours=2):
    t = (m["time"] // (hours * 3600)).astype(int)
    O, H, L, C, T = [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < hours:
            continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600))
    return {"time": np.array(T), "open": np.array(O), "high": np.array(H), "low": np.array(L), "close": np.array(C)}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def scan(sym):
    m = resample(fetch(sym, 25))
    if len(m["time"]) < 90:
        return None
    # drop the still-forming bar
    if m["time"][-1] + 7200 > now:
        m = {k: v[:-1] for k, v in m.items()}
    C, H, L = m["close"], m["high"], m["low"]
    M = {p: sma(C, p) for p in PER}
    top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER])
    spread = (top - bot) / C * 100
    n = len(C)
    res = {"sym": sym, "price": float(C[-1])}
    for back in (0, 1):
        i = n - 1 - back
        if C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i] and (spread[i - 20:i] <= 3).sum() >= 10:
            stop = L[i - 9:i + 1].min() * 0.997
            e = float(C[-1])
            if e > stop and (e - stop) / e <= 0.15:
                res.update({"kind": "A", "bars_ago": back, "stop": stop, "risk": (e - stop) / e * 100, "ma10": float(M[10][-1]), "spread": float(spread[i - 1]), "since_break": (C[-1] / C[i] - 1) * 100})
                return res
    i = n - 1
    if (spread[i - 19:i + 1] <= 3).sum() >= 10 and C[i] <= top[i] * 1.001:
        res.update({"kind": "B", "trigger": float(top[i]), "dist": (top[i] / C[i] - 1) * 100, "spread": float(spread[i]), "stop": float(L[i - 9:i + 1].min() * 0.997), "ma5_gt_ma10": bool(M[5][i] > M[10][i])})
        return res
    return None


tick = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"]}
det = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
uni = [s for s, t in tick.items() if s.endswith("_USDT") and s in det and S.is_crypto(det[s]) and float(t.get("amount24") or 0) >= 1e6
       and not s[:-5].endswith("STOCK") and s[:-5] not in ETF and s[:-5] not in STABLE]
print(f"عملات بسيولة ≥1 مليون$: {len(uni)} · {u3(now)} (UTC+3)")
with ThreadPoolExecutor(6) as ex:
    out = [r for r in ex.map(scan, uni) if r]
A = sorted([r for r in out if r["kind"] == "A"], key=lambda r: (r["bars_ago"], r["risk"]))
B = sorted([r for r in out if r["kind"] == "B"], key=lambda r: r["dist"])
print(f"\n== (أ) اخترقت لتوّها بعد انضغاط (آخر شمعتين): {len(A)}")
for r in A:
    t = tick[r["sym"]]
    print(f"  {r['sym'][:-5]:10s} السعر {r['price']:.5g} · قبل {r['bars_ago']} شمعة · منذ الاختراق {r['since_break']:+.1f}% · وقف {r['stop']:.5g} ({-r['risk']:.1f}%) · خروج: إغلاق ساعتين تحت MA10={r['ma10']:.5g} · انضغاط قبلها {r['spread']:.1f}% · حجم24س {float(t.get('amount24') or 0)/1e6:.1f}م$ · تغير24س {float(t.get('riseFallRate') or 0)*100:+.1f}%")
print(f"\n== (ب) منضغطة الآن وتنتظر الاختراق: {len(B)} (الأقرب إلى حافة الحزمة أولاً)")
for r in B[:15]:
    t = tick[r["sym"]]
    print(f"  {r['sym'][:-5]:10s} السعر {r['price']:.5g} · قاعدة الدخول: إغلاق ساعتين فوق {r['trigger']:.5g} ({r['dist']:+.1f}%) · وقف تحت {r['stop']:.5g} · عرض الانضغاط {r['spread']:.1f}% · MA5{'>' if r['ma5_gt_ma10'] else '<'}MA10 · حجم24س {float(t.get('amount24') or 0)/1e6:.1f}م$ · تغير24س {float(t.get('riseFallRate') or 0)*100:+.1f}%")
