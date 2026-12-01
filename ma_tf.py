"""Timeframe test of the MA-squeeze breakout rule: 1H, 2H, 4H, 8H, 1D (all resampled from 1H candles, MEXC futures, ~540 days, 150 coins).
Rule as before: squeeze (SMA 5/10/20/30/60 spread <= S% on >= 10 of the last 20 bars, S in 2,3,5), first close above all five with MA5 > MA10, entry next open (+0.1%),
stop = lowest low of last 10 bars (-0.3%, skip if > 15% away), exit = first close below MA10 (-0.1% slippage) or stop, cap per timeframe. Net = gross - fees 0.16% - exit slippage.
Selection of S on the first 60% of signal times, test on the last 40%; controls: random bars and random up-trend bars with the same exit. Extra: 2H entry delayed by 1 hour (what the live scanner does)."""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
DAYS = 540
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(777)
SQ = (2.0, 3.0, 5.0)
PER = (5, 10, 20, 30, 60)
COST = 0.16 + 0.1
TFS = {"1س": (1, 240), "2س": (2, 120), "4س": (4, 90), "8س": (8, 60), "يومي": (24, 40)}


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


def resample(m, hours):
    if hours == 1:
        return m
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


def exit_trade(m, M10, i, e, stop, cap):
    L, C = m["low"], m["close"]
    end = min(len(C) - 1, i + 1 + cap)
    for j in range(i + 1, end + 1):
        if L[j] <= stop:
            return (stop / e - 1) * 100
        if C[j] < M10[j]:
            return (C[j] / e - 1) * 100
    return (C[end] / e - 1) * 100


def work(sym):
    h1 = fetch(sym, DAYS)
    out = []
    if len(h1["time"]) < 2000:
        return out
    h1t = h1["time"]; h1o = h1["open"]
    for tfn, (hrs, cap) in TFS.items():
        m = resample(h1, hrs)
        n = len(m["time"])
        if n < 140:
            continue
        O, H, L, C = m["open"], m["high"], m["low"], m["close"]
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER])
        spread = (top - bot) / C * 100
        last = {s: -99 for s in SQ}
        for i in range(80, n - 2):
            if not (C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i]):
                continue
            stop = L[i - 9:i + 1].min() * 0.997
            e = O[i + 1] * 1.001
            if e <= stop or (e - stop) / e > 0.15:
                continue
            g = exit_trade(m, M[10], i, e, stop, cap) - COST
            gd = None
            if tfn == "2س":
                tdel = int(m["time"][i + 1]) + 3600
                j1 = int(np.searchsorted(h1t, tdel))
                if j1 < len(h1t) and h1t[j1] == tdel:
                    ed = h1o[j1] * 1.001
                    if ed > stop and (ed - stop) / ed <= 0.15:
                        gd = exit_trade(m, M[10], i, ed, stop, cap) - COST
            for s in SQ:
                if (spread[i - 20:i] <= s).sum() >= 10 and i - last[s] >= 30:
                    last[s] = i
                    out.append((sym, tfn, s, int(m["time"][i + 1]), g, gd, "T"))
        for _ in range(30):
            i = int(rng.integers(80, n - cap - 5))
            e = O[i + 1] * 1.001
            stop = L[i - 9:i + 1].min() * 0.997
            if e <= stop or (e - stop) / e > 0.15:
                continue
            g = exit_trade(m, M[10], i, e, stop, cap) - COST
            out.append((sym, tfn, 0, int(m["time"][i + 1]), g, None, "C_all"))
            if C[i] > M[10][i] > M[20][i]:
                out.append((sym, tfn, 0, int(m["time"][i + 1]), g, None, "C_up"))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
print(f"عملات {len(tick)} · لحظات {len(res)}")


def boot(v):
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(1500)], [2.5, 97.5])


print(f"\n{'الفريم':6s} {'S':>4s} {'n تدريب':>8s} {'تدريب':>8s} | {'n اختبار':>8s} {'فوز':>5s} {'متوسط الاختبار':>15s} {'CI':>16s} {'وسيط':>7s} | {'عشوائي':>8s} {'عشوائي صاعد':>11s}")
rows = []
for tfn in TFS:
    T = [r for r in res if r[1] == tfn and r[6] == "T"]
    if len(T) < 100:
        print(f"{tfn:6s} إشارات قليلة ({len(T)})"); continue
    cut = np.quantile([r[3] for r in T], 0.6)
    best = None
    for s in SQ:
        tr = [r[4] for r in T if r[2] == s and r[3] < cut]
        if len(tr) >= 30 and (best is None or np.mean(tr) > best[0]):
            best = (np.mean(tr), s, len(tr))
    if best is None:
        continue
    s = best[1]
    te = np.array([r[4] for r in T if r[2] == s and r[3] >= cut])
    ca = np.array([r[4] for r in res if r[1] == tfn and r[6] == "C_all" and r[3] >= cut]); cu = np.array([r[4] for r in res if r[1] == tfn and r[6] == "C_up" and r[3] >= cut])
    if len(te) < 15:
        continue
    lo, hi = boot(te)
    print(f"{tfn:6s} {s:3.0f}% {best[2]:8d} {best[0]:+7.2f}% | {len(te):8d} {np.mean(te>0)*100:4.0f}% {te.mean():+14.2f}% {lo:+7.2f}..{hi:+6.2f} {np.median(te):+6.2f}% | {ca.mean():+7.2f}% {cu.mean() if len(cu) else float('nan'):+10.2f}%")
    rows.append((tfn, s, te.mean(), ca.mean()))
print("\n== أثر تأخر الدخول ساعة (فريم ساعتين، كل الفترة، انضغاط 2%)")
a = [(r[4], r[5]) for r in res if r[1] == "2س" and r[6] == "T" and r[2] == 2.0 and r[5] is not None]
if a:
    x = np.array([p for p, _ in a]); d = np.array([q for _, q in a])
    print(f"  دخول عند افتتاح الشمعة التالية: n={len(x)} متوسط {x.mean():+.2f}% · فوز {np.mean(x>0)*100:.0f}%")
    print(f"  دخول بعد ساعة إضافية (كما يفعل الماسح): متوسط {d.mean():+.2f}% · فوز {np.mean(d>0)*100:.0f}% · الفرق {d.mean()-x.mean():+.2f} نقطة")
print("\n== كل الفترة (S=3%): متوسط الصفقة لكل فريم")
for tfn in TFS:
    v = np.array([r[4] for r in res if r[1] == tfn and r[6] == "T" and r[2] == 3.0])
    if len(v) > 30:
        print(f"  {tfn}: n={len(v)} · فوز {np.mean(v>0)*100:.0f}% · متوسط {v.mean():+.2f}% · وسيط {np.median(v):+.2f}%")
