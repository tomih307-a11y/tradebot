"""Which timeframe is best for the scanner's squeeze-breakout rule? 15m, 30m, 1H, 2H, 4H, 8H, 1D.
Set A: base 15m candles, last 200 days (15m,30m,1H,2H,4H). Set B: base 1H candles, ~540 days (1H,2H,4H,8H,1D). 150 liquid MEXC futures coins.
Rule: SMA 5/10/20/30/60 spread <= S% on >=10 of last 20 bars (S=1.5 and 3), first close above all five, MA5>MA10; entry next open +0.1%;
stop = lowest low of last 10 bars -0.3% (skip if >15% away); exit first close below MA10 or stop, max 72h; costs 0.26%. Time split 60/40; random-entry control; also breakout volume >=2x."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(5)
PER = (5, 10, 20, 30, 60); COST = 0.26
SETS = {"A": ("Min15", 900, 200, {"15د": 900, "30د": 1800, "1س": 3600, "2س": 7200, "4س": 14400}),
        "B": ("Min60", 3600, 540, {"1س": 3600, "2س": 7200, "4س": 14400, "8س": 28800, "يومي": 86400})}


def fetch(sym, itv, step, days):
    a, b = now - days * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close", "vol")}
    while a < b:
        e = min(a + step * 1500, b); d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval={itv}&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            for k in out: out[k] += d[k]
        a = e
    seen, keep = set(), []
    for i, t in enumerate(out["time"]):
        if t not in seen: seen.add(t); keep.append(i)
    return {k: np.array([out[k][i] for i in keep], float) for k in out}


def resample(m, base, secs):
    if secs == base: return m
    t = (m["time"] // secs).astype(int); need = secs // base
    O, H, Lo, C, T, V = [], [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < need: continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); Lo.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * secs)); V.append(m["vol"][sel].sum())
    return {k: np.array(v) for k, v in zip(("open", "high", "low", "close", "time", "vol"), (O, H, Lo, C, T, V))}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def trade(m, M10, i, e, stop, cap):
    Lo, C = m["low"], m["close"]; end = min(len(C) - 1, i + cap)
    for j in range(i + 1, end + 1):
        if Lo[j] <= stop: return (stop / e - 1) * 100 - COST
        if C[j] < M10[j]: return (C[j] / e - 1) * 100 - COST
    return (C[end] / e - 1) * 100 - COST


def work(args):
    sym, sk = args
    itv, base, days, tfs = SETS[sk]
    d = fetch(sym, itv, base, days); out = []
    if len(d["time"]) < days * 86400 / base * 0.6: return out
    for name, secs in tfs.items():
        m = resample(d, base, secs); n = len(m["time"])
        if n < 150: continue
        O, H, Lo, C, V = m["open"], m["high"], m["low"], m["close"], m["vol"]
        cap = max(5, int(72 * 3600 / secs))
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER]); sp = (top - bot) / C * 100
        last = {1.5: -99, 3.0: -99}
        for i in range(80, n - 2):
            stop = Lo[i - 9:i + 1].min() * 0.997; e = O[i + 1] * 1.001
            if e <= stop or (e - stop) / e > 0.15: continue
            if C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i]:
                vr = V[i] / (V[i - 20:i].mean() or 1e-9)
                g = None
                for s in (1.5, 3.0):
                    if (sp[i - 20:i] <= s).sum() >= 10 and i - last[s] >= 30:
                        last[s] = i
                        g = trade(m, M[10], i, e, stop, cap) if g is None else g
                        out.append((sk, name, "T", s, int(m["time"][i + 1]), g, vr))
            elif rng.random() < 0.01:
                out.append((sk, name, "C", 0, int(m["time"][i + 1]), trade(m, M[10], i, e, stop, cap), 0))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
jobs = [(s, k) for k in SETS for s in syms]
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(work, jobs) for r in part]
print(f"عملات {len(syms)} · سجلات {len(R)}")


def ci(v):
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(1500)], [2.5, 97.5])


def row(label, v):
    v = np.array(v, float)
    if len(v) < 15: return f"{label}: n={len(v)} (قليل)"
    lo, hi = ci(v)
    return f"{label}: n={len(v):5d} · رابحة {np.mean(v>0)*100:3.0f}% · متوسط {v.mean():+6.2f}% (CI {lo:+.2f}..{hi:+.2f}) · وسيط {np.median(v):+5.2f}% · بدون أفضل 5: {np.sort(v)[:-5].mean():+.2f}%"


for sk, (itv, base, days, tfs) in SETS.items():
    print(f"\n################ المجموعة {sk}: شموع {itv} · {days} يوماً")
    for s in (1.5, 3.0):
        print(f"\n== انضغاط ≤{s}% — كل فريم: (كل الفترة) | (اختبار آخر 40%) | عشوائي الاختبار | الاختبار مع حجم≥2×")
        for name in tfs:
            T = [r for r in R if r[0] == sk and r[1] == name and r[2] == "T" and r[3] == s]
            C = [r for r in R if r[0] == sk and r[1] == name and r[2] == "C"]
            if len(T) < 30: print(f"{name}: إشارات قليلة ({len(T)})"); continue
            cut = np.quantile([r[4] for r in T], 0.6)
            te = [r for r in T if r[4] >= cut]
            print(f"-- {name}")
            print("   " + row("كل الفترة   ", [r[5] for r in T]))
            print("   " + row("اختبار      ", [r[5] for r in te]))
            print("   " + row("عشوائي      ", [r[5] for r in C if r[4] >= cut]))
            print("   " + row("اختبار حجم≥2×", [r[5] for r in te if r[6] >= 2]))
