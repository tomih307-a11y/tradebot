"""Stop-distance test for the squeeze breakout on 2H and 4H (150 coins, ~540 days, 1H base). Exit: first close below MA10 or the stop, max 72h. Costs 0.26% of price.
Stop variants: low10 (current: lowest low of last 10 bars -0.3%), low5, bar (breakout bar low), atr (entry - 1.5 ATR14), ma20 (0.5% under MA20), clip6 (low10 but stop never farther than 6%).
Per variant: avg stop distance, win%, mean % per trade, mean R per trade (net of costs), and test-period (last 40%) numbers."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scanner as S

now = int(time.time()); DAYS = 540
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(2)
PER = (5, 10, 20, 30, 60); COST = 0.26
VARS = ("low10", "low5", "bar", "atr", "ma20", "clip6")


def fetch(sym):
    a, b = now - DAYS * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close", "vol")}
    while a < b:
        e = min(a + 3600 * 1000, b); d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval=Min60&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            for k in out: out[k] += d[k]
        a = e
    seen, keep = set(), []
    for i, t in enumerate(out["time"]):
        if t not in seen: seen.add(t); keep.append(i)
    return {k: np.array([out[k][i] for i in keep], float) for k in out}


def resample(m, hours):
    t = (m["time"] // (hours * 3600)).astype(int)
    O, H, Lo, C, T = [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < hours: continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); Lo.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600))
    return {k: np.array(v) for k, v in zip(("open", "high", "low", "close", "time"), (O, H, Lo, C, T))}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def work(sym):
    h1 = fetch(sym); out = []
    if len(h1["time"]) < 2500: return out
    for hrs in (2, 4):
        m = resample(h1, hrs); n = len(m["time"])
        if n < 150: continue
        O, H, Lo, C = m["open"], m["high"], m["low"], m["close"]
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER]); sp = (top - bot) / C * 100
        pc = np.concatenate([[C[0]], C[:-1]]); tr = np.maximum.reduce([H - Lo, abs(H - pc), abs(Lo - pc)]); atr = sma(tr, 14)
        cap = max(5, 72 // hrs); last = -99
        for i in range(80, n - 2):
            if not (C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i] and (sp[i - 20:i] <= 3.0).sum() >= 10 and i - last >= 30): continue
            e = O[i + 1] * 1.001
            low10 = Lo[i - 9:i + 1].min() * 0.997
            if e <= low10 or (e - low10) / e > 0.15: continue
            last = i
            stops = {"low10": low10, "low5": Lo[i - 4:i + 1].min() * 0.997, "bar": Lo[i] * 0.997, "atr": e - 1.5 * atr[i], "ma20": M[20][i] * 0.995,
                     "clip6": max(low10, e * 0.94)}
            row = {"hrs": hrs, "t": int(m["time"][i + 1])}
            end = min(n - 1, i + 1 + cap)
            for v, st in stops.items():
                if not (st < e * 0.999) :
                    st = e * 0.99                              # degenerate: stop above entry -> 1% stop
                risk = (e - st) / e * 100
                r_ = (C[end] / e - 1) * 100
                for j in range(i + 1, end + 1):
                    if Lo[j] <= st: r_ = (st / e - 1) * 100; break
                    if C[j] < M[10][j]: r_ = (C[j] / e - 1) * 100; break
                net = r_ - COST
                row[v] = (risk, net, net / risk)
            out.append(row)
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(work, syms) for r in part]
print(f"عملات {len(syms)} · إشارات {len(R)}")
for hrs in (2, 4):
    rows = [r for r in R if r["hrs"] == hrs]
    cut = np.quantile([r["t"] for r in rows], 0.6)
    print(f"\n######## فريم {hrs} ساعة · إشارات {len(rows)}")
    print(f"{'الوقف':8s} {'مسافة الوقف':>11s} | كل الفترة: {'رابحة':>6s} {'متوسط %':>8s} {'متوسط R':>8s} | اختبار 40%: {'رابحة':>6s} {'متوسط %':>8s} {'متوسط R':>8s} {'CI(R)':>16s} {'وسيط %':>7s}")
    for v in VARS:
        a = np.array([r[v] for r in rows]); te = np.array([r[v] for r in rows if r["t"] >= cut])
        ci = np.percentile([rng.choice(te[:, 2], len(te)).mean() for _ in range(1500)], [2.5, 97.5])
        print(f"{v:8s} {a[:,0].mean():10.1f}% | {np.mean(a[:,1]>0)*100:14.0f}% {a[:,1].mean():+8.2f} {a[:,2].mean():+8.3f} | {np.mean(te[:,1]>0)*100:19.0f}% {te[:,1].mean():+8.2f} {te[:,2].mean():+8.3f} {ci[0]:+7.2f}..{ci[1]:+.2f} {np.median(te[:,1]):+7.2f}")
