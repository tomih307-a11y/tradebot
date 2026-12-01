"""Does touching the volume-profile POC before the squeeze breakout change the result?  Frames 2H and 4H (from 1H candles, 150 coins, ~540 days).
Signal and trade = the scanner's squeeze breakout (stop: lowest low of 10 bars, exit: first close below MA10, max 72h, costs 0.26%).
Volume profile: each bar's volume spread uniformly over its high-low range into 60 price bins; POC = bin with the most volume.
Family A: POC from the W bars ending just before the breakout (W=60,120); 'touch' = any bar's range in the last T bars (5,10,20) contains the POC.
Family B: POC from the 100 bars that PRECEDE the squeeze window (ending 20 bars before breakout); 'touch' = price reached it during the squeeze window (the last 20 bars).
Extra: breakout close above POC, and distance of the breakout close from POC. Compared: touched vs not touched (all period, last 40%), bootstrap CI of the difference."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scanner as S

now = int(time.time()); DAYS = 540
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(4)
PER = (5, 10, 20, 30, 60); COST = 0.26; NB = 60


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
    O, H, Lo, C, T, V = [], [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < hours: continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); Lo.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600)); V.append(m["vol"][sel].sum())
    return {k: np.array(v) for k, v in zip(("open", "high", "low", "close", "time", "vol"), (O, H, Lo, C, T, V))}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def poc(H, Lo, V):
    lo, hi = Lo.min(), H.max()
    if hi <= lo: return None
    edges = np.linspace(lo, hi, NB + 1); prof = np.zeros(NB)
    for h, l, v in zip(H, Lo, V):
        if v <= 0: continue
        a = np.clip((np.minimum(edges[1:], h) - np.maximum(edges[:-1], l)), 0, None)
        s = a.sum()
        if s > 0: prof += v * a / s
        else: prof[min(NB - 1, int((l - lo) / (hi - lo) * NB))] += v
    k = int(prof.argmax()); return (edges[k] + edges[k + 1]) / 2


def work(sym):
    h1 = fetch(sym); out = []
    if len(h1["time"]) < 2500: return out
    for hrs in (2, 4):
        m = resample(h1, hrs); n = len(m["time"])
        if n < 260: continue
        O, H, Lo, C, V = m["open"], m["high"], m["low"], m["close"], m["vol"]
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER]); sp = (top - bot) / C * 100
        cap = max(5, 72 // hrs); last = -99
        for i in range(130, n - 2):
            if not (C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i] and (sp[i - 20:i] <= 3.0).sum() >= 10 and i - last >= 30): continue
            e = O[i + 1] * 1.001; stop = Lo[i - 9:i + 1].min() * 0.997
            if e <= stop or (e - stop) / e > 0.15: continue
            last = i
            end = min(n - 1, i + 1 + cap); r_ = (C[end] / e - 1) * 100
            for j in range(i + 1, end + 1):
                if Lo[j] <= stop: r_ = (stop / e - 1) * 100; break
                if C[j] < M[10][j]: r_ = (C[j] / e - 1) * 100; break
            row = {"hrs": hrs, "t": int(m["time"][i + 1]), "ret": r_ - COST}
            for W in (60, 120):
                p = poc(H[i - W:i], Lo[i - W:i], V[i - W:i])
                if p is None: continue
                row[f"above{W}"] = C[i] > p
                row[f"dist{W}"] = (C[i] / p - 1) * 100
                for T in (5, 10, 20):
                    row[f"A{W}_{T}"] = bool(((Lo[i - T:i + 1] <= p) & (H[i - T:i + 1] >= p)).any())
            pb = poc(H[i - 120:i - 20], Lo[i - 120:i - 20], V[i - 120:i - 20])
            if pb is not None:
                row["B"] = bool(((Lo[i - 20:i + 1] <= pb) & (H[i - 20:i + 1] >= pb)).any())
                row["B_above"] = C[i] > pb
            out.append(row)
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(work, syms) for r in part]
print(f"عملات {len(syms)} · إشارات {len(R)}")


def cmp(label, rows, key):
    a = np.array([r["ret"] for r in rows if r.get(key) is True]); b = np.array([r["ret"] for r in rows if r.get(key) is False])
    if len(a) < 20 or len(b) < 20:
        return f"  {label:34s} عينة قليلة (لمس {len(a)} / لم يلمس {len(b)})"
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(1500)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return (f"  {label:34s} لمس n={len(a):4d} رابحة {np.mean(a>0)*100:3.0f}% متوسط {a.mean():+6.2f}% وسيط {np.median(a):+5.2f}% | لم يلمس n={len(b):4d} رابحة {np.mean(b>0)*100:3.0f}% متوسط {b.mean():+6.2f}% وسيط {np.median(b):+5.2f}% | الفرق {a.mean()-b.mean():+5.2f} (CI {lo:+.2f}..{hi:+.2f})")


for hrs in (2, 4):
    rows = [r for r in R if r["hrs"] == hrs]
    cut = np.quantile([r["t"] for r in rows], 0.6)
    for nm, sub in (("كل الفترة", rows), ("اختبار آخر 40%", [r for r in rows if r["t"] >= cut]), ("الـ60% الأولى", [r for r in rows if r["t"] < cut])):
        print(f"\n######## فريم {hrs} ساعة · {nm} · إشارات {len(sub)} · متوسط الكل {np.mean([r['ret'] for r in sub]):+.2f}%")
        for W in (60, 120):
            for T in (5, 10, 20):
                print(cmp(f"A: POC({W} شمعة) لُمس آخر {T}", sub, f"A{W}_{T}"))
            print(cmp(f"إغلاق الاختراق فوق POC({W})", sub, f"above{W}"))
        print(cmp("B: POC ما قبل الانضغاط لُمس أثناءه", sub, "B"))
        print(cmp("B: الإغلاق فوق POC ما قبل الانضغاط", sub, "B_above"))
rows = [r for r in R if r["hrs"] == 4 and "dist60" in r]
d = np.array([r["dist60"] for r in rows]); ret = np.array([r["ret"] for r in rows])
print("\nمسافة إغلاق الاختراق عن POC(60) على 4س، حسب الشرائح:")
for lo_, hi_ in ((-99, -3), (-3, 0), (0, 3), (3, 8), (8, 999)):
    s = (d >= lo_) & (d < hi_)
    if s.sum() >= 15: print(f"  [{lo_:+}..{hi_:+}) n={s.sum():4d} متوسط {ret[s].mean():+.2f}% رابحة {np.mean(ret[s]>0)*100:.0f}%")
