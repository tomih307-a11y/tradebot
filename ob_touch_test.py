"""Does touching an ORDER BLOCK (LuxAlgo internal OB logic, luxalgo_ob.py) before the squeeze breakout change the result? Frames 2H/4H from 1H candles, 150 coins, ~540 days.
Same signal/trade as the scanner (stop low10, exit close<MA10, cap 72h, costs 0.26%). Features at the breakout bar i use only OBs alive at i (an OB counts at bar k only if created<=k).
touchK = a bullish OB zone was touched (bar range overlaps zone) in the last K bars; inside = close inside a bullish OB; near = bullish OB top within 3% below close; bear5 = bearish OB within 5% above (overhead).
Sanity checks printed first: how often the features fire on signals vs on random bars."""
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



import luxalgo_ob as LX


def feats(i, O, H, Lo, C, snaps):
    obs = snaps[i]
    bulls = [o for o in obs if o["bias"] == 1]; bears = [o for o in obs if o["bias"] == -1]
    f = {"has_ob": bool(obs), "has_bull": bool(bulls)}
    for K in (5, 10, 20):
        f[f"touch{K}"] = bool(any(any(Lo[k] <= o["hi"] and H[k] >= o["lo"] and k >= o["created"] for k in range(i - K, i + 1)) for o in bulls)) if bulls else False
    f["inside"] = bool(any(o["lo"] <= C[i] <= o["hi"] for o in bulls)) if bulls else False
    f["near"] = bool(any(0 <= C[i] / o["hi"] - 1 <= 0.03 for o in bulls)) if bulls else False
    f["bear5"] = bool(any(0 <= o["lo"] / C[i] - 1 <= 0.05 for o in bears)) if bears else False
    return f


def work(sym):
    h1 = fetch(sym); out = []
    if len(h1["time"]) < 2500: return out
    for hrs in (2, 4):
        m = resample(h1, hrs); n = len(m["time"])
        if n < 260: continue
        O, H, Lo, C = m["open"], m["high"], m["low"], m["close"]
        _, snaps = LX.run(O.tolist(), H.tolist(), Lo.tolist(), C.tolist())
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER]); sp = (top - bot) / C * 100
        cap = max(5, 72 // hrs); last = -99
        for i in range(130, n - 2):
            sig = C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i] and (sp[i - 20:i] <= 3.0).sum() >= 10 and i - last >= 30
            ctl = (not sig) and rng.random() < 0.01
            if not (sig or ctl): continue
            e = O[i + 1] * 1.001; stop = Lo[i - 9:i + 1].min() * 0.997
            if e <= stop or (e - stop) / e > 0.15: continue
            if sig: last = i
            end = min(n - 1, i + 1 + cap); r_ = (C[end] / e - 1) * 100
            for j in range(i + 1, end + 1):
                if Lo[j] <= stop: r_ = (stop / e - 1) * 100; break
                if C[j] < M[10][j]: r_ = (C[j] / e - 1) * 100; break
            row = {"hrs": hrs, "t": int(m["time"][i + 1]), "ret": r_ - COST, "sig": sig}
            row.update(feats(i, O, H, Lo, C, snaps))
            out.append(row)
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(work, syms) for r in part]
print(f"عملات {len(syms)} · سجلات {len(R)}")
KEYS = ("touch5", "touch10", "touch20", "inside", "near", "bear5")
LAB = {"touch5": "لمس أوردربلوك صاعد آخر 5 شموع", "touch10": "لمس آخر 10", "touch20": "لمس آخر 20", "inside": "الإغلاق داخل أوردربلوك صاعد", "near": "أوردربلوك صاعد تحت السعر ≤3%", "bear5": "أوردربلوك هابط فوق السعر ≤5% (عائق)"}


def cmp(label, rows, key):
    a = np.array([r["ret"] for r in rows if r[key]]); b = np.array([r["ret"] for r in rows if not r[key]])
    if len(a) < 20 or len(b) < 20:
        return f"  {label:38s} عينة قليلة (نعم {len(a)} / لا {len(b)})"
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(1500)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return (f"  {label:38s} نعم n={len(a):4d} رابحة {np.mean(a>0)*100:3.0f}% متوسط {a.mean():+6.2f}% وسيط {np.median(a):+5.2f}% | لا n={len(b):4d} رابحة {np.mean(b>0)*100:3.0f}% متوسط {b.mean():+6.2f}% وسيط {np.median(b):+5.2f}% | الفرق {a.mean()-b.mean():+5.2f} (CI {lo:+.2f}..{hi:+.2f})")


print("\n== فحوص سلامة الاختبار (هل الميزة تعمل وتتغير؟)")
for hrs in (2, 4):
    sg = [r for r in R if r["hrs"] == hrs and r["sig"]]; ct = [r for r in R if r["hrs"] == hrs and not r["sig"]]
    print(f" فريم {hrs}س: إشارات {len(sg)} · لديها أوردربلوك حي {np.mean([r['has_ob'] for r in sg])*100:.0f}% · صاعد حي {np.mean([r['has_bull'] for r in sg])*100:.0f}% | عشوائي {len(ct)}: أوردربلوك حي {np.mean([r['has_ob'] for r in ct])*100:.0f}%")
    for k in KEYS:
        print(f"    {LAB[k]:38s} إشارات {np.mean([r[k] for r in sg])*100:5.1f}% · عشوائي {np.mean([r[k] for r in ct])*100:5.1f}%")
for hrs in (2, 4):
    rows = [r for r in R if r["hrs"] == hrs and r["sig"]]
    cut = np.quantile([r["t"] for r in rows], 0.6)
    for nm, sub in (("كل الفترة", rows), ("اختبار آخر 40%", [r for r in rows if r["t"] >= cut]), ("الـ60% الأولى", [r for r in rows if r["t"] < cut])):
        print(f"\n######## فريم {hrs} ساعة · {nm} · إشارات {len(sub)} · متوسط الكل {np.mean([r['ret'] for r in sub]):+.2f}%")
        for k in KEYS: print(cmp(LAB[k], sub, k))
        both = [dict(r, combo=(r["touch10"] and not r["bear5"])) for r in sub]
        print(cmp("لمس 10 وبدون عائق هابط", both, "combo"))
