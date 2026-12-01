"""Improving the scanner's type-2 alert (MA-squeeze breakout). Large historical test (150 liquid MEXC futures coins, ~540 days, 1H candles resampled to 2H/4H).
Per signal: features (burst = how many coins fired within +-4h, breakout volume ratio, extension above MA20, liquidity frames 1H/4H) and 5 exit rules.
Filters/exits are SELECTED on the first 60% of time and judged ONLY on the last 40%; random-entry controls with the same exit; costs 0.26%."""
import time, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scanner as S
import liq_entry_trades as L

now = int(time.time()); DAYS = 540
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(11)
PER = (5, 10, 20, 30, 60); COST = 0.26
EX = ("ma10", "R1", "R2", "be_ma10", "t48")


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
    O, H, Lo, C, T, V = [], [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < hours:
            continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); Lo.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600)); V.append(m["vol"][sel].sum())
    return {k: np.array(v) for k, v in zip(("open", "high", "low", "close", "time", "vol"), (O, H, Lo, C, T, V))}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def exits(m, M10, i, e, stop, hrs):
    H, Lo, C = m["high"], m["low"], m["close"]
    risk = e - stop
    cap = max(4, int(72 / hrs)); end = min(len(C) - 1, i + cap)
    out = {}
    # ma10 / stop
    r = (C[end] / e - 1) * 100
    for j in range(i + 1, end + 1):
        if Lo[j] <= stop: r = (stop / e - 1) * 100; break
        if C[j] < M10[j]: r = (C[j] / e - 1) * 100; break
    out["ma10"] = r
    for name, mult in (("R1", 1.0), ("R2", 2.0)):
        tg = e + mult * risk; r = (C[end] / e - 1) * 100
        for j in range(i + 1, end + 1):
            if Lo[j] <= stop: r = (stop / e - 1) * 100; break
            if H[j] >= tg: r = (tg / e - 1) * 100; break
        out[name] = r
    st = stop; r = (C[end] / e - 1) * 100
    for j in range(i + 1, end + 1):
        if Lo[j] <= st: r = (st / e - 1) * 100; break
        if H[j] >= e + risk: st = max(st, e)
        if st >= e and C[j] < M10[j]: r = (C[j] / e - 1) * 100; break
    out["be_ma10"] = r
    e48 = min(len(C) - 1, i + max(1, int(48 / hrs))); r = (C[e48] / e - 1) * 100
    for j in range(i + 1, e48 + 1):
        if Lo[j] <= stop: r = (stop / e - 1) * 100; break
    out["t48"] = r
    return {k: v - COST for k, v in out.items()}


def work(sym):
    h1 = fetch(sym); out = []
    if len(h1["time"]) < 2500:
        return out
    h4 = resample(h1, 4)
    for hrs in (2, 4):
        m = resample(h1, hrs) if hrs != 4 else h4
        n = len(m["time"])
        if n < 150: continue
        O, H, Lo, C, V = m["open"], m["high"], m["low"], m["close"], m["vol"]
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER]); sp = (top - bot) / C * 100
        last = -99
        def feat(i):
            tc = int(m["time"][i]) + hrs * 3600
            a = int(np.searchsorted(h1["time"], tc)); b = int(np.searchsorted(h4["time"], tc))
            f1 = L.frame(h1["time"][max(0, a - 800):a].tolist(), h1["close"][max(0, a - 800):a].tolist(), 3600, tc, C[i])
            f4 = L.frame(h4["time"][max(0, b - 800):b].tolist(), h4["close"][max(0, b - 800):b].tolist(), 14400, tc, C[i])
            return bool(f1 and f4 and f1["ok"] and f4["ok"] and f4["rise2"]), bool(f1 and f4 and f1["green"] and f4["green"])
        for i in range(80, n - 3):
            sig = C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i] and (sp[i - 20:i] <= 3.0).sum() >= 10 and i - last >= 30
            ctl = (not sig) and rng.random() < 0.01
            if not (sig or ctl): continue
            stop = Lo[i - 9:i + 1].min() * 0.997; e = O[i + 1] * 1.001
            if e <= stop or (e - stop) / e > 0.15: continue
            if sig: last = i
            lq, lg = feat(i)
            vr = V[i] / (V[i - 20:i].mean() or 1e-9)
            out.append({"sym": sym, "hrs": hrs, "t": int(m["time"][i + 1]), "sig": sig, "ex": exits(m, M[10], i, e, stop, hrs), "vr": vr, "ext": (C[i] / M[20][i] - 1) * 100,
                        "risk": (e - stop) / e * 100, "lq": lq, "lg": lg})
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex_:
    R = [r for part in ex_.map(work, syms) for r in part]
print(f"عملات {len(syms)} · سجلات {len(R)}")
# burst: signals within +-4h across coins (same tf)
for hrs in (2, 4):
    ts = np.sort([r["t"] for r in R if r["hrs"] == hrs and r["sig"]])
    for r in R:
        if r["hrs"] == hrs and r["sig"]:
            r["burst"] = int(np.searchsorted(ts, r["t"] + 4 * 3600) - np.searchsorted(ts, r["t"] - 4 * 3600))


def boot(v):
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(1500)], [2.5, 97.5])


def line(name, v):
    v = np.array(v, float)
    if len(v) < 15: return f"  {name:44s} n={len(v)} (قليل)"
    lo, hi = boot(v)
    return f"  {name:44s} n={len(v):4d} · رابحة {np.mean(v>0)*100:3.0f}% · متوسط {v.mean():+6.2f}% (CI {lo:+.2f}..{hi:+.2f}) · وسيط {np.median(v):+5.2f}%"


FILT = {
    "بلا فلتر": lambda r: True,
    "burst≤3": lambda r: r["burst"] <= 3,
    "burst≤6": lambda r: r["burst"] <= 6,
    "حجم الاختراق≥2×": lambda r: r["vr"] >= 2,
    "حجم الاختراق≥3×": lambda r: r["vr"] >= 3,
    "امتداد≤6% فوق MA20": lambda r: r["ext"] <= 6,
    "سيولة 1س+4س": lambda r: r["lq"],
    "سيولة صارمة": lambda r: r["lg"],
    "وقف≤6%": lambda r: r["risk"] <= 6,
    "burst≤6 + حجم≥2×": lambda r: r["burst"] <= 6 and r["vr"] >= 2,
    "burst≤6 + امتداد≤6%": lambda r: r["burst"] <= 6 and r["ext"] <= 6,
    "حجم≥2× + امتداد≤6%": lambda r: r["vr"] >= 2 and r["ext"] <= 6,
}
for hrs in (2, 4):
    S_ = [r for r in R if r["hrs"] == hrs and r["sig"]]
    C_ = [r for r in R if r["hrs"] == hrs and not r["sig"]]
    if len(S_) < 100: continue
    cut = np.quantile([r["t"] for r in S_], 0.6)
    tr = [r for r in S_ if r["t"] < cut]; te = [r for r in S_ if r["t"] >= cut]; cte = [r for r in C_ if r["t"] >= cut]
    print(f"\n################ فريم {hrs} ساعة · إشارات {len(S_)} (تدريب {len(tr)} / اختبار {len(te)}) · عشوائي اختبار {len(cte)}")
    print("== عشوائي (نفس الخروج)، فترة الاختبار")
    for x in EX: print(line(f"عشوائي · {x}", [r["ex"][x] for r in cte]))
    print("== بلا فلتر لكل خروج: تدريب | اختبار")
    for x in EX:
        print(line(f"{x} تدريب", [r["ex"][x] for r in tr])); print(line(f"{x} اختبار", [r["ex"][x] for r in te]))
    combos = []
    for fn, f in FILT.items():
        for x in EX:
            a = [r["ex"][x] for r in tr if f(r)]
            if len(a) >= 40: combos.append((np.mean(a), fn, x, len(a)))
    combos.sort(reverse=True)
    print("== أفضل 6 تركيبات على التدريب → أداؤها على الاختبار فقط")
    for mu, fn, x, n in combos[:6]:
        print(line(f"[{fn} | {x}] تدريب {mu:+.2f}% n={n} →اختبار", [r["ex"][x] for r in te if FILT[fn](r)]))
    print("== أثر كل فلتر على الاختبار (خروج ma10 و be_ma10)")
    for fn, f in FILT.items():
        for x in ("ma10", "be_ma10"):
            print(line(f"{fn} | {x}", [r["ex"][x] for r in te if f(r)]))

print("\n\n################ فحص قاعدة حجم الاختراق: عتبات متعددة، تدريب/اختبار، بدون أفضل 3، وأشهر الاختبار")
def months(rs):
    import collections
    from datetime import datetime, timezone
    d = collections.defaultdict(list)
    for r in rs: d[datetime.fromtimestamp(r["t"], timezone.utc).strftime("%Y-%m")].append(r["ex"]["ma10"])
    return d
for hrs in (2, 4):
    S_ = [r for r in R if r["hrs"] == hrs and r["sig"]]
    cut = np.quantile([r["t"] for r in S_], 0.6)
    print(f"\n-- فريم {hrs} ساعة (خروج MA10 مع الوقف)")
    for th in (1.0, 1.5, 2, 3, 4):
        for nm, sub in (("تدريب", [r for r in S_ if r["t"] < cut and r["vr"] >= th]), ("اختبار", [r for r in S_ if r["t"] >= cut and r["vr"] >= th])):
            v = np.array([r["ex"]["ma10"] for r in sub])
            if len(v) < 8: print(f"  حجم≥{th}× {nm}: n={len(v)}"); continue
            print(f"  حجم≥{th}× {nm}: n={len(v):4d} · رابحة {np.mean(v>0)*100:3.0f}% · متوسط {v.mean():+6.2f}% · وسيط {np.median(v):+5.2f}% · بدون أفضل 3 {np.sort(v)[:-3].mean():+.2f}% · بدون أفضل 5 {np.sort(v)[:-5].mean():+.2f}%")
    sub = [r for r in S_ if r["vr"] >= 2]
    print("  حسب الشهر (حجم≥2×):", " | ".join(f"{k}: n={len(v)} {np.mean(v):+.1f}%" for k, v in sorted(months(sub).items())))
allv = np.array([r["ex"]["ma10"] for r in R if r["sig"] and r["vr"] >= 2 and r["t"] >= np.quantile([q["t"] for q in R if q["sig"] and q["hrs"] == r["hrs"]], 0.6)])
print(f"\nالفريمان معاً، اختبار، حجم≥2×: n={len(allv)} متوسط {allv.mean():+.2f}% رابحة {np.mean(allv>0)*100:.0f}% وسيط {np.median(allv):+.2f}% بدون أفضل 5 {np.sort(allv)[:-5].mean():+.2f}%")
