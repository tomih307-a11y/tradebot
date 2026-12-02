"""SMC early-long hypothesis test — three models tested INDEPENDENTLY on the same coins/period/data. 15m entry; 1H/4H context only as an optional filter. LONG only.
ALL RULES ARE FIXED BEFORE LOOKING AT RESULTS (no parameter search). Everything is causal: a swing pivot (3 bars each side) is known only 3 bars after it forms; an order is decided
at bar close and filled at the next open (market) or by a limit touched in later bars; if stop and target are inside one bar the stop is assumed first.
Definitions
 pivots: swing high/low with 3 bars each side (confirmed at +3).  LH = last confirmed swing high before the sweep (CHoCH level).
 SSL sweep: a bar trades below the last confirmed swing low (>=0.1% below, <=4%) and a close back above that low comes within 3 bars; context = price under EMA50 or lower-high structure.
 Model A  = sweep + bullish CHoCH (close above LH within 30 bars; invalid if a close < sweep low). Entry: next open after the CHoCH close (skip if the close is >2% above LH = chase). Stop: sweep low -0.2%.
 Model B  = CHoCH (first close above a LOWER high, prior swing lows not rising) + displacement (bullish bar body>=1.5 ATR14, close in top 40%, within 5 bars) + bullish FVG inside the leg.
            Entry: limit at FVG top, within 24 bars; cancelled if a close < the last swing low. Stop: last confirmed swing low -0.2%.
 Model C  = sweep + CHoCH + pullback (>=30% of the impulse, higher low above the sweep low) + BOS (close above impulse high) + retest: limit at the broken level +0.1% within 48 bars.
            Stop: the pullback higher low -0.2%.
 Common  : risk (entry-stop)/entry in 0.2%..8%; target (primary) = nearest confirmed swing high above entry (opposite BSL liquidity, >=0.3% away); the trade is SKIPPED if R:R < 2.
           Secondary exit = fixed +2R on the same trades. Time cap 24h (96 bars) -> exit at the close. Costs: fees+exit slippage 0.26% + entry slippage 0.1% (market) + funding 0.01%/8h.
 Context variant ('HTF'): 1H close above 1H SMA20 AND the sweep/swing low within 3% of the lowest low of the last 30 closed 4H bars.   Control: random bars, stop = lowest low of last 20 bars, same exits/filters.
Metrics per model: trades, win%, avg win R, avg loss R, expectancy (R and %), profit factor, max drawdown (R, 1R risk per trade), Sharpe (monthly R), share hitting 2R, 5 chronological folds, BTC regime, concentration."""
import csv, gzip, os, time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
try:
    import scanner as S
except Exception:
    S = None

now = int(time.time()); DAYS = 300
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(99)
COST, CAP = 0.26, 96


def fetch(sym, itv="Min15", step=900, days=DAYS):
    """OFFLINE MODE: set DATA_DIR to the exported folder (15m/, 1h/, 1d/ with <SYMBOL>.csv.gz) and no network is used."""
    dd = os.environ.get("DATA_DIR")
    if dd:
        folder = {"Min15": "15m", "Min60": "1h", "Day1": "1d"}[itv]
        path = f"{dd}/{folder}/{sym}.csv.gz"
        if not os.path.exists(path): return {k: np.array([]) for k in ("time", "open", "high", "low", "close", "vol")}
        with gzip.open(path, "rt") as f:
            rows = list(csv.reader(f))[1:]
        a = np.array(rows, float)
        return {k: a[:, i] for i, k in enumerate(("time", "open", "high", "low", "close", "vol"))}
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
    t = (m["time"] // secs).astype(int); need = secs // base
    O, H, Lo, C, T = [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < need: continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); Lo.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * secs))
    return {k: np.array(v) for k, v in zip(("open", "high", "low", "close", "time"), (O, H, Lo, C, T))}


def ema(x, span):
    a = 2 / (span + 1); o = np.empty(len(x)); o[0] = x[0]
    for i in range(1, len(x)): o[i] = a * x[i] + (1 - a) * o[i - 1]
    return o


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n; return r


def wilder(x, n):
    o = np.full(len(x), np.nan)
    if len(x) <= n: return o
    o[n] = x[:n + 1].mean()
    for i in range(n + 1, len(x)): o[i] = (o[i - 1] * (n - 1) + x[i]) / n
    return o


def per_coin(sym):
    d = fetch(sym); n = len(d["time"]); out = []
    if n < DAYS * 96 * 0.4: return out
    T, O, H, L, C = (d[k] for k in ("time", "open", "high", "low", "close"))
    pc = np.concatenate([[C[0]], C[:-1]]); atr = wilder(np.maximum.reduce([H - L, abs(H - pc), abs(L - pc)]), 14); ema50 = ema(C, 50)
    ph, pl = [], []
    for j in range(3, n - 3):
        if H[j] > H[j - 3:j].max() and H[j] >= H[j + 1:j + 4].max(): ph.append(j)
        if L[j] < L[j - 3:j].min() and L[j] <= L[j + 1:j + 4].min(): pl.append(j)
    # higher-timeframe context (closed bars only)
    h1 = resample(d, 900, 3600); h4 = resample(d, 900, 14400)
    sma1 = sma(h1["close"], 20); i1 = np.searchsorted(h1["time"] + 3600, T + 900, side="right") - 1
    rm4 = np.full(len(h4["time"]), np.nan)
    for k in range(29, len(rm4)): rm4[k] = h4["low"][k - 29:k + 1].min()
    i4 = np.searchsorted(h4["time"] + 14400, T + 900, side="right") - 1

    def htf(i, lowlvl):
        a, b = i1[i], i4[i]
        if a < 20 or b < 29 or np.isnan(sma1[a]): return False
        return bool(h1["close"][a] > sma1[a] and lowlvl <= rm4[b] * 1.03)

    def last_piv(arr, i, k=1):
        p = bisect_right(arr, i - 3) - k
        return arr[p] if p >= 0 else None

    def finalize(model, sig, i0, e, stop, lowlvl):
        risk = (e - stop) / e
        if not (0.002 <= risk <= 0.08): return
        tp = None
        p = bisect_right(ph, sig - 3) - 1
        while p >= 0 and ph[p] >= sig - 300:
            px = H[ph[p]]
            if px > e * 1.003 and (tp is None or px < tp): tp = px
            p -= 1
        if tp is None or (tp - e) / (e - stop) < 2: return
        res = {}
        for name, tgt in (("bsl", tp), ("r2", e + 2 * (e - stop))):
            end = min(n - 1, i0 + CAP); px, why, k_exit, mx = C[end], "C", end, e
            for k in range(i0, end + 1):
                if L[k] <= stop: px, why, k_exit = stop, "S", k; break
                mx = max(mx, H[k])
                if H[k] >= tgt: px, why, k_exit = tgt, "T", k; break
            net = (px / e - 1) * 100 - COST - 0.01 * ((k_exit - i0 + 1) / 32)
            res[name] = (net / (risk * 100), net, why, int(T[k_exit]))
        out.append({"model": model, "htf": htf(sig, lowlvl), "t": int(T[i0]), "bsl": res["bsl"], "r2": res["r2"], "sym": sym})

    last = {"A": -99, "B": -99, "C": -99}
    used = set()
    for i in range(60, n - CAP - 60):
        # ---- sweeps (models A and C)
        p = bisect_right(pl, i - 3) - 1
        if p >= 0 and i - pl[p] <= 80 and pl[p] not in used and L[i] < H[pl[p]] * 0 + L[pl[p]] * 0.999:
            j0 = pl[p]; SL = L[j0]; used.add(j0)
            rb = next((k for k in range(i, i + 4) if C[k] > SL), None)
            depth = (SL - L[i:(rb or i) + 1].min()) / SL if rb is not None else None
            if rb is not None and 0.001 <= depth <= 0.04:
                sw_low = L[i:rb + 1].min()
                q = bisect_right(ph, i - 3) - 1
                q2 = q - 1
                ctx = C[rb] < ema50[rb] or (q2 >= 0 and H[ph[q]] <= H[ph[q2]] * 1.003)
                if ctx and q >= 0 and (H[ph[q]] - sw_low) / sw_low <= 0.25:
                    LH = H[ph[q]]
                    choch = None
                    for k in range(rb, min(n - 1, rb + 30)):
                        if C[k] < sw_low * 0.999: break
                        if C[k] > LH: choch = k; break
                    if choch is not None:
                        # Model A
                        if choch - last["A"] >= 16 and C[choch] <= LH * 1.02:
                            last["A"] = choch
                            e = O[choch + 1] * 1.001
                            if e > sw_low * 1.0: finalize("A", choch, choch + 1, e, sw_low * 0.998, sw_low)
                        # Model C
                        IH, pb, pbIH, HL, bos, dead = H[rb:choch + 1].max(), False, None, None, None, False
                        for k in range(choch + 1, min(n - 2, choch + 61)):
                            if L[k] < sw_low * 0.999 or C[k] < sw_low: dead = True; break
                            if not pb:
                                IH = max(IH, H[k])
                                if L[k] <= IH - 0.3 * (IH - sw_low): pb, pbIH, HL = True, IH, L[k]
                            else:
                                HL = min(HL, L[k]); pbIH = max(pbIH, H[k]) if False else pbIH
                                if C[k] > pbIH and HL > sw_low: bos = k; break
                        if bos is not None and bos - last["C"] >= 16:
                            lvl = pbIH
                            for m_ in range(bos + 1, min(n - 1, bos + 49)):
                                if C[m_] < HL * 0.998: break
                                if L[m_] <= lvl * 1.001:
                                    e = min(O[m_], lvl * 1.001); last["C"] = bos
                                    finalize("C", m_, m_, e, HL * 0.998, HL); break
        # ---- model B (CHoCH + displacement + FVG, no sweep required)
        if i - last["B"] >= 16:
            q = bisect_right(ph, i - 3) - 1
            r_ = bisect_right(pl, i - 3) - 1
            if q >= 1 and r_ >= 1 and H[ph[q]] < H[ph[q - 1]] and L[pl[r_]] <= L[pl[r_ - 1]] * 1.003 and C[i] > H[ph[q]] and C[i - 1] <= H[ph[q]]:
                disp = any((C[k] - O[k]) >= 1.5 * atr[k] and C[k] > O[k] and C[k] >= L[k] + 0.6 * (H[k] - L[k]) for k in range(i - 4, i + 1) if not np.isnan(atr[k]))
                fvg = next(((H[k - 1], L[k + 1]) for k in range(i - 1, i - 7, -1) if L[k + 1] > H[k - 1] and C[k] > O[k]), None)
                if disp and fvg is not None:
                    S_ = L[pl[r_]]; top = fvg[1]
                    if top > S_:
                        for m_ in range(i + 1, min(n - 1, i + 25)):
                            if C[m_] < S_: break
                            if L[m_] <= top:
                                last["B"] = i; e = min(O[m_], top)
                                finalize("B", m_, m_, e, S_ * 0.998, S_); break
        # ---- random control
        if rng.random() < 0.01:
            st = L[i - 19:i + 1].min() * 0.998; e = O[i + 1] * 1.001
            if e > st: finalize("CTRL", i, i + 1, e, st, st)
    return out


if os.environ.get("DATA_DIR"):
    import json
    syms = json.load(open(os.environ["DATA_DIR"] + "/symbols.json"))["symbols"][: int(os.environ.get("LIMIT", 150))]
else:
    detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
    syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
            and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
            and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(per_coin, syms) for r in part]
print(f"عملات {len(syms)} · صفقات مرشحة {len(R)} · " + ", ".join(f"{m}={sum(r['model']==m for r in R)}" for m in ("A", "B", "C", "CTRL")))
btc = fetch("BTC_USDT", "Day1", 86400, 520)
bt, bc = btc["time"], btc["close"]
def regime(t):
    k = np.searchsorted(bt, t) - 1
    if k < 31: return "?"
    r = bc[k] / bc[k - 30] - 1
    return "صاعد" if r > 0.08 else "هابط" if r < -0.08 else "جانبي"


def metrics(trs, key):
    if len(trs) < 8: return f"n={len(trs)} (قليل جداً)"
    Rm = np.array([r[key][0] for r in trs]); P = np.array([r[key][1] for r in trs]); te = np.array([r[key][3] for r in sorted(trs, key=lambda x: x[key][3])]); ordR = np.array([r[key][0] for r in sorted(trs, key=lambda x: x[key][3])])
    w, l = Rm[Rm > 0], Rm[Rm <= 0]
    pf = w.sum() / abs(l.sum()) if len(l) and l.sum() != 0 else float("inf")
    cum = np.cumsum(ordR); mdd = (np.maximum.accumulate(cum) - cum).max()
    mo = {}
    for r in trs: mo.setdefault(datetime.fromtimestamp(r[key][3], timezone.utc).strftime("%Y-%m"), []).append(r[key][0])
    ms = np.array([sum(v) for v in mo.values()]); sh = ms.mean() / ms.std() * np.sqrt(12) if len(ms) >= 4 and ms.std() > 0 else float("nan")
    hit2 = np.mean([1 if r["r2"][2] == "T" else 0 for r in trs]) * 100
    ci = np.percentile([rng.choice(Rm, len(Rm)).mean() for _ in range(1000)], [2.5, 97.5])
    return (f"n={len(Rm):4d} · فوز {np.mean(Rm>0)*100:3.0f}% · متوسط ربح {w.mean() if len(w) else 0:+.2f}R · متوسط خسارة {l.mean() if len(l) else 0:+.2f}R · توقع {Rm.mean():+.3f}R (CI {ci[0]:+.2f}..{ci[1]:+.2f}) = {P.mean():+.2f}% · PF {pf:.2f} · "
            f"أقصى تراجع {mdd:.1f}R · شارب شهري {sh:+.2f} · بلغ 2R {hit2:.0f}% · وسيط {np.median(Rm):+.2f}R")


def sub(model, htf=None):
    return [r for r in R if r["model"] == model and (htf is None or r["htf"] == htf)]


TOT = (min(r["t"] for r in R), max(r["t"] for r in R))
print(f"الفترة: {datetime.fromtimestamp(TOT[0], timezone.utc):%Y-%m-%d} → {datetime.fromtimestamp(TOT[1], timezone.utc):%Y-%m-%d}")
for key, kn in (("bsl", "الخروج الأساسي: هدف سيولة BSL (R:R≥2)"), ("r2", "الخروج الثانوي: +2R ثابت (نفس الصفقات)")):
    print(f"\n################ {kn}")
    for m, nm in (("A", "A: سحب سيولة+CHoCH"), ("B", "B: CHoCH+اندفاع+FVG"), ("C", "C: سحب+CHoCH+BOS+إعادة اختبار"), ("CTRL", "عشوائي (نفس المخرج)")):
        print(f"\n== {nm}")
        print("  15د وحده      :", metrics(sub(m), key))
        print("  15د + سياق 1س/4س:", metrics(sub(m, True), key))
        print("  بدون السياق    :", metrics(sub(m, False), key))
key = "bsl"
print("\n################ استقرار النتائج (الخروج الأساسي): 5 أجزاء زمنية متتالية · أنظمة السوق · التركّز")
for m in ("A", "B", "C", "CTRL"):
    for lab, trs in (("15د وحده", sub(m)), ("مع السياق", sub(m, True))):
        if len(trs) < 25: print(f"-- {m} {lab}: n={len(trs)} قليل"); continue
        trs = sorted(trs, key=lambda x: x["t"]); chunks = np.array_split(np.arange(len(trs)), 5)
        fo = [np.mean([trs[i][key][0] for i in c]) for c in chunks]
        reg = {g: [r[key][0] for r in trs if regime(r["t"]) == g] for g in ("صاعد", "هابط", "جانبي")}
        Rm = np.array([r[key][0] for r in trs]); srt = np.sort(Rm)
        mo = {}
        for r in trs: mo.setdefault(datetime.fromtimestamp(r["t"], timezone.utc).strftime("%Y-%m"), []).append(r[key][0])
        best = max(mo, key=lambda k: sum(mo[k])); rest = np.concatenate([v for k, v in mo.items() if k != best]) if len(mo) > 1 else Rm
        print(f"-- {m} {lab}: أجزاء " + " | ".join(f"{x:+.2f}" for x in fo) + f" (موجبة {sum(x>0 for x in fo)}/5) · "
              + " · ".join(f"{g} n={len(v)} {np.mean(v):+.2f}R" if v else f"{g} n=0" for g, v in reg.items())
              + f" · بدون أفضل 5 صفقات {srt[:-5].mean():+.3f}R · بدون أفضل شهر ({best}) {np.mean(rest):+.3f}R · أشهر موجبة {sum(sum(v)>0 for v in mo.values())}/{len(mo)}")
print("\n################ مرجع الاستراتيجية القديمة (من الاختبارات السابقة، نفس نوع التكاليف):")
print("  نظام النقاط على 15د: متوسط الصفقة -0.30% إلى -0.49% للفئات 60-100 (عشوائي -0.29% إلى -0.41%) — بلا ميزة، والأعلى تقييماً لا أفضل.")
print("  اختراق انضغاط المتوسطات: 2س +0.04% (آخر 40%), 4س +0.17% — حول الصفر.")
