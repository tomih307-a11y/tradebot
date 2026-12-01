"""EARLY PUMP HUNTER — the 100-point score from the user's spec, implemented with FIXED weights (no tuning) and back-tested.
Frames: 15m (200 days, 15m candles), 1H and 2H (540 days, from 1H candles); 150 liquid MEXC USDT-perp coins. LONG only. Signals use only closed bars <= i; entry = next open +0.1%.
Score (max 100): structure 15 · MA squeeze 10 · RSI(6,12) 10 · MACD(12,26,9) 10 · volume 10 · early breakout/BOS 10 · ATR contraction 15 · Bollinger squeeze 10 · entry quality 10.
Exclusions: already pumped (>25% above 24h low), extended (>12% above MA20 or close above upper Bollinger), stop wider than 12%. Cooldown 12 bars per coin.
Exits: R2 = stop or +2R within 24h; MA10 = stop or close<MA10 within 72h. Costs 0.26%. Bands: 60-69 watch, 70-79 early, 80+ strong. Time split 60/40 + random-entry control."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(21); COST = 0.26
SETS = {"A": ("Min15", 900, 200, {"15د": 900}), "B": ("Min60", 3600, 540, {"1س": 3600, "2س": 7200})}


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


def ema(x, span):
    a = 2 / (span + 1); o = np.empty(len(x)); o[0] = x[0]
    for i in range(1, len(x)): o[i] = a * x[i] + (1 - a) * o[i - 1]
    return o


def wilder(x, n):
    o = np.full(len(x), np.nan)
    if len(x) <= n: return o
    o[n] = x[1:n + 1].mean() if False else x[:n + 1].mean()
    for i in range(n + 1, len(x)): o[i] = (o[i - 1] * (n - 1) + x[i]) / n
    return o


def rsi(c, n):
    d = np.diff(c, prepend=c[0]); up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    au, ad = wilder(up, n), wilder(dn, n)
    return 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n; return r


def rank_low(x, w=100):
    """fraction of the previous w values that are >= current (high = compressed vs history)"""
    r = np.full(len(x), np.nan)
    for i in range(w, len(x)):
        r[i] = np.mean(x[i - w:i] >= x[i])
    return r


def rmax(x, k):
    o = np.full(len(x), np.nan)
    for i in range(k, len(x)): o[i] = np.nanmax(x[i - k:i + 1])
    return o


def prepare(m):
    O, H, Lo, C, V = (m[k] for k in ("open", "high", "low", "close", "vol")); n = len(C)
    P = {"MA": {p: sma(C, p) for p in (5, 10, 20, 30, 60)}}
    ma = np.vstack([P["MA"][p] for p in (5, 10, 20, 30, 60)]); P["spread"] = (np.nanmax(ma, 0) - np.nanmin(ma, 0)) / C * 100
    P["rsi6"], P["rsi12"] = rsi(C, 6), rsi(C, 12)
    dif = ema(C, 12) - ema(C, 26); dea = ema(dif, 9); P["h"] = dif - dea
    pc = np.concatenate([[C[0]], C[:-1]]); tr = np.maximum.reduce([H - Lo, abs(H - pc), abs(Lo - pc)]); atr = wilder(tr, 14)
    P["atr_r"] = rmax(rank_low(atr), 10)
    m20 = sma(C, 20); sd = np.full(n, np.nan); sd[19:] = swv(C, 20).std(axis=1)
    bw = 4 * sd / m20; P["bb_r"] = rmax(rank_low(bw), 10); P["bb_up"] = m20 + 2 * sd; P["m20"] = m20
    return P


def score(i, m, P, bars24):
    O, H, Lo, C, V = (m[k] for k in ("open", "high", "low", "close", "vol"))
    c = C[i]
    # exclusions
    if c / Lo[i - bars24:i].min() - 1 > 0.25 or c / P["m20"][i] - 1 > 0.12 or c > P["bb_up"][i]: return None
    stop = Lo[i - 9:i + 1].min() * 0.997; risk = (c - stop) / c
    if risk <= 0.001 or risk > 0.12: return None
    s = {}
    st = 0
    if Lo[i - 5:i + 1].min() > Lo[i - 17:i - 5].min(): st += 6
    for k in range(i - 4, i + 1):
        body = abs(C[k] - O[k]); lw = min(O[k], C[k]) - Lo[k]
        if lw > 1.5 * body and lw > 0.4 * (H[k] - Lo[k] + 1e-12): st += 5; break
    if C[i] > O[i] and C[i] > C[i - 1]: st += 4
    s["structure"] = st
    sp = P["spread"][i]; s["ma"] = 10 if sp <= 2 else 7 if sp <= 3 else 4 if sp <= 5 else 0
    r6, r12 = P["rsi6"], P["rsi12"]; rs = 0
    if r6[i] > r12[i] and any(r6[k] <= r12[k] for k in range(i - 3, i)): rs += 4
    if r6[i] - np.nanmin(r6[i - 10:i + 1]) >= 15: rs += 3
    if 40 <= r6[i] <= 72: rs += 3
    s["rsi"] = rs
    h = P["h"]; mc = 0
    if h[i] > h[i - 1] > h[i - 2]: mc += 5
    if (h[i] > 0 and h[i - 3:i].min() <= 0) or (h[i] < 0 and abs(h[i]) < 0.5 * np.abs(h[i - 20:i]).max()): mc += 5
    s["macd"] = mc
    ratio = V[i - 2:i + 1].mean() / (V[i - 22:i - 2].mean() + 1e-12); s["vol"] = round(float(np.clip((ratio - 1) / 1.5, 0, 1)) * 10)
    bos = 10 if c > H[i - 10:i].max() else 5 if c > H[i - 5:i].max() else 0; s["bos"] = bos
    s["atr"] = 15 if P["atr_r"][i] >= 0.75 else 8 if P["atr_r"][i] >= 0.6 else 0
    s["bb"] = 10 if P["bb_r"][i] >= 0.8 else 5 if P["bb_r"][i] >= 0.65 else 0
    res = H[i - 50:i + 1].max(); room = (res - c) / (c - stop)
    s["entry"] = (5 if risk <= 0.04 else 3 if risk <= 0.07 else 0) + (5 if room >= 2 else 2 if room >= 1 else 0)
    return sum(s.values()), s, stop


def trade(m, ma10, i, e, stop, bars24):
    Lo, C, H = m["low"], m["close"], m["high"]; risk = e - stop; n = len(C)
    out = {}
    end = min(n - 1, i + bars24); r = (C[end] / e - 1) * 100; tg = e + 2 * risk
    for j in range(i + 1, end + 1):
        if Lo[j] <= stop: r = (stop / e - 1) * 100; break
        if H[j] >= tg: r = (tg / e - 1) * 100; break
    out["R2"] = r - COST
    end = min(n - 1, i + 3 * bars24); r = (C[end] / e - 1) * 100
    for j in range(i + 1, end + 1):
        if Lo[j] <= stop: r = (stop / e - 1) * 100; break
        if C[j] < ma10[j]: r = (C[j] / e - 1) * 100; break
    out["MA10"] = r - COST
    return out


def work(args):
    sym, sk = args
    itv, base, days, tfs = SETS[sk]
    d = fetch(sym, itv, base, days); out = []
    if len(d["time"]) < days * 86400 / base * 0.6: return out
    for name, secs in tfs.items():
        m = resample(d, base, secs); n = len(m["time"])
        if n < 300: continue
        P = prepare(m); bars24 = max(6, 86400 // secs); last = -99
        for i in range(120, n - 2):
            if rng.random() < 0.01:                                      # random-entry control (no filters)
                st = m["low"][i - 9:i + 1].min() * 0.997; e = m["open"][i + 1] * 1.001
                if 0.001 < (e - st) / e <= 0.12:
                    out.append((sk, name, "C", 0, int(m["time"][i + 1]), trade(m, P["MA"][10], i, e, st, bars24), False))
            sc = score(i, m, P, bars24)
            if sc is None or sc[0] < 60 or i - last < 12: continue
            tot, s, stop = sc; e = m["open"][i + 1] * 1.001
            if e <= stop or (e - stop) / e > 0.12: continue
            last = i
            confirmed = s["bos"] >= 5 and s["vol"] >= 5
            out.append((sk, name, "S", tot, int(m["time"][i + 1]), trade(m, P["MA"][10], i, e, stop, bars24), confirmed))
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
    if len(v) < 15: return f"  {label:34s} n={len(v)} (قليل)"
    lo, hi = ci(v)
    return f"  {label:34s} n={len(v):5d} · رابحة {np.mean(v>0)*100:3.0f}% · متوسط {v.mean():+6.2f}% (CI {lo:+.2f}..{hi:+.2f}) · وسيط {np.median(v):+5.2f}%"


for sk, (itv, base, days, tfs) in SETS.items():
    for name in tfs:
        S_ = [r for r in R if r[0] == sk and r[1] == name and r[2] == "S"]; C_ = [r for r in R if r[0] == sk and r[1] == name and r[2] == "C"]
        if len(S_) < 30: print(f"\n#### {name}: إشارات قليلة ({len(S_)})"); continue
        cut = np.quantile([r[4] for r in S_], 0.6)
        print(f"\n################ فريم {name} · إشارات ≥60: {len(S_)} (اختبار {sum(r[4]>=cut for r in S_)})")
        for ex_ in ("R2", "MA10"):
            print(f"== خروج {ex_}")
            print(row("عشوائي (اختبار)", [r[5][ex_] for r in C_ if r[4] >= cut]))
            for lo_, hi_, lab in ((60, 70, "60-69 مراقبة"), (70, 80, "70-79 استباقية"), (80, 101, "80+ قوية")):
                a = [r for r in S_ if lo_ <= r[3] < hi_]
                print(row(f"{lab} · كل الفترة", [r[5][ex_] for r in a])); print(row(f"{lab} · اختبار 40%", [r[5][ex_] for r in a if r[4] >= cut]))
            a = [r for r in S_ if r[3] >= 70]
            print(row("≥70 مؤكدة (BOS+حجم) اختبار", [r[5][ex_] for r in a if r[6] and r[4] >= cut])); print(row("≥70 استباقية (بلا تأكيد) اختبار", [r[5][ex_] for r in a if not r[6] and r[4] >= cut]))
