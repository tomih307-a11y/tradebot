"""Deep analysis of the channel's signals (channel_signals.json, 266 after the sanity filter).
Part 1: features at post time (15m candles of the 8 days before: returns, volume spike, range position, ATR vs stop, BTC trend, signal attributes, hour) -> which ones separate good from bad, shown only if consistent in BOTH halves.
Part 2: management variants on the same signals (wider stops, full exit at TP1, breakeven stop after TP1, trailing, time exit, no stop) vs the same relative levels at random start times of the same coins (24-72h later)."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
SLIP, FEE = 0.1, 0.2
SALE = int(datetime(2026, 10, 14, 19, 27, tzinfo=timezone.utc).timestamp())
RES = [("Min1", "1m", 60), ("Min5", "5m", 300), ("Min15", "15m", 900), ("Min60", "60m", 3600)]
rng = np.random.default_rng(11)


def getf(sym, itv, a, b, step):
    out = {k: [] for k in ("time", "open", "high", "low", "close", "vol")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}_USDT?interval={itv}&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            for k in out:
                out[k] += d[k]
        a = e
    return out


def gets(sym, itv, a, b, step):
    out = {k: [] for k in ("time", "open", "high", "low", "close", "vol")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://api.mexc.com/api/v3/klines?symbol={sym}USDT&interval={itv}&startTime={a*1000}&endTime={e*1000}&limit=1000"); break
            except Exception:
                time.sleep(1 + r)
        for x in d or []:
            for k, j in (("time", 0), ("open", 1), ("high", 2), ("low", 3), ("close", 4), ("vol", 5)):
                out[k].append(int(x[j]) // 1000 if k == "time" else float(x[j]))
        a = e
    return out


def clean(m):
    seen, keep = set(), []
    for i, t in enumerate(m["time"]):
        if t not in seen:
            seen.add(t); keep.append(i)
    return {k: np.array([m[k][i] for i in keep], float) for k in m}


def load(coin, a, b, ress):
    for fn, nm in ((getf, "f"), (gets, "s")):
        for itv_f, itv_s, step in ress:
            m = fn(coin, itv_f if fn is getf else itv_s, a, b, step)
            if len(m["time"]) >= 0.7 * (b - a) / step:
                return clean(m), step
    return None, None


def sim(m, i0, long_, e, stop_px, tps, mode, hours=None):
    T, H, L, C = m["time"], m["high"], m["low"], m["close"]
    sg = 1 if long_ else -1
    pct = lambda px: sg * (px / e - 1) * 100
    hit_stop = lambda k, sp: (L[k] <= sp) if long_ else (H[k] >= sp)
    hit_tp = lambda k, tp: (H[k] >= tp) if long_ else (L[k] <= tp)
    n = len(tps)
    if mode in ("time", "nostop"):
        tend = T[i0] + hours * 3600
        for k in range(i0, len(T)):
            if mode == "time" and hit_stop(k, stop_px):
                return pct(stop_px) - SLIP - FEE
            if T[k] >= tend:
                return pct(C[k]) - SLIP - FEE
        return pct(C[-1]) - SLIP - FEE
    if mode == "tp1all":
        for k in range(i0, len(T)):
            if hit_stop(k, stop_px):
                return pct(stop_px) - SLIP - FEE
            if hit_tp(k, tps[0]):
                return pct(tps[0]) - SLIP - FEE
        return pct(C[-1]) - SLIP - FEE
    if mode == "trail":
        sp, nxt, peak, half = stop_px, 0, e, None
        for k in range(i0, len(T)):
            if half is None:
                if hit_stop(k, sp):
                    return pct(sp) - SLIP - FEE
                if hit_tp(k, tps[0]):
                    half = pct(tps[0]); peak = H[k] if long_ else L[k]
                    lvl = max(e, peak * 0.95) if long_ else min(e, peak * 1.05)
            else:
                if hit_stop(k, lvl):
                    return (half + pct(lvl)) / 2 - SLIP - FEE
                peak = max(peak, H[k]) if long_ else min(peak, L[k])
                lvl = max(lvl, peak * 0.95) if long_ else min(lvl, peak * 1.05)
        return ((half + pct(C[-1])) / 2 if half is not None else pct(C[-1])) - SLIP - FEE
    # base / be: equal tranches on all TPs
    sp, nxt, ex = stop_px, 0, [None] * n
    for k in range(i0, len(T)):
        if hit_stop(k, sp):
            for j in range(nxt, n):
                ex[j] = pct(sp) - SLIP
            return float(np.mean(ex)) - FEE
        while nxt < n and hit_tp(k, tps[nxt]):
            ex[nxt] = pct(tps[nxt]) - SLIP
            if nxt == 0 and mode == "be":
                sp = e
            nxt += 1
    for j in range(nxt, n):
        ex[j] = pct(C[-1]) - SLIP
    return float(np.mean(ex)) - FEE


VARS = [("posted", "base", None, None), ("be", "be", None, None), ("tp1all", "tp1all", None, None), ("trail", "trail", None, None),
        ("wide8", "base", 8, None), ("wide10", "base", 10, None), ("wide15", "base", 15, None),
        ("time4h", "time", None, 4), ("time24h", "time", None, 24), ("nostop24h", "nostop", None, 24), ("nostop7d", "nostop", None, 24 * 7)]


def run_all(m, i0, long_, e, stop_rel, tp_rel):
    sg = 1 if long_ else -1
    out = {}
    for name, mode, wide, hours in VARS:
        sp = e * (1 + sg * (-wide / 100)) if wide else e * (1 + stop_rel)
        tps = [e * (1 + r) for r in tp_rel]
        out[name] = sim(m, i0, long_, e, sp, tps, mode, hours)
    return out


def feats(s, pre, step, btc):
    if pre is None:
        return {}
    T, O, H, L, C, V = (pre[k] for k in ("time", "open", "high", "low", "close", "vol"))
    n = len(T)
    if n < 700:
        return {}
    i = n - 1
    q = 900 // 900
    f = {}
    f["ret15m"] = (C[i] / C[i - 1] - 1) * 100
    f["ret1h"] = (C[i] / C[i - 4] - 1) * 100
    f["ret4h"] = (C[i] / C[i - 16] - 1) * 100
    f["ret24h"] = (C[i] / C[i - 96] - 1) * 100
    f["ret7d"] = (C[i] / C[i - 672] - 1) * 100
    base = np.median(V[i - 96:i - 2]) * 3 or 1e-9
    f["vol_spike"] = (V[i] + V[i - 1] + V[i - 2]) / base
    w = slice(i - 95, i + 1)
    f["pos24h"] = (C[i] - L[w].min()) / ((H[w].max() - L[w].min()) or 1e-12)
    f["from7dhigh"] = (C[i] / H[i - 671:i + 1].max() - 1) * 100
    f["from7dlow"] = (C[i] / L[i - 671:i + 1].min() - 1) * 100
    atr = np.mean((H[i - 23:i + 1] / L[i - 23:i + 1] - 1) * 100)
    f["atr15m"] = atr
    sd = abs(s["stop"] / s["entry"] - 1) * 100
    f["stop_dist"] = sd
    f["stop_over_atr"] = sd / (atr or 1e-9)
    f["tp1_dist"] = abs(s["tps"][0] / s["entry"] - 1) * 100
    f["tplast_dist"] = abs(s["tps"][-1] / s["entry"] - 1) * 100
    f["n_tps"] = len(s["tps"])
    f["lev"] = s["leverage"] or np.nan
    f["spot_only"] = 1.0 if s["market"] == "spot" else 0.0
    d = datetime.fromtimestamp(s["ts"], timezone.utc)
    f["hour"] = float((d.hour + 3) % 24)
    f["wday"] = float(d.weekday())
    bi = np.searchsorted(btc["time"], s["ts"]) - 1
    if bi > 30:
        f["btc4h"] = (btc["close"][bi] / btc["close"][bi - 4] - 1) * 100
        f["btc24h"] = (btc["close"][bi] / btc["close"][bi - 24] - 1) * 100
    return f


def work(s):
    long_ = s["direction"] == "LONG"
    pre, pstep = load(s["coin"], s["ts"] - 8 * 86400, s["ts"], [RES[2], RES[3]])
    m, step = load(s["coin"], s["ts"] - 3600, min(now, s["ts"] + 7 * 86400), RES)
    if m is None:
        return None
    i0 = int(np.searchsorted(m["time"], s["ts"]))
    if i0 >= len(m["time"]) - 2:
        return None
    sg = 1 if long_ else -1
    e = m["open"][i0] * (1 + sg * SLIP / 100)
    if abs(e / s["entry"] - 1) > 0.20:
        return None  # posted price far from the market (typo / wrong ticker)
    stop_rel, tp_rel = s["stop"] / s["entry"] - 1, [t / s["entry"] - 1 for t in s["tps"]]
    # signal outcomes use absolute posted levels, as in channel_eval
    base = {}
    for name, mode, wide, hours in VARS:
        sp = e * (1 + sg * (-wide / 100)) if wide else s["stop"]
        base[name] = sim(m, i0, long_, e, sp, list(s["tps"]), mode, hours)
    # control: same relative levels at random starts 24-72h later
    ctrl = {k: [] for k, *_ in VARS}
    idx = np.where((m["time"] >= s["ts"] + 24 * 3600) & (m["time"] <= s["ts"] + 72 * 3600))[0]
    for ci in rng.choice(idx, size=min(3, len(idx)), replace=False) if len(idx) else []:
        ec = m["open"][ci] * (1 + sg * SLIP / 100)
        r = run_all(m, int(ci), long_, ec, stop_rel, tp_rel)
        for k, v in r.items():
            ctrl[k].append(v)
    return {"id": s["id"], "ts": s["ts"], "base": base, "ctrl": {k: (float(np.mean(v)) if v else None) for k, v in ctrl.items()}, "step": step, "feat": feats(s, pre, pstep, BTC)}


def sane(s):
    L = s["direction"] == "LONG"
    d1 = (s["tps"][0] / s["entry"] - 1) * 100 * (1 if L else -1)
    return 0.3 <= d1 <= 60 and not (L and s["tps"][-1] < s["tps"][0])


SIG = [s for s in json.load(open("channel_signals.json")) if sane(s)]
b0 = min(s["ts"] for s in SIG) - 10 * 86400
BTC, _ = load("BTC", b0, now, [RES[3]])
with ThreadPoolExecutor(6) as ex:
    res = [r for r in ex.map(work, SIG) if r]
json.dump(res, open("event_rows.json", "w"))
# drop signals whose market price at post is far from the stated entry (typos / wrong ticker)
print(f"توصيات {len(SIG)} · قيست {len(res)}")
mo = np.array([datetime.fromtimestamp(r["ts"], timezone.utc).strftime("%Y-%m") for r in res]); um = np.unique(mo)


def boot(x, mo_):
    um_ = np.unique(mo_)
    return np.percentile([np.concatenate([x[mo_ == m] for m in rng.choice(um_, len(um_))]).mean() for _ in range(1500)], [2.5, 97.5])


print("\n== الجزء 2: طرق الإدارة (متوسط الصفقة % بعد التكاليف · CI · موجب) — التوصيات مقابل توقيت عشوائي لنفس العملات")
print(f"{'الطريقة':12s} {'التوصيات':>9s} {'CI':>16s} {'موجب':>5s} {'العشوائي':>9s} {'الفرق':>7s} | {'الحالي فقط':>10s}")
cur = np.array([r["ts"] >= SALE for r in res])
for name, *_ in VARS:
    a = np.array([r["base"][name] for r in res]); c = np.array([r["ctrl"][name] if r["ctrl"][name] is not None else np.nan for r in res])
    ok = ~np.isnan(c)
    lo, hi = boot(a, mo)
    print(f"{name:12s} {a.mean():+8.2f}% {lo:+7.2f}..{hi:+6.2f} {np.mean(a>0)*100:4.0f}% {np.nanmean(c):+8.2f}% {a[ok].mean()-c[ok].mean():+6.2f}% | {a[cur].mean():+9.2f}%")

print("\n== الجزء 1: ما الذي يميّز الرابحة؟ (ارتباط رتبي بنتيجة المركز الأساسية، يُعرض ما يتفق اتجاهه في نصفي المدة)")
y = np.array([r["base"]["posted"] for r in res]); ts_ = np.array([r["ts"] for r in res]); half = ts_ < np.median(ts_)
names = sorted({k for r in res for k in r["feat"]})


def rank(x):
    o = np.argsort(np.argsort(x)); return o.astype(float)


def sp(x, yv):
    ok = ~np.isnan(x)
    if ok.sum() < 30:
        return np.nan
    return np.corrcoef(rank(x[ok]), rank(yv[ok]))[0, 1]


rows = []
for nme in names:
    x = np.array([r["feat"].get(nme, np.nan) for r in res])
    a, b, t = sp(x[half], y[half]), sp(x[~half], y[~half]), sp(x, y)
    rows.append((nme, t, a, b))
print(f"{'الخاصية':14s} {'كلي':>6s} {'نصف1':>6s} {'نصف2':>6s}")
for nme, t, a, b in sorted(rows, key=lambda r: -min(abs(r[2]), abs(r[3])) if np.sign(r[2]) == np.sign(r[3]) else 0)[:10]:
    print(f"{nme:14s} {t:+6.2f} {a:+6.2f} {b:+6.2f}{'  ✔ متفق' if np.sign(a) == np.sign(b) else ''}")
print("\nالأفضل 20% مقابل الأسوأ 20% حسب أهم الخصائص المتفقة (متوسط المركز %):")
for nme, t, a, b in sorted(rows, key=lambda r: -min(abs(r[2]), abs(r[3])) if np.sign(r[2]) == np.sign(r[3]) else 0)[:5]:
    x = np.array([r["feat"].get(nme, np.nan) for r in res]); ok = ~np.isnan(x)
    q1, q4 = np.nanpercentile(x, [20, 80])
    lo_ = y[ok & (x <= q1)]; hi_ = y[ok & (x >= q4)]
    print(f"  {nme:14s} أدنى 20% (≤{q1:.3g}): n={len(lo_)} متوسط {lo_.mean():+.2f}% · أعلى 20% (≥{q4:.3g}): n={len(hi_)} متوسط {hi_.mean():+.2f}%")
