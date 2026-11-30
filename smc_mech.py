"""Mechanical version of the user's SMC style, long only, on 4H and Daily candles (MEXC futures, ~540 days, 150 coins).
Signal: first retest of a bullish LuxAlgo-style internal order block (price overlaps the zone: low <= zone high and close >= zone low; no touch since creation).
Entry: next candle open (+0.1% slippage). Stop: zone low - k*ATR14 (k in 0, 0.25, 0.5). Target: (a) recent swing high of the last 60 bars if reward/risk >= 1.5 or >= 2; (b) fixed 2R; (c) fixed 3R.
Exit all at stop or target (stop first inside a candle), cap 180 bars (4H) / 60 bars (daily). Costs: fees 0.16% + slippage 0.1% on exit. Selection on the FIRST 60% of signal times, then the last 40% is the test.
Control: random bars of the same coins with the same relative stop/target distances."""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import luxalgo_ob as LX
import scanner as S

now = int(time.time())
DAYS = 540
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(91)
KS = (0.0, 0.25, 0.5)
TGT = (("swing1.5", 1.5), ("swing2", 2.0), ("fix2", 2.0), ("fix3", 3.0))
CFG = [(k, t) for k in KS for t in TGT]
TFS = {"4س": ("Hour4", 14400, 180), "يومي": ("Day1", 86400, 60)}


def fetch(sym, itv, step):
    a, b = now - DAYS * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval={itv}&start={a}&end={e}")["data"]; break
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


def atr(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    r = np.full(len(C), np.nan)
    if len(C) > n:
        r[n] = tr[1:n + 1].mean()
        for i in range(n + 1, len(C)):
            r[i] = (r[i - 1] * (n - 1) + tr[i]) / n
    return r


def sim(m, j0, e, stop, tp, hold):
    H, L, C = m["high"], m["low"], m["close"]
    for j in range(j0, min(len(H), j0 + hold)):
        if L[j] <= stop:
            return (stop / e - 1) * 100
        if H[j] >= tp:
            return (tp / e - 1) * 100
    return (C[min(len(C) - 1, j0 + hold - 1)] / e - 1) * 100


def levels(m, i, e, A, cfg, zone_lo):
    k, (nm, rr) = cfg
    stop = zone_lo - k * A
    risk = e - stop
    if risk <= 0 or risk / e > 0.25:
        return None
    if nm.startswith("swing"):
        tp = m["high"][max(0, i - 59):i + 1].max()
        if tp <= e or (tp - e) / risk < rr:
            return None
    else:
        tp = e + rr * risk
    return stop, tp


def work(sym):
    out = []
    for tfname, (itv, step, hold) in TFS.items():
        m = fetch(sym, itv, step)
        n = len(m["time"])
        if n < 60 + hold + 40:
            continue
        T, O, H, L, C = (m[k] for k in ("time", "open", "high", "low", "close"))
        A = atr(H, L, C)
        obs, snaps = LX.run(list(O), list(H), list(L), list(C))
        used = set()
        for i in range(60, n - 2):
            for ob in snaps[i]:
                if ob["bias"] != 1 or id(ob) in used or ob["created"] >= i:
                    continue
                if L[i] <= ob["hi"] and C[i] >= ob["lo"]:
                    # first touch since creation?
                    first = all(not (L[q] <= ob["hi"]) for q in range(ob["created"] + 1, i))
                    used.add(id(ob))
                    if not first or np.isnan(A[i]):
                        continue
                    e = O[i + 1] * 1.001
                    res = []
                    for ci, cfg in enumerate(CFG):
                        lv = levels(m, i, e, A[i], cfg, ob["lo"])
                        res.append(None if lv is None else (lv, sim(m, i + 1, e, lv[0], lv[1], hold), ((lv[1] / e - 1) * 100, (lv[0] / e - 1) * 100)))
                    if all(x is None for x in res):
                        continue
                    # control: random bar with the same relative distances
                    ctl = []
                    for _ in range(3):
                        q = int(rng.integers(60, n - hold - 2))
                        ec = O[q + 1] * 1.001
                        cr = []
                        for r_ in res:
                            if r_ is None:
                                cr.append(None); continue
                            tpp, spp = r_[2]
                            cr.append(sim(m, q + 1, ec, ec * (1 + spp / 100), ec * (1 + tpp / 100), hold))
                        ctl.append(cr)
                    out.append((sym, tfname, int(T[i + 1]), [None if r_ is None else r_[1] for r_ in res], ctl))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
print(f"عملات {len(tick)} · إشارات أول إعادة اختبار لأوردر بلوك صاعد: 4س {sum(1 for r in res if r[1]=='4س')} · يومي {sum(1 for r in res if r[1]=='يومي')}")
COST = 0.16 + 0.1 + 0.1   # fees + slippage on exit (entry slippage is in the entry price)


def stats(vals, title, extra=""):
    v = np.array(vals) - COST
    if len(v) < 8:
        print(f"  {title}: n={len(v)} قليل"); return
    um = np.arange(len(v))
    bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    print(f"  {title}: n={len(v)} · فوز {np.mean(v>0)*100:.0f}% · متوسط {v.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(v):+.2f}% · بدون أفضل 3: {np.sort(v)[:-3].mean() if len(v)>12 else float('nan'):+.2f}%{extra}")


for tf in TFS:
    R = [r for r in res if r[1] == tf]
    if len(R) < 40:
        print(f"\n== {tf}: إشارات قليلة ({len(R)})"); continue
    cut = np.quantile([r[2] for r in R], 0.6)
    print(f"\n########## {tf}: {len(R)} إشارة · الفصل {datetime.fromtimestamp(cut, timezone.utc):%Y-%m-%d}")
    rows = []
    for ci, (k, (nm, rr)) in enumerate(CFG):
        tr = [r[3][ci] for r in R if r[2] < cut and r[3][ci] is not None]; te = [r[3][ci] for r in R if r[2] >= cut and r[3][ci] is not None]
        if len(tr) < 30 or len(te) < 15:
            continue
        rows.append((np.mean(np.array(tr) - COST), np.mean(np.array(te) - COST), ci, len(tr), len(te)))
    rows.sort(reverse=True)
    print(f"{'وقف(ATR)':>9s} {'هدف':>9s} {'n تدريب':>8s} {'متوسط تدريب':>12s} {'n اختبار':>9s} {'متوسط اختبار':>13s}")
    for a, b, ci, ntr, nte in rows[:6]:
        k, (nm, rr) = CFG[ci]
        print(f"{k:9.2f} {nm:>9s} {ntr:8d} {a:+11.2f}% {nte:9d} {b:+12.2f}%")
    if rows:
        te_ = np.array([r[1] for r in rows]); tr_ = np.array([r[0] for r in rows])
        print(f"كل الإعدادات على الاختبار: وسيط {np.median(te_):+.2f}% · موجب منها {np.mean(te_>0)*100:.0f}% · ارتباط التدريب/الاختبار {np.corrcoef(tr_, te_)[0,1] if len(rows)>3 else float('nan'):+.2f}")
        a, b, ci, ntr, nte = rows[0]
        te = [r for r in R if r[2] >= cut and r[3][ci] is not None]
        ctl = [c[ci] for r in te for c in r[4] if c[ci] is not None]
        stats([r[3][ci] for r in te], f"المختار بالتدريب ({CFG[ci][0]} ATR، {CFG[ci][1][0]}) على الاختبار",
              f" · عشوائي بنفس المسافات {np.mean(np.array(ctl)-COST):+.2f}% (n={len(ctl)})")
        cs = Counter(r[0] for r in te); top5 = {s for s, _ in cs.most_common(5)}
        stats([r[3][ci] for r in te if r[0] not in top5], "  بدون أكثر 5 عملات تكراراً")
        mo = {}
        for r in te:
            mo.setdefault(datetime.fromtimestamp(r[2], timezone.utc).strftime("%Y-%m"), []).append(r[3][ci] - COST)
        print("  حسب الشهر: " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))


# ===== regime test: BTC daily close above its EMA20 (last completed day) at the signal time =====
def ema_(x, n):
    a, r, v = 2 / (n + 1), np.empty(len(x)), None
    for i, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


bt = fetch("BTC_USDT", "Day1", 86400)
bt_ema = ema_(bt["close"], 20); bt_close_t = bt["time"] + 86400
def regime(t):
    j = np.searchsorted(bt_close_t, t, side="right") - 1
    return bool(j >= 20 and bt["close"][j] > bt_ema[j])
print("\n########## فلتر الاتجاه: البيتكوين (إغلاق يومي) فوق EMA20 وقت الإشارة")
for tf in TFS:
    R = [r for r in res if r[1] == tf]
    if len(R) < 40:
        continue
    up = [regime(r[2]) for r in R]
    print(f"\n== {tf}: إشارات في اتجاه صاعد {sum(up)} · هابط/محايد {len(up)-sum(up)}")
    print(f"{'وقف(ATR)':>9s} {'هدف':>9s} | {'صاعد: n':>8s} {'متوسط':>8s} {'فوز':>5s} | {'هابط: n':>8s} {'متوسط':>8s} {'فوز':>5s} | عشوائي صاعد/هابط")
    for ci, (k, (nm, rr)) in enumerate(CFG):
        a = [(r[3][ci] - COST, r[4]) for r, u in zip(R, up) if u and r[3][ci] is not None]
        b = [(r[3][ci] - COST, r[4]) for r, u in zip(R, up) if (not u) and r[3][ci] is not None]
        if len(a) < 20 or len(b) < 20:
            continue
        ca = np.mean([c[ci] - COST for _, cs in a for c in cs if c[ci] is not None]); cb = np.mean([c[ci] - COST for _, cs in b for c in cs if c[ci] is not None])
        va = np.array([x for x, _ in a]); vb = np.array([x for x, _ in b])
        print(f"{k:9.2f} {nm:>9s} | {len(va):8d} {va.mean():+7.2f}% {np.mean(va>0)*100:4.0f}% | {len(vb):8d} {vb.mean():+7.2f}% {np.mean(vb>0)*100:4.0f}% | {ca:+.2f}% / {cb:+.2f}%")
    # time-split check for the up-regime with the fixed 3R, 0.25 ATR config
    ci = CFG.index((0.25, ("fix3", 3.0)))
    cut = np.quantile([r[2] for r in R], 0.6)
    for lab, sel in (("تدريب", lambda r: r[2] < cut), ("اختبار", lambda r: r[2] >= cut)):
        a = np.array([r[3][ci] - COST for r, u in zip(R, up) if u and sel(r) and r[3][ci] is not None])
        b = np.array([r[3][ci] - COST for r, u in zip(R, up) if (not u) and sel(r) and r[3][ci] is not None])
        if len(a) > 5 and len(b) > 5:
            print(f"  (0.25 ATR، fix3) {lab}: صاعد n={len(a)} {a.mean():+.2f}% · هابط n={len(b)} {b.mean():+.2f}%")
