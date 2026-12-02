"""LIQUIDITY-ENTRY MODEL SEARCH (opened research, pre-registered family, honest multiple-testing control). LONG only, USDT perps, 150 liquid coins.
Frames: 15m (300 days) and 1H (540 days). Every variant uses the SAME exits/costs: stop below the sweep low (-0.2%), primary target = nearest confirmed swing high above (BSL, R:R>=2 else skip),
risk 0.2%..8%, time cap 24h (15m) / 48h (1H), costs 0.26% + 0.1% entry slippage (market) + funding 0.01%/8h, stop-first inside a bar. All signals causal (pivots confirmed +3 bars).
LIQUIDITY POOLS swept (price trades >=0.1% below the pool and CLOSES back above it within 3 bars; depth 0.1%..4%; context = below EMA50 or lower-high structure):
  P1 last confirmed swing low | P2 equal lows (two swing lows within 0.2%) | P3 previous UTC-day low | P4 lowest low of the previous 48 bars.
ENTRY MODELS after the sweep:  E1 reclaim close (market next open) | E2 + bullish CHoCH (close above the last lower high) | E3 + displacement then limit at the 70.5% retrace (OTE) of the leg |
  E4 + displacement then limit at the bullish FVG top.   Displacement = bullish bar, body>=1.5 ATR14, close in top 40%, within 12 bars of the reclaim.
VOLUME confirmation variant: sweep-bar volume >= 2x the previous-20-bar mean (liquidity absorbed).   => 4 pools x 4 entries x 2 volume modes = 32 variants per frame, 64 in total.
SELECTION PROTOCOL: development = first 60% of the period, hold-out = last 40%.  A variant is PROMOTED only if dev expectancy > 0 AND hold-out expectancy > 0 AND the hold-out bootstrap 95% CI lower bound > 0 AND hold-out n >= 50.
With 64 variants about one false promotion is expected by chance; we also print the Bonferroni verdict.  Control = random bars with stop = lowest low of last 20 bars and the same exits."""
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(99)
COST = 0.26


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



CFG = {"15م": ("Min15", 900, 300, 96), "1س": ("Min60", 3600, 540, 48)}
rng = np.random.default_rng(1234)
ENT = ("E1", "E2", "E3", "E4")


def per_coin(args):
    sym, fk = args
    itv, base, days, CAP = CFG[fk]
    d = fetch(sym, itv, base, days); n = len(d["time"]); out = []
    if n < days * 86400 / base * 0.4: return out
    T, O, H, L, C, V = (d[k] for k in ("time", "open", "high", "low", "close", "vol"))
    pc = np.concatenate([[C[0]], C[:-1]]); atr = wilder(np.maximum.reduce([H - L, abs(H - pc), abs(L - pc)]), 14); ema50 = ema(C, 50)
    ph, pl = [], []
    for j in range(3, n - 3):
        if H[j] > H[j - 3:j].max() and H[j] >= H[j + 1:j + 4].max(): ph.append(j)
        if L[j] < L[j - 3:j].min() and L[j] <= L[j + 1:j + 4].min(): pl.append(j)
    day = (T // 86400).astype(int); dl = {}
    for k in range(n): dl[day[k]] = min(dl.get(day[k], 1e30), L[k])
    pdl = np.array([dl.get(day[k] - 1, np.nan) for k in range(n)])
    vm = np.full(n, np.nan)
    cs = np.cumsum(np.insert(V, 0, 0)); vm[20:] = (cs[20:n] - cs[0:n - 20]) / 20       # mean of V[i-20:i]

    def finalize(pool, entry, vflag, sig, i0, e, stop):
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
            end = min(n - 1, i0 + CAP); px, why, k_exit = C[end], "C", end
            for k in range(i0, end + 1):
                if L[k] <= stop: px, why, k_exit = stop, "S", k; break
                if H[k] >= tgt: px, why, k_exit = tgt, "T", k; break
            fund = 0.01 * ((k_exit - i0 + 1) * base / 3600 / 8)
            net = (px / e - 1) * 100 - COST - fund
            res[name] = (net / (risk * 100), net, why, int(T[k_exit]))
        out.append({"frame": fk, "pool": pool, "entry": entry, "vol": vflag, "t": int(T[i0]), "bsl": res["bsl"], "r2": res["r2"]})

    last = {}; used = set()
    for i in range(60, n - CAP - 60):
        pools = []
        p = bisect_right(pl, i - 3) - 1
        if p >= 0 and i - pl[p] <= 80 and ("P1", pl[p]) not in used and L[i] < L[pl[p]] * 0.999:
            used.add(("P1", pl[p])); pools.append(("P1", L[pl[p]]))
        if p >= 1 and i - pl[p - 1] <= 120 and pl[p] - pl[p - 1] >= 6 and abs(L[pl[p]] - L[pl[p - 1]]) / L[pl[p]] <= 0.002:
            lv = min(L[pl[p]], L[pl[p - 1]])
            if ("P2", pl[p]) not in used and L[i] < lv * 0.999: used.add(("P2", pl[p])); pools.append(("P2", lv))
        if not np.isnan(pdl[i]) and ("P3", day[i]) not in used and L[i] < pdl[i] * 0.999:
            used.add(("P3", day[i])); pools.append(("P3", pdl[i]))
        rl = L[i - 48:i].min()
        if L[i] < rl * 0.999: pools.append(("P4", rl))
        for pool, level in pools:
            rb = next((k for k in range(i, i + 4) if C[k] > level), None)
            if rb is None: continue
            sw_low = L[i:rb + 1].min(); depth = (level - sw_low) / level
            if not (0.001 <= depth <= 0.04): continue
            q = bisect_right(ph, i - 3) - 1
            if q < 0 or (H[ph[q]] - sw_low) / sw_low > 0.25: continue
            q2 = q - 1
            if not (C[rb] < ema50[rb] or (q2 >= 0 and H[ph[q]] <= H[ph[q2]] * 1.003)): continue
            LH = H[ph[q]]; stop = sw_low * 0.998
            vflag = bool(not np.isnan(vm[i]) and vm[i] > 0 and V[i:rb + 1].max() / vm[i] >= 2)
            # E1
            if rb - last.get((pool, "E1"), -99) >= 16 and C[rb] <= level * 1.03:
                last[(pool, "E1")] = rb; e = O[rb + 1] * 1.001
                if e > stop: finalize(pool, "E1", vflag, rb, rb + 1, e, stop)
            # E2
            choch = None
            for k in range(rb, min(n - 2, rb + 30)):
                if C[k] < sw_low * 0.999: break
                if C[k] > LH: choch = k; break
            if choch is not None and choch - last.get((pool, "E2"), -99) >= 16 and C[choch] <= LH * 1.02:
                last[(pool, "E2")] = choch; e = O[choch + 1] * 1.001
                if e > stop: finalize(pool, "E2", vflag, choch, choch + 1, e, stop)
            # displacement for E3 / E4
            dd = next((k for k in range(rb, min(n - 6, rb + 13)) if not np.isnan(atr[k]) and C[k] > O[k] and (C[k] - O[k]) >= 1.5 * atr[k] and C[k] >= L[k] + 0.6 * (H[k] - L[k])), None)
            if dd is None: continue
            IH = H[dd:dd + 4].max()
            if rb - last.get((pool, "E3"), -99) >= 16:
                lvl = IH - 0.705 * (IH - sw_low)
                if lvl > sw_low * 1.002:
                    for m_ in range(dd + 4, min(n - 1, dd + 4 + 24)):
                        if C[m_] < sw_low: break
                        if L[m_] <= lvl:
                            last[(pool, "E3")] = rb; finalize(pool, "E3", vflag, m_, m_, min(O[m_], lvl), stop); break
            if rb - last.get((pool, "E4"), -99) >= 16:
                fv = next((L[k + 1] for k in range(dd - 1, dd + 2) if L[k + 1] > H[k - 1] and C[k] > O[k]), None)
                if fv is not None and fv > sw_low * 1.002:
                    for m_ in range(dd + 4, min(n - 1, dd + 4 + 24)):
                        if C[m_] < sw_low: break
                        if L[m_] <= fv:
                            last[(pool, "E4")] = rb; finalize(pool, "E4", vflag, m_, m_, min(O[m_], fv), stop); break
        if rng.random() < 0.01:
            st = L[i - 19:i + 1].min() * 0.998; e = O[i + 1] * 1.001
            if e > st: finalize("CTRL", "CTRL", False, i, i + 1, e, st)
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
jobs = [(s, f) for f in CFG for s in syms]
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(per_coin, jobs) for r in part]
print(f"عملات {len(syms)} · صفقات مرشحة {len(R)}")
btc = fetch("BTC_USDT", "Day1", 86400, 520); bt, bc = btc["time"], btc["close"]


def regime(t):
    k = np.searchsorted(bt, t) - 1
    if k < 31: return "?"
    r = bc[k] / bc[k - 30] - 1
    return "صاعد" if r > 0.08 else "هابط" if r < -0.08 else "جانبي"


def boot(a, B=1500):
    return np.array([rng.choice(a, len(a)).mean() for _ in range(B)])


def metrics(trs, key="bsl"):
    if len(trs) < 8: return f"n={len(trs)} (قليل)"
    s = sorted(trs, key=lambda x: x[key][3]); Rm = np.array([r[key][0] for r in s]); P = np.array([r[key][1] for r in s])
    w, l = Rm[Rm > 0], Rm[Rm <= 0]; pf = w.sum() / abs(l.sum()) if len(l) and l.sum() != 0 else float("inf")
    cum = np.cumsum(Rm); mdd = (np.maximum.accumulate(cum) - cum).max()
    mo = {}
    for r in s: mo.setdefault(datetime.fromtimestamp(r[key][3], timezone.utc).strftime("%Y-%m"), []).append(r[key][0])
    ms = np.array([sum(v) for v in mo.values()]); sh = ms.mean() / ms.std() * np.sqrt(12) if len(ms) >= 4 and ms.std() > 0 else float("nan")
    b = boot(Rm, 1000)
    return (f"n={len(Rm)} · فوز {np.mean(Rm>0)*100:.0f}% · ربح {w.mean() if len(w) else 0:+.2f}R · خسارة {l.mean() if len(l) else 0:+.2f}R · توقع {Rm.mean():+.3f}R (CI {np.percentile(b,2.5):+.2f}..{np.percentile(b,97.5):+.2f}) = {P.mean():+.2f}% · PF {pf:.2f} · "
            f"تراجع {mdd:.1f}R · شارب {sh:+.2f} · 2R {np.mean([1 if r['r2'][2]=='T' else 0 for r in trs])*100:.0f}% · أشهر موجبة {sum(sum(v)>0 for v in mo.values())}/{len(mo)}")


rows = []
POOLN = {"P1": "قاع تأرجح", "P2": "قيعان متساوية", "P3": "قاع اليوم السابق", "P4": "قاع 48 شمعة"}
ENTN = {"E1": "إغلاق الاستعادة", "E2": "+CHoCH", "E3": "+اندفاع+OTE", "E4": "+اندفاع+FVG"}
for fk in CFG:
    allr = [r for r in R if r["frame"] == fk]
    tmin, tmax = min(r["t"] for r in allr), max(r["t"] for r in allr); cut = tmin + 0.6 * (tmax - tmin)
    print(f"\n########## فريم {fk}: {datetime.fromtimestamp(tmin, timezone.utc):%Y-%m-%d} → {datetime.fromtimestamp(tmax, timezone.utc):%Y-%m-%d} · فاصل التطوير/الاختبار {datetime.fromtimestamp(cut, timezone.utc):%Y-%m-%d}")
    ctrl = [r for r in allr if r["pool"] == "CTRL"]
    for nm, sub in (("عشوائي تطوير", [r for r in ctrl if r["t"] < cut]), ("عشوائي اختبار", [r for r in ctrl if r["t"] >= cut])):
        a = np.array([r["bsl"][0] for r in sub]); print(f"  {nm}: n={len(a)} توقع {a.mean():+.3f}R")
    print(f"  {'التركيبة':44s} {'n تطوير':>7s} {'توقع تطوير':>10s} | {'n اختبار':>8s} {'توقع اختبار':>11s} {'CI':>14s} {'p':>6s} {'PF':>5s} {'فوز':>4s}  حكم")
    for pool in ("P1", "P2", "P3", "P4"):
        for ent in ENTN:
            for vm_ in (False, True):
                sel = [r for r in allr if r["pool"] == pool and r["entry"] == ent and (r["vol"] or not vm_)]
                dv = np.array([r["bsl"][0] for r in sel if r["t"] < cut]); ho = np.array([r["bsl"][0] for r in sel if r["t"] >= cut])
                name = f"{POOLN[pool]} | {ENTN[ent]}{' | حجم≥2×' if vm_ else ''}"
                if len(dv) < 20 or len(ho) < 15:
                    print(f"  {name:44s} {len(dv):7d} {'-':>10s} | {len(ho):8d} (عيّنة قليلة)"); continue
                b = boot(ho); lo, hi = np.percentile(b, [2.5, 97.5]); pv = float(np.mean(b <= 0))
                pf = ho[ho > 0].sum() / abs(ho[ho <= 0].sum()) if (ho <= 0).any() and ho[ho <= 0].sum() != 0 else float("inf")
                prom = dv.mean() > 0 and ho.mean() > 0 and lo > 0 and len(ho) >= 50
                print(f"  {name:44s} {len(dv):7d} {dv.mean():+10.3f} | {len(ho):8d} {ho.mean():+11.3f} {lo:+6.2f}..{hi:+5.2f} {pv:6.3f} {pf:5.2f} {np.mean(ho>0)*100:3.0f}%  {'✅ مُرقّى' if prom else ''}")
                rows.append((fk, pool, ent, vm_, name, dv.mean(), ho.mean(), lo, pv, len(ho), prom, sel))
print(f"\nعدد التركيبات المختبرة: {len(rows)} (+ ما أُهمل لقلة العيّنة) · عتبة بونفيروني للدلالة p<{0.05/max(1,len(rows)):.4f}")
prom = [r for r in rows if r[10]]
print(f"التركيبات المُرقّاة (تطوير>0 و اختبار>0 و حد CI الأدنى>0 و n≥50): {len(prom)}")
for r in sorted(prom, key=lambda x: -x[6])[:5]:
    fk, pool, ent, vm_, name, dm, hm, lo, pv, nh, _, sel = r
    print(f"\n=== {fk} · {name}: p={pv:.4f} · يمرّ بونفيروني؟ {'نعم' if pv < 0.05/len(rows) else 'لا'}")
    print("  كل الفترة، هدف BSL :", metrics(sel, "bsl")); print("  كل الفترة، +2R ثابت:", metrics(sel, "r2"))
    s = sorted(sel, key=lambda x: x["t"]); ch = np.array_split(np.arange(len(s)), 5)
    print("  5 أجزاء زمنية: " + " | ".join(f"{np.mean([s[i]['bsl'][0] for i in c]):+.2f}" for c in ch))
    print("  أنظمة السوق: " + " · ".join(f"{g} n={len(v)} {np.mean(v):+.2f}R" for g in ("صاعد", "هابط", "جانبي") for v in [[x['bsl'][0] for x in s if regime(x['t']) == g]] if v))
    Rm = np.sort([x['bsl'][0] for x in s]); print(f"  بدون أفضل 5 صفقات: {Rm[:-5].mean():+.3f}R")
if not prom:
    print("\nلا توجد أي تركيبة مُرقّاة. أعلى 5 توقعاً في الاختبار (للشفافية فقط، ليست أدلة):")
    for r in sorted(rows, key=lambda x: -x[6])[:5]:
        print(f"   {r[0]} · {r[4]}: تطوير {r[5]:+.3f}R · اختبار {r[6]:+.3f}R (n={r[9]}, حد CI الأدنى {r[7]:+.2f}, p={r[8]:.3f})")
