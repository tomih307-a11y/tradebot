"""CONFIRMATION on UNSEEN COINS. The liquidity search found one consistent pattern on 1H (sweep of a liquidity pool -> bullish displacement -> limit entry at the FVG top / 70.5% retrace),
positive in both development and hold-out for several pools, but never passing the multiple-testing bar. Hypothesis H* is now FIXED: frame 1H, pools P1+P3+P4 (swing low, previous-day low, 48-bar low),
entry E4 (FVG) [and E3 (OTE) as the secondary variant], exits/costs exactly as before. It is tested on coins 151..450 of the liquid universe that the search NEVER touched (same calendar period, so market regime is shared;
only the coin selection is independent). Coins 1..150 (where the pattern was found) are printed separately as the in-sample reference.
PRE-REGISTERED SUCCESS CRITERIA on the unseen coins: expectancy > 0 with the bootstrap 95% CI lower bound > 0, n >= 100, >= 3 of 5 chronological folds positive, >= 50% of months positive, and still > 0 after removing the best 5 trades. Anything less = not confirmed."""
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
        out.append({"sym": sym, "frame": fk, "pool": pool, "entry": entry, "vol": vflag, "t": int(T[i0]), "bsl": res["bsl"], "r2": res["r2"]})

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
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:450]

CFG = {"1س": CFG["1س"]}
jobs = [(sym_, "1س") for sym_ in syms]
IDX = {sym_: k for k, sym_ in enumerate(syms)}
with ThreadPoolExecutor(6) as ex:
    R = [r for part in ex.map(per_coin, jobs) for r in part]
print(f"عملات {len(syms)} (منها غير مرئية {max(0, len(syms)-150)}) · صفقات مرشحة {len(R)}")
btc = fetch("BTC_USDT", "Day1", 86400, 520); bt, bc = btc["time"], btc["close"]
for r in R: r["idx"] = IDX[r["sym"]]


def regime(t):
    k = np.searchsorted(bt, t) - 1
    if k < 31: return "?"
    x = bc[k] / bc[k - 30] - 1
    return "صاعد" if x > 0.08 else "هابط" if x < -0.08 else "جانبي"


def boot(a, B=1500):
    return np.array([rng.choice(a, len(a)).mean() for _ in range(B)])


def dedupe(trs):
    out, last = [], {}
    for r in sorted(trs, key=lambda x: x["t"]):
        if r["t"] - last.get(r["sym"], 0) >= 16 * 3600:
            out.append(r); last[r["sym"]] = r["t"]
    return out


def report(title, trs, crit=False):
    if len(trs) < 15: print(f"{title}: n={len(trs)} (قليل)"); return
    s = sorted(trs, key=lambda x: x["t"]); Rm = np.array([r["bsl"][0] for r in s]); P = np.array([r["bsl"][1] for r in s])
    w, l = Rm[Rm > 0], Rm[Rm <= 0]; pf = w.sum() / abs(l.sum()) if len(l) and l.sum() != 0 else float("inf")
    so = sorted(trs, key=lambda x: x["bsl"][3]); cum = np.cumsum([r["bsl"][0] for r in so]); mdd = (np.maximum.accumulate(cum) - cum).max()
    b = boot(Rm); lo, hi = np.percentile(b, [2.5, 97.5])
    ch = np.array_split(np.arange(len(s)), 5); folds = [np.mean([s[i]["bsl"][0] for i in c]) for c in ch]
    mo = {}
    for r in s: mo.setdefault(datetime.fromtimestamp(r["t"], timezone.utc).strftime("%Y-%m"), []).append(r["bsl"][0])
    msum = np.array([sum(v) for v in mo.values()]); sh = msum.mean() / msum.std() * np.sqrt(12) if len(msum) >= 4 and msum.std() > 0 else float("nan")
    srt = np.sort(Rm); wo5 = srt[:-5].mean()
    reg = " · ".join(f"{g} n={len(v)} {np.mean(v):+.2f}R" for g in ("صاعد", "هابط", "جانبي") for v in [[x["bsl"][0] for x in s if regime(x["t"]) == g]] if v)
    print(f"{title}: n={len(Rm)} · فوز {np.mean(Rm>0)*100:.0f}% · ربح {w.mean():+.2f}R · خسارة {l.mean():+.2f}R · توقع {Rm.mean():+.3f}R (CI {lo:+.2f}..{hi:+.2f}) = {P.mean():+.2f}% · PF {pf:.2f} · تراجع {mdd:.1f}R · شارب {sh:+.2f} · بلغ 2R {np.mean([1 if r['r2'][2]=='T' else 0 for r in s])*100:.0f}%")
    print(f"    أجزاء: " + " | ".join(f"{x:+.2f}" for x in folds) + f" (موجبة {sum(x>0 for x in folds)}/5) · أشهر موجبة {sum(sum(v)>0 for v in mo.values())}/{len(mo)} · بدون أفضل 5: {wo5:+.3f}R · +2R ثابت: {np.mean([r['r2'][0] for r in s]):+.3f}R")
    print(f"    الأنظمة: {reg}")
    if crit:
        ok = [lo > 0, len(Rm) >= 100, sum(x > 0 for x in folds) >= 3, sum(sum(v) > 0 for v in mo.values()) >= 0.5 * len(mo), wo5 > 0]
        print("    معايير مسبقة [CI>0, n≥100, 3/5 أجزاء, ≥50% أشهر, بدون أفضل5>0]: " + " ".join("✅" if x else "❌" for x in ok) + ("  → ✅ مؤكَّد" if all(ok) else "  → ❌ غير مؤكَّد"))


POOLS = ("P1", "P3", "P4")
for ent, nm in (("E4", "FVG"), ("E3", "OTE")):
    print(f"\n################ H*: 1س · سحب سيولة (قاع تأرجح/قاع اليوم السابق/قاع 48 شمعة) + اندفاع + دخول {nm}")
    for lab, sel in (("غير مرئية (151..450)", lambda r: r["idx"] >= 150), ("مرئية سابقاً (1..150) — داخل العينة", lambda r: r["idx"] < 150)):
        trs = dedupe([r for r in R if r["entry"] == ent and r["pool"] in POOLS and sel(r)])
        report(f"[{lab}] مجمّع", trs, crit=(r"غير" in lab) and ent == "E4")
    for pool in POOLS:
        trs = [r for r in R if r["entry"] == ent and r["pool"] == pool and r["idx"] >= 150]
        report(f"   غير مرئية · {pool}", trs)
ct = [r for r in R if r["pool"] == "CTRL"]
for lab, sel in (("غير مرئية", lambda r: r["idx"] >= 150), ("مرئية", lambda r: r["idx"] < 150)):
    a = np.array([r["bsl"][0] for r in ct if sel(r)])
    print(f"عشوائي بنفس المخرج [{lab}]: n={len(a)} توقع {a.mean():+.3f}R")
