"""Mechanical SHORT version of the SMC order-block retest (4H and daily, MEXC futures, ~540 days, 150 coins), tested by BTC regime.
Signal: first retest of a bearish LuxAlgo-style internal order block (high >= zone low and close <= zone high; no touch since creation). Entry: next open (-0.1% adverse slippage).
Stop: zone high + k*ATR14 (k 0/0.25/0.5). Target: recent swing low (60 bars) if reward/risk >= 1.5 or >= 2, or fixed 2R / 3R. Exit all at stop/target (stop first), cap 180 bars (4H) / 60 (daily).
Costs: fees 0.16% + slippage 0.1% on exit + entry slippage. Regime: BTC daily close above/below its EMA20 (last completed day). Selection on the first 60% of signal times (inside the down regime), test on the last 40%.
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
rng = np.random.default_rng(123)
KS = (0.0, 0.25, 0.5)
TGT = (("swing1.5", 1.5), ("swing2", 2.0), ("fix2", 2.0), ("fix3", 3.0))
CFG = [(k, t) for k in KS for t in TGT]
TFS = {"4س": ("Hour4", 14400, 180), "يومي": ("Day1", 86400, 60)}
COST = 0.16 + 0.1 + 0.1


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


def sim_short(m, j0, e, stop, tp, hold):
    H, L, C = m["high"], m["low"], m["close"]
    for j in range(j0, min(len(H), j0 + hold)):
        if H[j] >= stop:
            return (e - stop) / e * 100
        if L[j] <= tp:
            return (e - tp) / e * 100
    return (e - C[min(len(C) - 1, j0 + hold - 1)]) / e * 100


def levels(m, i, e, A, cfg, zone_hi):
    k, (nm, rr) = cfg
    stop = zone_hi + k * A
    risk = stop - e
    if risk <= 0 or risk / e > 0.25:
        return None
    if nm.startswith("swing"):
        tp = m["low"][max(0, i - 59):i + 1].min()
        if tp >= e or (e - tp) / risk < rr:
            return None
    else:
        tp = e - rr * risk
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
                if ob["bias"] != -1 or id(ob) in used or ob["created"] >= i:
                    continue
                if H[i] >= ob["lo"] and C[i] <= ob["hi"]:
                    first = all(not (H[q] >= ob["lo"]) for q in range(ob["created"] + 1, i))
                    used.add(id(ob))
                    if not first or np.isnan(A[i]):
                        continue
                    e = O[i + 1] * 0.999
                    res = []
                    for cfg in CFG:
                        lv = levels(m, i, e, A[i], cfg, ob["hi"])
                        res.append(None if lv is None else (lv, sim_short(m, i + 1, e, lv[0], lv[1], hold), ((lv[1] / e - 1) * 100, (lv[0] / e - 1) * 100)))
                    if all(x is None for x in res):
                        continue
                    ctl = []
                    for _ in range(3):
                        q = int(rng.integers(60, n - hold - 2))
                        ec = O[q + 1] * 0.999
                        cr = []
                        for r_ in res:
                            if r_ is None:
                                cr.append(None); continue
                            tpp, spp = r_[2]
                            cr.append(sim_short(m, q + 1, ec, ec * (1 + spp / 100), ec * (1 + tpp / 100), hold))
                        ctl.append(cr)
                    out.append((sym, tfname, int(T[i + 1]), [None if r_ is None else r_[1] for r_ in res], ctl))
    return out


def ema_(x, n):
    a, r, v = 2 / (n + 1), np.empty(len(x)), None
    for i, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
bt = fetch("BTC_USDT", "Day1", 86400); bt_ema = ema_(bt["close"], 20); bt_ct = bt["time"] + 86400


def up(t):
    j = np.searchsorted(bt_ct, t, side="right") - 1
    return bool(j >= 20 and bt["close"][j] > bt_ema[j])


print(f"عملات {len(tick)} · إشارات إعادة اختبار أوردر بلوك هابط: 4س {sum(1 for r in res if r[1]=='4س')} · يومي {sum(1 for r in res if r[1]=='يومي')}")


def summ(vals, ctl=None):
    v = np.array(vals) - COST
    if len(v) < 10:
        return f"n={len(v)} قليل"
    bs = [rng.choice(v, len(v)).mean() for _ in range(1500)]
    s = f"n={len(v)} · فوز {np.mean(v>0)*100:.0f}% · متوسط {v.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(v):+.2f}% · بدون أفضل 3 {np.sort(v)[:-3].mean() if len(v)>12 else float('nan'):+.2f}%"
    if ctl:
        s += f" · عشوائي {np.mean(np.array(ctl)-COST):+.2f}%"
    return s


for tf in TFS:
    R = [r for r in res if r[1] == tf]
    if len(R) < 40:
        print(f"\n== {tf}: إشارات قليلة ({len(R)})"); continue
    flags = [up(r[2]) for r in R]
    print(f"\n########## {tf}: {len(R)} إشارة بيع · اتجاه البيتكوين: صاعد {sum(flags)} / هابط {len(flags)-sum(flags)}")
    print(f"{'وقف(ATR)':>9s} {'هدف':>9s} | {'هابط: n':>8s} {'متوسط':>8s} {'فوز':>5s} {'عشوائي':>8s} | {'صاعد: n':>8s} {'متوسط':>8s} {'فوز':>5s} {'عشوائي':>8s}")
    for ci, (k, (nm, rr)) in enumerate(CFG):
        row = []
        for want in (False, True):
            sel = [(r[3][ci], r[4]) for r, f in zip(R, flags) if f == want and r[3][ci] is not None]
            if len(sel) < 20:
                row.append("   قليل"); continue
            v = np.array([x for x, _ in sel]) - COST; c = np.mean([cc[ci] - COST for _, cs in sel for cc in cs if cc[ci] is not None])
            row.append(f"{len(v):8d} {v.mean():+7.2f}% {np.mean(v>0)*100:4.0f}% {c:+7.2f}%")
        print(f"{k:9.2f} {nm:>9s} | {row[0]} | {row[1]}")
    # walk-forward inside the DOWN regime
    D = [r for r, f in zip(R, flags) if not f]
    if len(D) < 60:
        continue
    cut = np.quantile([r[2] for r in D], 0.6)
    print(f"\n-- اختيار بالتدريب داخل الاتجاه الهابط (فصل {datetime.fromtimestamp(cut, timezone.utc):%Y-%m-%d}) → اختبار")
    rows = []
    for ci in range(len(CFG)):
        tr = [r[3][ci] for r in D if r[2] < cut and r[3][ci] is not None]; te = [r[3][ci] for r in D if r[2] >= cut and r[3][ci] is not None]
        if len(tr) < 25 or len(te) < 15:
            continue
        rows.append((np.mean(np.array(tr) - COST), np.mean(np.array(te) - COST), ci, len(tr), len(te)))
    rows.sort(reverse=True)
    for a, b, ci, ntr, nte in rows[:5]:
        k, (nm, rr) = CFG[ci]
        print(f"   وقف {k:.2f} ATR · {nm:9s} · تدريب n={ntr} {a:+.2f}% → اختبار n={nte} {b:+.2f}%")
    if rows:
        te_ = np.array([x[1] for x in rows]); tr_ = np.array([x[0] for x in rows])
        print(f"   كل التركيبات على الاختبار: وسيط {np.median(te_):+.2f}% · موجب {np.mean(te_>0)*100:.0f}% · ارتباط {np.corrcoef(tr_, te_)[0,1] if len(rows)>3 else float('nan'):+.2f}")
        ci = rows[0][2]
        te = [r for r in D if r[2] >= cut and r[3][ci] is not None]
        ctl = [c[ci] for r in te for c in r[4] if c[ci] is not None]
        print("   المختارة بالتدريب على الاختبار: " + summ([r[3][ci] for r in te], ctl))
        mo = {}
        for r in te:
            mo.setdefault(datetime.fromtimestamp(r[2], timezone.utc).strftime("%Y-%m"), []).append(r[3][ci] - COST)
        print("   حسب الشهر: " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))
