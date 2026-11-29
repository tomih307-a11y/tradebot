"""Honest walk-forward search for the 'buy the sharp dip' family (long only), 4H signals on MEXC USDT futures, 15m exit path.
Signal on a closed 4H candle: close is >= D% below the 7-day high (42 candles), candle is green (conf=green) or green and +2% vs previous close (conf=strong). Cooldown 24h/coin.
Entry next 15m open (+slippage). Exit: initial stop S%, once peak >= +4% trail T% below peak (floor = entry), no target, 10-day cap.
Grid D{15,25,35} x conf{green,strong} x S{8,12,20} x T{4,6,8} = 54 configs. Selection on the FIRST 60% of signal times only (needs n>=60), then the untouched LAST 40% is the test.
Costs: fees 0.2% + slippage per side (0.3% main). Control: random 4H closes of the same coins with the same exit. Reports holdout CI (month blocks), concentration, slippage sensitivity, and the distribution over all 54 configs (multiple-comparison honesty)."""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
DAYS = 400
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(33)
HORIZON = 10 * 86400
DS, CONFS, SS, TS = (15, 25, 35), ("green", "strong"), (8, 12, 20), (4, 6, 8)
EX = [(s, t) for s in SS for t in TS]


def fetch(sym, itv, a, b, step):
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


def exits(m, j0, e):
    H, L, C, T = m["high"], m["low"], m["close"], m["time"]
    end = T[j0] + HORIZON
    state = {ex: [e * (1 - ex[0] / 100), e, False, None] for ex in EX}   # sl, peak, trail, gross
    left = len(EX)
    for j in range(j0, len(T)):
        if T[j] > end:
            break
        for ex, st in state.items():
            if st[3] is not None:
                continue
            if L[j] <= st[0]:
                st[3] = (st[0] / e - 1) * 100; left -= 1; continue
            if H[j] > st[1]:
                st[1] = H[j]
            if not st[2] and (st[1] - e) / e * 100 >= 4.0:
                st[2] = True
            if st[2]:
                st[0] = max(st[0], st[1] * (1 - ex[1] / 100), e)
        if left == 0:
            break
    last = (C[min(j, len(C) - 1)] / e - 1) * 100
    return [state[ex][3] if state[ex][3] is not None else last for ex in EX]


def work(sym):
    h4 = fetch(sym, "Hour4", now - DAYS * 86400, now, 14400)
    if len(h4["time"]) < 300:
        return []
    T, O, H, L, C = (h4[k] for k in ("time", "open", "high", "low", "close"))
    n = len(T)
    sig, last = [], -99
    for i in range(45, n - 1):
        if T[i] + 14400 > now - 2 * 86400:
            break
        dd = (C[i] / H[i - 42:i].max() - 1) * 100
        green = C[i] > O[i]
        if dd <= -15 and green and i - last >= 6:
            last = i
            sig.append((i, dd, (C[i] / C[i - 1] - 1) * 100 >= 2.0))
    pts = [(i, "T", dd, strong) for i, dd, strong in sig] + [(int(rng.integers(45, n - 1)), "C", 0, False) for _ in sig]
    out = []
    for i, kind, dd, strong in pts:
        t0 = int(T[i] + 14400)
        if t0 > now - 11 * 86400:
            continue
        m = fetch(sym, "Min15", t0 - 900, min(now, t0 + HORIZON + 86400), 900)
        if len(m["time"]) < 300:
            continue
        j0 = int(np.searchsorted(m["time"], t0))
        if j0 >= len(m["time"]) - 5 or m["time"][j0] - t0 > 3600:
            continue
        out.append((sym, t0, kind, dd, strong, exits(m, j0, m["open"][j0])))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:260]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
TS_ = [r for r in res if r[2] == "T"]; CT = [r for r in res if r[2] == "C"]
print(f"عملات {len(tick)} · إشارات (هبوط ≥15% عن قمة 7 أيام + شمعة خضراء) {len(TS_)} · عشوائي {len(CT)}")
cut = np.quantile([r[1] for r in TS_], 0.6)
print("تاريخ الفصل بين التدريب والاختبار:", datetime.fromtimestamp(cut, timezone.utc).strftime("%Y-%m-%d"))
SLIP = 0.3


def sel(rows, D, conf):
    return [r for r in rows if -r[3] >= D and (conf == "green" or r[4])]


def pnl(rows, k, slip=SLIP):
    return np.array([r[5][k] for r in rows]) - 0.2 - 2 * slip


def boot(p, rows):
    mo = np.array([datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m") for r in rows]); um = np.unique(mo)
    return np.percentile([np.concatenate([p[mo == m] for m in rng.choice(um, len(um))]).mean() for _ in range(1500)], [2.5, 97.5])


cfgs = [(D, c, k) for D in DS for c in CONFS for k in range(len(EX))]
rows_ = []
for D, c, k in cfgs:
    tr = [r for r in sel(TS_, D, c) if r[1] < cut]; te = [r for r in sel(TS_, D, c) if r[1] >= cut]
    if len(tr) < 60 or len(te) < 30:
        continue
    rows_.append((pnl(tr, k).mean(), D, c, k, len(tr), len(te), pnl(te, k).mean()))
rows_.sort(reverse=True)
print(f"\nإعدادات صالحة (تدريب ≥60 وصفقات اختبار ≥30): {len(rows_)} من {len(cfgs)}")
print(f"\n== أفضل 6 إعدادات حسب التدريب فقط → نتيجتها على الاختبار غير المرئي (انزلاق {SLIP}%)")
print(f"{'هبوط':>5s} {'تأكيد':>7s} {'وقف':>4s} {'متحرك':>6s} {'n تدريب':>8s} {'متوسط تدريب':>12s} {'n اختبار':>9s} {'متوسط اختبار':>13s}")
for tm, D, c, k, ntr, nte, tem in rows_[:6]:
    print(f"{D:4d}% {c:>7s} {EX[k][0]:3d}% {EX[k][1]:5d}% {ntr:8d} {tm:+11.2f}% {nte:9d} {tem:+12.2f}%")
allte = np.array([r[6] for r in rows_]); alltr = np.array([r[0] for r in rows_])
print(f"\nكل الإعدادات الصالحة على الاختبار: وسيط {np.median(allte):+.2f}% · {np.mean(allte>0)*100:.0f}% منها موجب · أفضلها {allte.max():+.2f}% · أسوأها {allte.min():+.2f}% · ارتباط التدريب بالاختبار {np.corrcoef(alltr, allte)[0,1]:+.2f}")
if rows_:
    tm, D, c, k, ntr, nte, tem = rows_[0]
    te = sorted(sel([r for r in TS_ if r[1] >= cut], D, c), key=lambda r: r[1])
    ctl = [r for r in CT if r[1] >= cut]
    p = pnl(te, k); lo, hi = boot(p, te)
    pc = pnl(ctl, k)
    syms = Counter(r[0] for r in te); top5 = {s for s, _ in syms.most_common(5)}
    keep = np.array([r[0] not in top5 for r in te])
    print(f"\n== الإعداد المختار بالتدريب: هبوط ≥{D}% · تأكيد {c} · وقف {EX[k][0]}% · متحرك {EX[k][1]}%")
    print(f"  على الاختبار غير المرئي: n={len(te)} · فوز {np.mean(p>0)*100:.0f}% · متوسط {p.mean():+.2f}% (CI {lo:+.2f}..{hi:+.2f}) · وسيط {np.median(p):+.2f}% · عشوائي بنفس الخروج {pc.mean():+.2f}% (n={len(ctl)})")
    print(f"  بدون أفضل 10 صفقات: {np.sort(p)[:-10].mean():+.2f}% · بدون أكثر 5 عملات تكراراً: {p[keep].mean():+.2f}% · أسوأ صفقة {p.min():+.1f}% · أفضل {p.max():+.1f}%")
    for sl in (0.1, 0.3, 0.5):
        print(f"  انزلاق {sl}%: متوسط {pnl(te, k, sl).mean():+.2f}%")
    mo = {}
    for r, v in zip(te, p):
        mo.setdefault(datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m"), []).append(v)
    print("  حسب الشهر (اختبار): " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))
