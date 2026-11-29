"""Walk-forward search of the exit for the SAMA-MOMENTUM long signals (same entry rules as sama_ml_test.py: 4H green candle >= +8%, volume >= 3x, prior range >= 15%, daily close > EMA20),
signals with and without the user's ML filter. Exit grid on 5m candles: initial stop S in {4,6,8}% x trailing T in {3,5,8,12,16}% (trailing arms at +4%, floor = entry, no target, 10-day cap) = 15 configs.
Entry = open of the next 5m candle after the 4H close (+slippage). Selection on the FIRST 60% of signal times only, then the untouched LAST 40% is the test. Control: random 4H closes of the same coins with the same exit.
"""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import joblib
import numpy as np
import scanner as S

now = int(time.time())
DAYS = 400
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(44)
HORIZON = 10 * 86400
B = joblib.load("sama_momentum_ml_model.joblib")
FEATS = B["features"]
TH = float(B["threshold"])


def fetch(sym, itv, a, b, step):
    out = {k: [] for k in ("time", "open", "high", "low", "close", "vol")}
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


def ema(x, n):
    a, r, v = 2 / (n + 1), np.full(len(x), np.nan), None
    for i, c in enumerate(x):
        if np.isnan(c):
            r[i] = np.nan; continue
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.full(len(c), np.nan), np.full(len(c), np.nan)
    if len(c) <= n:
        return au
    au[n] = up[1:n + 1].mean(); ad[n] = dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n; ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    rs = au / np.where(ad == 0, 1e-12, ad)
    return 100 - 100 / (1 + rs)


def stoch_k(c, n=14, ks=3):
    r = rsi(c, n)
    raw = np.full(len(c), np.nan)
    for i in range(2 * n, len(c)):
        w = r[i - n + 1:i + 1]
        raw[i] = (r[i] - w.min()) / ((w.max() - w.min()) or 1e-12) * 100
    k = np.full(len(c), np.nan)
    for i in range(2 * n + ks - 1, len(c)):
        k[i] = raw[i - ks + 1:i + 1].mean()
    return k


def pmo(c, l1=4, l2=20, sg=10):
    roc = np.concatenate([[0.0], (c[1:] / c[:-1] - 1) * 100])
    p = ema(10 * ema(roc, l1) * 0 + 10 * ema(roc, l1), l2) if False else ema(10 * ema(roc, l1), l2)
    return p, ema(p, sg)


SS, TT = (4, 6, 8), (3, 5, 8, 12, 16)
CFG = [(a, b) for a in SS for b in TT]


def exits_multi(m, j0, e):
    H, L, C, T = m["high"], m["low"], m["close"], m["time"]
    end = T[j0] + HORIZON
    st = {c: [e * (1 - c[0] / 100), e, False, None] for c in CFG}
    left = len(CFG)
    last = j0
    for j in range(j0, len(T)):
        if T[j] > end:
            break
        last = j
        for c, x in st.items():
            if x[3] is not None:
                continue
            if L[j] <= x[0]:
                x[3] = (x[0] / e - 1) * 100; left -= 1; continue
            if H[j] > x[1]:
                x[1] = H[j]
            if not x[2] and (x[1] - e) / e * 100 >= 4.0:
                x[2] = True
            if x[2]:
                x[0] = max(x[0], x[1] * (1 - c[1] / 100), e)
        if left == 0:
            break
    mark = (C[last] / e - 1) * 100
    return [st[c][3] if st[c][3] is not None else mark for c in CFG]


def work(sym):
    h4 = fetch(sym, "Hour4", now - DAYS * 86400, now, 14400)
    dd = fetch(sym, "Day1", now - (DAYS + 60) * 86400, now, 86400)
    if len(h4["time"]) < 300 or len(dd["time"]) < 60:
        return []
    T, O, H, L, C, V = (h4[k] for k in ("time", "open", "high", "low", "close", "vol"))
    ema20d = ema(dd["close"], 20); ema20d[:19] = np.nan
    dct = dd["time"] + 86400
    E20 = ema(C, 20); R14 = rsi(C, 14); K4 = stoch_k(C); P4, S4 = pmo(C)
    n = len(T)
    pts = []
    for i in range(45, n - 1):
        if T[i] + 14400 > now:
            break
        mv = (C[i] / C[i - 1] - 1) * 100
        if not (mv >= 8.0 and C[i] > O[i]):
            continue
        vs = V[i] / (np.mean(V[i - 20:i]) or 1e-12)
        if vs < 3.0:
            continue
        w = C[i - 21:i]
        prior = (w.max() - w.min()) / w.min() * 100
        if prior < 15:
            continue
        jd = np.searchsorted(dct, T[i] + 14400, side="right") - 1
        if not (jd >= 0 and not np.isnan(ema20d[jd]) and C[i] > ema20d[jd]):
            continue
        rngc = H[i] - L[i]
        atr20 = np.mean(H[i - 20:i] - L[i - 20:i])
        gaps = np.abs(P4[i - 10:i] - S4[i - 10:i])
        vec = [abs(mv), vs, R14[i], abs((C[i] - E20[i]) / E20[i] * 100), (H[i] - max(O[i], C[i])) / rngc * 100 if rngc > 0 else 0,
               rngc / atr20 if atr20 else np.nan, prior, K4[i], abs(P4[i] - S4[i]) / (np.mean(gaps) or np.nan)]
        pts.append((i, vec))
    rngc_ = np.random.default_rng(abs(hash(sym)) % 2 ** 32)
    ctl = [int(rngc_.integers(45, n - 1)) for _ in pts]
    allp = [(i, vec, "T") for i, vec in pts] + [(i, None, "C") for i in ctl]
    if not allp:
        return []
    out = []
    for i, vec, kind in allp:
        t0 = int(T[i] + 14400)
        if t0 > now - 11 * 86400:
            continue
        m5 = fetch(sym, "Min5", t0 - 300, min(now, t0 + HORIZON + 86400), 300)
        if len(m5["time"]) < 500:
            continue
        j0 = int(np.searchsorted(m5["time"], t0))
        if j0 >= len(m5["time"]) - 5 or m5["time"][j0] - t0 > 3600:
            continue
        out.append((sym, t0, kind, vec, exits_multi(m5, j0, m5["open"][j0])))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:420]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
TS_ = [r for r in res if r[2] == "T" and all(np.isfinite(r[3]))]
CT = [r for r in res if r[2] == "C"]
X = np.array([r[3] for r in TS_])
pr = B["model"].predict_proba(B["scaler"].transform(X))[:, 1]
mlpass = pr >= TH
print(f"عملات {len(tick)} · إشارات كاملة القواعد {len(TS_)} (تمر من فلتر الذكاء {mlpass.sum()}) · عشوائي {len(CT)} · عتبة {TH:.3f}")
SLIP = 0.3
cut = np.quantile([r[1] for r in TS_], 0.6)
print("تاريخ الفصل بين التدريب والاختبار:", datetime.fromtimestamp(cut, timezone.utc).strftime("%Y-%m-%d"))


def pnl(rows, k, slip=SLIP):
    return np.array([r[4][k] for r in rows]) - 0.2 - 2 * slip


def boot(p, rows):
    mo = np.array([datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m") for r in rows]); um = np.unique(mo)
    return np.percentile([np.concatenate([p[mo == m] for m in rng.choice(um, len(um))]).mean() for _ in range(1500)], [2.5, 97.5])


def analyse(rows_all, name):
    tr = [r for r in rows_all if r[1] < cut]; te = [r for r in rows_all if r[1] >= cut]
    ct = [r for r in CT if r[1] >= cut]
    print(f"\n########## {name}: تدريب n={len(tr)} · اختبار n={len(te)} · عشوائي اختبار n={len(ct)}")
    if len(tr) < 40 or len(te) < 25:
        print("عدد قليل"); return
    res_ = sorted(((pnl(tr, k).mean(), pnl(te, k).mean(), CFG[k], k) for k in range(len(CFG))), reverse=True)
    print(f"{'وقف':>4s} {'متحرك':>6s} {'متوسط تدريب':>12s} {'متوسط اختبار':>13s}")
    for a, b, c, k in res_[:5]:
        print(f"{c[0]:3d}% {c[1]:5d}% {a:+11.2f}% {b:+12.2f}%")
    base = CFG.index((4, 3))
    print(f"المرجع (وقف 4% متحرك 3% كما في برنامجك): تدريب {pnl(tr, base).mean():+.2f}% · اختبار {pnl(te, base).mean():+.2f}%")
    tes = np.array([r[1] for r in res_]); trs = np.array([r[0] for r in res_])
    print(f"كل التركيبات على الاختبار: وسيط {np.median(tes):+.2f}% · موجب منها {np.mean(tes>0)*100:.0f}% · أفضلها {tes.max():+.2f}% · ارتباط التدريب بالاختبار {np.corrcoef(trs, tes)[0,1]:+.2f}")
    a, b, c, k = res_[0]
    p = pnl(te, k); lo, hi = boot(p, te)
    pc = pnl(ct, k)
    top5 = {s for s, _ in Counter(r[0] for r in te).most_common(5)}
    keep = np.array([r[0] not in top5 for r in te])
    print(f"المختارة بالتدريب: وقف {c[0]}% · متحرك {c[1]}%")
    print(f"  على الاختبار: n={len(p)} · فوز {np.mean(p>0)*100:.0f}% · متوسط {p.mean():+.2f}% (CI {lo:+.2f}..{hi:+.2f}) · وسيط {np.median(p):+.2f}% · عشوائي بنفس الخروج {pc.mean():+.2f}%")
    print(f"  بدون أفضل 5 صفقات {np.sort(p)[:-5].mean():+.2f}% · بدون أكثر 5 عملات {p[keep].mean():+.2f}% · أفضل صفقة {p.max():+.1f}% · أسوأ {p.min():+.1f}%")
    for sl in (0.1, 0.3, 0.5):
        print(f"  انزلاق {sl}%: متوسط {pnl(te, k, sl).mean():+.2f}%")
    mo = {}
    for r, v in zip(te, p):
        mo.setdefault(datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m"), []).append(v)
    print("  حسب الشهر: " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))


analyse(TS_, "كل الإشارات (بلا فلتر ذكاء)")
analyse([r for r, f in zip(TS_, mlpass) if f], "الإشارات التي تمر من فلتر الذكاء")
