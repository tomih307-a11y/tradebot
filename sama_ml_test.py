"""SAMA-MOMENTUM long rules WITH the user's ML filter (sama_momentum_ml_model.joblib: LogisticRegression on 9 features + StandardScaler + threshold).
Same signals/exits as sama_backtest.py (4H green candle >= +8%, volume >= 3x, prior range >= 15%, daily close > EMA20; entry next 15m open; stop 4% then trail 3% after +4%; 10-day cap).
Features recomputed from the live code (4H candles up to the signal): move_pct, vs, rsi14, ema_dist, against_wick, rng_ratio, prior_rng_pct, stoch_k, pmo_gap_ratio (PMO 4,20,10).
Caveat printed: the model was trained on his data (window unknown) so results before ~1 Oct 2026 may be in-sample; Oct-Nov 2026 is the closest to out-of-sample."""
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


def exit_gross(m, i0, e):
    H, L, C, T = m["high"], m["low"], m["close"], m["time"]
    sl, peak, trail = e * 0.96, e, False
    end = T[i0] + HORIZON
    for j in range(i0, len(T)):
        if T[j] > end:
            return (C[j - 1] / e - 1) * 100
        if L[j] <= sl:
            return (sl / e - 1) * 100
        if H[j] > peak:
            peak = H[j]
        if not trail and (peak - e) / e * 100 >= 4.0:
            trail = True
        if trail:
            sl = max(sl, peak * 0.97, e)
    return (C[-1] / e - 1) * 100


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
    if not pts:
        return []
    m15 = fetch(sym, "Min15", int(T[pts[0][0]] + 14400) - 900, now, 900)
    if len(m15["time"]) < 500:
        return []
    out = []
    for i, vec in pts:
        t0 = T[i] + 14400
        j0 = int(np.searchsorted(m15["time"], t0))
        if j0 >= len(m15["time"]) - 2 or m15["time"][j0] - t0 > 3600:
            continue
        out.append((sym, int(t0), vec, exit_gross(m15, j0, m15["open"][j0])))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:420]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
ok = [r for r in res if all(np.isfinite(r[2]))]
X = np.array([r[2] for r in ok])
p = B["model"].predict_proba(B["scaler"].transform(X))[:, 1]
print(f"عملات {len(tick)} · إشارات كاملة القواعد {len(res)} · صالحة الخصائص {len(ok)} · عتبة النموذج {TH:.4f}")
print("فحص صحة الخصائص: متوسط خاصيتي مقابل متوسط تدريبه (scaler.mean_)")
for k, f in enumerate(FEATS):
    print(f"  {f:15s} متوسطي {X[:, k].mean():8.2f} · متوسط تدريبه {B['scaler'].mean_[k]:8.2f} · الانحراف المعياري عندي {X[:, k].std():7.2f} · عنده {B['scaler'].scale_[k]:7.2f}")
sel = p >= TH
print(f"نسبة ما يمرّ من الفلتر: {sel.mean()*100:.0f}% ({sel.sum()} إشارة)")
g = np.array([r[3] for r in ok]); ts = np.array([r[1] for r in ok]); syms = np.array([r[0] for r in ok])
OCT = int(datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp())


def net(x, slip):
    return x - 0.2 - 2 * slip


def rep(mask, title, slip):
    if mask.sum() < 12:
        print(f"  {title}: n={mask.sum()} قليل"); return
    v = net(g[mask], slip); tt = ts[mask]
    mo = np.array([datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m") for t in tt]); um = np.unique(mo)
    bs = [np.concatenate([v[mo == m] for m in rng.choice(um, len(um))]).mean() for _ in range(1500)]
    h = tt < np.median(tt)
    top5 = {s for s, _ in Counter(syms[mask]).most_common(5)}
    keep = np.array([s not in top5 for s in syms[mask]])
    print(f"  {title}: n={len(v)} · فوز {np.mean(v>0)*100:.0f}% · متوسط {v.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(v):+.2f}% · نصف1 {v[h].mean():+.2f}% · نصف2 {v[~h].mean():+.2f}% · بدون أفضل 10: {np.sort(v)[:-10].mean() if len(v)>25 else float('nan'):+.2f}% · بدون أكثر 5 عملات {v[keep].mean():+.2f}%")


for slip in (0.1, 0.3):
    print(f"\n== انزلاق {slip}% لكل جهة + رسوم 0.2%")
    rep(np.ones(len(g), bool), "كل الإشارات (بلا فلتر ذكاء)", slip)
    rep(sel, "تمر من فلتر الذكاء", slip)
    rep(~sel, "ترفضها فلتر الذكاء", slip)
    rep(sel & (ts >= OCT), "تمر من الفلتر، من 1 أكتوبر 2026 (الأقرب لخارج العينة)", slip)
    rep(~sel & (ts >= OCT), "يرفضها الفلتر، من 1 أكتوبر 2026", slip)
    rep(sel & (ts < OCT), "تمر من الفلتر، قبل 1 أكتوبر", slip)
mo = {}
for r, s_, v in zip(ok, sel, net(g, 0.1)):
    if s_:
        mo.setdefault(datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m"), []).append(v)
print("\nالتي تمر من الفلتر حسب الشهر (انزلاق 0.1%): " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))
