"""[ADX version: ADX replaced by ADX(14): ADX > 20, +DI > -DI, ADX rising]  Build and evaluate the ADX + MACD + StochRSI + SMC (LuxAlgo-style bullish internal order block, 1H) long combination on MEXC futures 15m candles (240 days, ~150 coins).
Components at a closed 15m bar i:
  ADX   : ADX(35,20,10) above its signal line and rising                 (momentum turning/holding up)
  MACD  : MACD(12,26,9) histogram rising                                  (momentum turning up)
  STOCH : StochRSI(14,14,3,3) K crossed above D within the last 3 bars and K < 40  (oversold bounce)
  SMC   : the bar overlaps a bullish 1H internal order block that is still alive (low <= zone high and close >= zone low)
6 variants: ALL4, ADX+MACD+STOCH, MACD+STOCH+SMC, ADX+STOCH+SMC, ADX+MACD+SMC, STOCH+SMC.  Entry = next 15m open (+slippage). Stop S% (1.5/3/5) below entry, target T x S (0.5/1/2), 48h cap, stop first in a candle.
Cooldown 16 bars per coin. Selection on the FIRST 60% of signal times only, then the last 40% is the test. Costs: fees 0.2% + slippage per side (0.1 and 0.3). Control: random 15m bars of the same coins with the same exits."""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import luxalgo_ob as LX
import scanner as S

now = int(time.time())
DAYS = 240
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(77)
SS, TT = (1.5, 3.0, 5.0), (0.5, 1.0, 2.0)
CFG = [(s, t) for s in SS for t in TT]
VARS = {"الأربعة كلها (ADX+ماكد+ستوك+SMC)": (1, 1, 1, 1), "ADX+ماكد+ستوك": (1, 1, 1, 0), "ماكد+ستوك+SMC": (0, 1, 1, 1), "ADX+ستوك+SMC": (1, 0, 1, 1), "ADX+ماكد+SMC": (1, 1, 0, 1), "ستوك+SMC": (0, 0, 1, 1)}
HOLD = 192


def fetch(sym, a, b):
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + 900 * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval=Min15&start={a}&end={e}")["data"]; break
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


def ema(x, a):
    r, v = np.empty(len(x)), None
    for i, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.zeros(len(c)), np.zeros(len(c))
    au[n] = up[1:n + 1].mean(); ad[n] = dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n; ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    return 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))


def adx_calc(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    up = H - np.concatenate([[H[0]], H[:-1]]); dn = np.concatenate([[L[0]], L[:-1]]) - L
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = 1.0 / n
    st, sp, sm = ema(tr, a), ema(pdm, a), ema(mdm, a)
    pdi = 100 * sp / np.where(st == 0, 1e-12, st); mdi = 100 * sm / np.where(st == 0, 1e-12, st)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, 1e-12, pdi + mdi)
    return ema(dx, a), pdi, mdi


def sma(x, n):
    r = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not np.isnan(w).any():
            r[i] = w.mean()
    return r


def resample_1h(m):
    t = (m["time"] // 3600).astype(int)
    keys, idx = np.unique(t, return_index=True)
    O, H, L, C, T = [], [], [], [], []
    for k, i0 in zip(keys, idx):
        sel = np.where(t == k)[0]
        if len(sel) < 4:
            continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(k * 3600)
    return np.array(T), np.array(O), np.array(H), np.array(L), np.array(C)


def exits(m, j0, e):
    H, L, C = m["high"], m["low"], m["close"]
    st = {c: None for c in CFG}
    left = len(CFG)
    last = j0
    for j in range(j0, min(len(H), j0 + HOLD)):
        last = j
        for c in CFG:
            if st[c] is not None:
                continue
            s, t = c
            if L[j] <= e * (1 - s / 100):
                st[c] = -s; left -= 1
            elif H[j] >= e * (1 + s * t / 100):
                st[c] = s * t; left -= 1
        if left == 0:
            break
    mark = (C[last] / e - 1) * 100
    return [st[c] if st[c] is not None else mark for c in CFG]


def work(sym):
    m = fetch(sym, now - DAYS * 86400, now)
    n = len(m["time"])
    if n < 4000:
        return []
    T, O, H, L, C = (m[k] for k in ("time", "open", "high", "low", "close"))
    adx, pdi, mdi = adx_calc(H, L, C)
    e12, e26 = ema(C, 2 / 13), ema(C, 2 / 27); macd = e12 - e26; hist = macd - ema(macd, 2 / 10)
    r = rsi(C, 14)
    raw = np.full(n, np.nan)
    for i in range(27, n):
        w = r[i - 13:i + 1]; raw[i] = (r[i] - w.min()) / ((w.max() - w.min()) or 1e-12) * 100
    K = sma(raw, 3); D = sma(K, 3)
    th, to, thh, tl, tc = resample_1h(m)
    if len(tc) < 400:
        return []
    _, snaps = LX.run(list(to), list(thh), list(tl), list(tc))
    hmap = {int(t): j for j, t in enumerate(th)}
    c_pmo = (adx > 20) & (pdi > mdi) & (np.concatenate([[False], adx[1:] > adx[:-1]]))
    c_macd = np.concatenate([[False], hist[1:] > hist[:-1]])
    crossed = np.zeros(n, bool)
    for i in range(30, n):
        for q in range(3):
            k = i - q
            if K[k - 1] <= D[k - 1] and K[k] > D[k]:
                crossed[i] = True; break
    c_stoch = crossed & (K < 40)
    c_smc = np.zeros(n, bool)
    for i in range(300, n):
        j = hmap.get(int((T[i] + 900) // 3600 * 3600 - 3600))
        if j is None:
            continue
        for ob in snaps[j]:
            if ob["bias"] == 1 and L[i] <= ob["hi"] and C[i] >= ob["lo"]:
                c_smc[i] = True; break
    flags = np.stack([c_pmo, c_macd, c_stoch, c_smc], 1)
    out, last = [], -99
    for i in range(300, n - HOLD - 2):
        if i - last < 16 or not (flags[i, 2] and flags[i, 3]) and not flags[i].sum() >= 3:
            continue
        # keep candidates that satisfy at least one of the 6 variants
        if any(all((not v) or flags[i, k] for k, v in enumerate(vr)) for vr in VARS.values()):
            last = i
            e = O[i + 1]
            out.append((sym, int(T[i + 1]), "T", tuple(bool(x) for x in flags[i]), exits(m, i + 1, e)))
    for _ in range(len(out)):
        i = int(rng.integers(300, n - HOLD - 2))
        out.append((sym, int(T[i + 1]), "C", (False,) * 4, exits(m, i + 1, O[i + 1])))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
TS_ = [r for r in res if r[2] == "T"]; CT = [r for r in res if r[2] == "C"]
print(f"عملات {len(tick)} · لحظات مرشحة {len(TS_)} · عشوائي {len(CT)}")
cut = np.quantile([r[1] for r in TS_], 0.6)
print("الفصل بين التدريب والاختبار:", datetime.fromtimestamp(cut, timezone.utc).strftime("%Y-%m-%d"))


def inv(r, vr):
    return all((not v) or r[3][k] for k, v in enumerate(vr))


def pnl(rows, k, slip):
    return np.array([r[4][k] for r in rows]) - 0.2 - 2 * slip


def boot(p, rows):
    mo = np.array([datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m") for r in rows]); um = np.unique(mo)
    return np.percentile([np.concatenate([p[mo == m] for m in rng.choice(um, len(um))]).mean() for _ in range(1200)], [2.5, 97.5])


SL = 0.1
allres = []
print(f"\n== لكل تركيبة: أفضل إعداد (وقف/هدف) حسب التدريب فقط → أداؤه على الاختبار غير المرئي (انزلاق {SL}%)")
print(f"{'التركيبة':36s} {'n تدريب':>8s} {'n اختبار':>9s} {'وقف':>5s} {'هدف×':>5s} {'فوز اختبار':>10s} {'متوسط اختبار':>13s} {'عشوائي':>8s}")
for name, vr in VARS.items():
    tr = [r for r in TS_ if inv(r, vr) and r[1] < cut]; te = [r for r in TS_ if inv(r, vr) and r[1] >= cut]
    ct = [r for r in CT if r[1] >= cut]
    if len(tr) < 60 or len(te) < 30:
        print(f"{name:36s} {len(tr):8d} {len(te):9d}  عدد قليل"); continue
    best = max(range(len(CFG)), key=lambda k: pnl(tr, k, SL).mean())
    p = pnl(te, best, SL)
    allres.append((pnl(tr, best, SL).mean(), p.mean(), name, vr, best, len(tr), len(te)))
    print(f"{name:36s} {len(tr):8d} {len(te):9d} {CFG[best][0]:4.1f}% {CFG[best][1]:4.1f} {np.mean(p>0)*100:9.0f}% {p.mean():+12.2f}% {pnl(ct, best, SL).mean():+7.2f}%")
print("\n== أعلى نسب نجاح على الاختبار (كل التراكيب والإعدادات، n≥100) ومعها الربح الصافي — نسبة النجاح ليست الربح")
rows = []
for name, vr in VARS.items():
    te = [r for r in TS_ if inv(r, vr) and r[1] >= cut]
    if len(te) < 100:
        continue
    for k in range(len(CFG)):
        p = pnl(te, k, SL); rows.append((np.mean(p > 0) * 100, p.mean(), name, CFG[k], len(te)))
for w, mn, name, c, n in sorted(rows, reverse=True)[:6]:
    print(f"  فوز {w:4.0f}% · متوسط الصفقة {mn:+.2f}% · {name} · وقف {c[0]}% × هدف {c[1]} · n={n}")
if allres:
    allres.sort(reverse=True)
    trm, tem, name, vr, k, ntr, nte = allres[0]
    te = [r for r in TS_ if inv(r, vr) and r[1] >= cut]; ct = [r for r in CT if r[1] >= cut]
    print(f"\n== الأفضل بالتدريب: {name} · وقف {CFG[k][0]}% × هدف {CFG[k][1]} (تدريب {trm:+.2f}%)")
    for sl in (0.1, 0.3, 0.5):
        p = pnl(te, k, sl); lo, hi = boot(p, te)
        print(f"  انزلاق {sl}%: اختبار n={len(p)} · فوز {np.mean(p>0)*100:.0f}% · متوسط {p.mean():+.2f}% (CI {lo:+.2f}..{hi:+.2f}) · عشوائي {pnl(ct, k, sl).mean():+.2f}% · بدون أكثر 5 عملات {p[np.array([r[0] not in {s for s, _ in Counter(x[0] for x in te).most_common(5)} for r in te])].mean():+.2f}%")
    mo = {}
    for r, v in zip(te, pnl(te, k, 0.1)):
        mo.setdefault(datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m"), []).append(v)
    print("  حسب الشهر: " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))
