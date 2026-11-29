"""Independent backtest of the SAMA-MOMENTUM long rules (from sama_momentum_live.py, without its ML filter - the model file was not shared).
Signal on a closed 4H candle: green, close vs previous close >= +8%, volume >= 3x mean of the previous 20 candles (assumed definition of volume_surge), prior range of closes over the 20 candles before >= 15%,
daily close (last completed day) above daily EMA20. Entry = open of the next 15m candle (+slippage). Exit: initial stop 4%; once peak >= +4% trail 3% below peak (never below entry); no target; 10-day cap.
Gross returns are stored and costs applied after: fees 0.2% + slippage per side (0.1 / 0.3 / 0.5). Controls: random 4H closes of the same coins with the same exit logic. 15m exit path (stop checked first inside each candle).
Ablation: vol>=3 only / +prior range / +daily EMA (full)."""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
DAYS = 400
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(21)
HORIZON = 10 * 86400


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
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    r[:n - 1] = np.nan
    return r


def exit_gross(m, i0, e):
    """gross % (no costs) of the trailing-stop exit from candle i0 at entry price e"""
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
    ema20 = ema(dd["close"], 20)
    dclose_t = dd["time"] + 86400
    n = len(T)
    cand = []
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
        jd = np.searchsorted(dclose_t, T[i] + 14400, side="right") - 1
        dok = bool(jd >= 0 and not np.isnan(ema20[jd]) and C[i] > ema20[jd])
        cand.append((i, mv, vs, prior, dok))
    ctl = [int(rng.integers(45, n - 1)) for _ in range(2 * len(cand))]
    out = []
    pts = [(i, "T", mv, vs, prior, dok) for i, mv, vs, prior, dok in cand] + [(i, "C", 0, 0, 0, False) for i in ctl]
    if not pts:
        return []
    t_min = min(T[i] for i, *_ in pts) + 14400
    m15 = fetch(sym, "Min15", int(t_min) - 900, now, 900)
    if len(m15["time"]) < 500:
        return []
    for i, kind, mv, vs, prior, dok in pts:
        t0 = T[i] + 14400
        j0 = int(np.searchsorted(m15["time"], t0))
        if j0 >= len(m15["time"]) - 2 or m15["time"][j0] - t0 > 3600:
            continue
        e = m15["open"][j0]
        out.append((sym, int(t0), kind, mv, vs, prior, dok, exit_gross(m15, j0, e)))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE]
tick = tick[:420]
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
T = [r for r in res if r[2] == "T"]
C = [r for r in res if r[2] == "C"]
print(f"عملات {len(tick)} · إشارات (حجم≥3×، حركة≥8%) {len(T)} · عشوائي {len(C)}")


def net(g, slip):
    return g - 0.2 - 2 * slip


def stats(rows, slip, title, ctrl=None):
    if len(rows) < 15:
        print(f"  {title}: n={len(rows)} قليل"); return
    g = np.array([r[7] for r in rows]); p = net(g, slip)
    ts = np.array([r[1] for r in rows]); mo = np.array([datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m") for t in ts]); um = np.unique(mo)
    bs = [np.concatenate([p[mo == m] for m in rng.choice(um, len(um))]).mean() for _ in range(1500)]
    h = ts < np.median(ts)
    top10 = np.sort(p)[:-10].mean() if len(p) > 25 else np.nan
    syms = [r[0] for r in rows]
    from collections import Counter
    top5 = {s for s, _ in Counter(syms).most_common(5)}
    keep = np.array([s not in top5 for s in syms])
    print(f"  {title}: n={len(p)} · فوز {np.mean(p>0)*100:.0f}% · متوسط {p.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(p):+.2f}% · نصف1 {p[h].mean():+.2f}% · نصف2 {p[~h].mean():+.2f}% · بدون أفضل 10 صفقات {top10:+.2f}% · بدون أكثر 5 عملات {p[keep].mean():+.2f}%" +
          (f" · عشوائي {np.mean(net(np.array([r[7] for r in ctrl]), slip)):+.2f}%" if ctrl else ""))


for slip in (0.1, 0.3, 0.5):
    print(f"\n== انزلاق {slip}% لكل جهة + رسوم 0.2%")
    stats(T, slip, "حجم≥3× وحركة≥8% فقط", C)
    stats([r for r in T if r[5] >= 15], slip, "+ مدى سابق ≥15%", C)
    stats([r for r in T if r[5] >= 15 and r[6]], slip, "+ إغلاق فوق EMA20 اليومي (الكامل بلا فلتر ذكاء)", C)
full = [r for r in T if r[5] >= 15 and r[6]]
print("\nالإشارات الكاملة حسب الشهر (انزلاق 0.1%):")
mm = {}
for r in full:
    mm.setdefault(datetime.fromtimestamp(r[1], timezone.utc).strftime("%Y-%m"), []).append(net(r[7], 0.1))
for k in sorted(mm):
    print(f"  {k}: n={len(mm[k]):3d} متوسط {np.mean(mm[k]):+.2f}% فوز {np.mean(np.array(mm[k])>0)*100:.0f}%")
