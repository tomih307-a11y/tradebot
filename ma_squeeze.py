"""Test of the user's 'circle' entry: moving-average squeeze then breakout, on 2H candles (resampled from 1H), MEXC futures, ~540 days, 150 coins.
Squeeze: spread = (max-min of SMA 5/10/20/30/60)/close <= S% on at least 10 of the last 20 bars (S in 2, 3, 5).
Entry signal: first close above ALL five averages after the squeeze, with MA5 > MA10. Entry = next open (+0.1% slippage).
Stop = lowest low of the last 10 bars (the dip in the circle), skipped if the stop is more than 15% away. Exit = first 2H close below MA10 (market, -0.1% slippage) or the stop (stop first), 120-bar cap.
Net = gross - fees 0.16% - exit slippage. Selection of S on the first 60% of signal times, test on the last 40%. Controls: random bars (all) and random bars in an up-trend (close > MA10 > MA20) with the same exit rule."""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import scanner as S

now = int(time.time())
DAYS = 540
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
rng = np.random.default_rng(2026)
SQ = (2.0, 3.0, 5.0)
PER = (5, 10, 20, 30, 60)
COST = 0.16 + 0.1
u3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%m-%d %H:%M")


def fetch(sym, itv, days, step):
    a, b = now - days * 86400, now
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


def resample(m, hours=2):
    t = (m["time"] // (hours * 3600)).astype(int)
    keys, idx = np.unique(t, return_index=True)
    O, H, L, C, T = [], [], [], [], []
    for k in keys:
        sel = np.where(t == k)[0]
        if len(sel) < hours:
            continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600))
    return {"time": np.array(T), "open": np.array(O), "high": np.array(H), "low": np.array(L), "close": np.array(C)}


def sma_fast(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def exit_trade(m, M10, i, e, stop):
    H, L, C = m["high"], m["low"], m["close"]
    end = min(len(C) - 1, i + 1 + 120)
    for j in range(i + 1, end + 1):
        if L[j] <= stop:
            return (stop / e - 1) * 100, j
        if C[j] < M10[j]:
            return (C[j] / e - 1) * 100, j
    return (C[end] / e - 1) * 100, end


def work(sym):
    h1 = fetch(sym, "Min60", DAYS, 3600)
    m = resample(h1, 2)
    n = len(m["time"])
    if n < 300:
        return []
    O, H, L, C = m["open"], m["high"], m["low"], m["close"]
    M = {p: sma_fast(C, p) for p in PER}
    spread = (np.maximum.reduce([M[p] for p in PER]) - np.minimum.reduce([M[p] for p in PER])) / C * 100
    top = np.maximum.reduce([M[p] for p in PER])
    out = []
    last = {s: -99 for s in SQ}
    for i in range(80, n - 2):
        if not (C[i] > top[i] and C[i - 1] <= top[i - 1] and M[5][i] > M[10][i]):
            continue
        stop = L[i - 9:i + 1].min() * 0.997
        e = O[i + 1] * 1.001
        if e <= stop or (e - stop) / e > 0.15:
            continue
        for s in SQ:
            if (spread[i - 20:i] <= s).sum() >= 10 and i - last[s] >= 30:
                last[s] = i
                g, j = exit_trade(m, M["10"] if False else M[10], i, e, stop)
                out.append((sym, s, int(m["time"][i + 1]), g - COST, "T", j - i))
    # controls
    for _ in range(40):
        i = int(rng.integers(80, n - 130))
        e = O[i + 1] * 1.001
        stop = L[i - 9:i + 1].min() * 0.997
        if e <= stop or (e - stop) / e > 0.15:
            continue
        g, j = exit_trade(m, M[10], i, e, stop)
        out.append((sym, 0, int(m["time"][i + 1]), g - COST, "C_all", j - i))
        if C[i] > M[10][i] > M[20][i]:
            out.append((sym, 0, int(m["time"][i + 1]), g - COST, "C_up", j - i))
    return out


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tick = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE]
tick = tick[:150]
if "EVAA_USDT" not in tick and "EVAA_USDT" in detail:
    tick.append("EVAA_USDT")
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(work, tick) for r in part]
T = [r for r in res if r[4] == "T"]; CA = [r for r in res if r[4] == "C_all"]; CU = [r for r in res if r[4] == "C_up"]
print(f"عملات {len(tick)} · إشارات اختراق بعد الانضغاط: " + " · ".join(f"S={s}%: {sum(1 for r in T if r[1]==s)}" for s in SQ) + f" · عشوائي {len(CA)} · عشوائي في اتجاه صاعد {len(CU)}")
bt = fetch("BTC_USDT", "Day1", 600, 86400)
c = bt["close"]; a = 2 / 21; e20 = np.empty(len(c)); v = None
for i, x in enumerate(c):
    v = x if v is None else a * x + (1 - a) * v; e20[i] = v
bct = bt["time"] + 86400
def up(t):
    j = np.searchsorted(bct, t, side="right") - 1
    return bool(j >= 20 and c[j] > e20[j])


def summ(rows, title):
    v = np.array([r[3] for r in rows])
    if len(v) < 8:
        print(f"  {title}: n={len(v)} قليل"); return
    bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    print(f"  {title}: n={len(v)} · فوز {np.mean(v>0)*100:.0f}% · متوسط {v.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(v):+.2f}% · بدون أفضل 3 {np.sort(v)[:-3].mean() if len(v)>12 else float('nan'):+.2f}% · متوسط مدة الصفقة {np.mean([r[5] for r in rows])*2:.0f} ساعة")


cut = np.quantile([r[2] for r in T], 0.6)
print(f"\nالفصل بين التدريب والاختبار: {datetime.fromtimestamp(cut, timezone.utc):%Y-%m-%d}")
best = None
for s in SQ:
    tr = [r for r in T if r[1] == s and r[2] < cut]; te = [r for r in T if r[1] == s and r[2] >= cut]
    if len(tr) < 30:
        continue
    mtr = np.mean([r[3] for r in tr])
    print(f"انضغاط ≤{s}%: تدريب n={len(tr)} {mtr:+.2f}% → اختبار n={len(te)} {np.mean([r[3] for r in te]) if te else float('nan'):+.2f}%")
    if best is None or mtr > best[0]:
        best = (mtr, s)
s = best[1]
te = [r for r in T if r[1] == s and r[2] >= cut]
print(f"\n== المختار بالتدريب: انضغاط ≤{s}% — على الاختبار غير المرئي")
summ(te, "الإشارات")
summ([r for r in CA if r[2] >= cut], "عشوائي (كل الشموع)")
summ([r for r in CU if r[2] >= cut], "عشوائي في اتجاه صاعد (إغلاق>MA10>MA20)")
allS = [r for r in T if r[1] == s]
print("\n== كل الفترة، حسب اتجاه البيتكوين")
summ([r for r in allS if up(r[2])], "البيتكوين صاعد")
summ([r for r in allS if not up(r[2])], "البيتكوين هابط")
mo = {}
for r in te:
    mo.setdefault(datetime.fromtimestamp(r[2], timezone.utc).strftime("%Y-%m"), []).append(r[3])
print("  حسب الشهر (اختبار): " + " · ".join(f"{m}: n={len(v)} {np.mean(v):+.2f}%" for m, v in sorted(mo.items())))
print("\n== إشارات EVAA (انضغاط ≤%d%%):" % s)
for r in sorted([r for r in T if r[0] == "EVAA_USDT" and r[1] == s], key=lambda x: x[2]):
    print(f"  {u3(r[2])} (UTC+3) · نتيجة صافية {r[3]:+.1f}% · مدة {r[5]*2} ساعة")
