"""Verify the SMC simulation sheet (42 order blocks drawn on TradingView in July 2026, smc_sim_trades.json) on MEXC 5m candles.
(A) re-check the 28 triggered trades: from the activation time, which comes first, stop or first target (stop first if the same candle)? compare with the sheet's result and exit time.
(B) market-entry variant: entry at the first 5m open at/after the drawing time (+0.1% adverse slippage), stop and first target as drawn, fees 0.16% + 0.1% slippage on exit, hold up to 60 days (4H/daily) or 14 days (15m/1H). Trades whose price is already beyond the target or the stop at drawing time are skipped."""
import json
import time
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
D = json.load(open("smc_sim_trades.json"))
rng = np.random.default_rng(3)


def get5(coin, a, b):
    for kind in ("f", "s"):
        out = {k: [] for k in ("time", "open", "high", "low", "close")}
        x = a
        while x < b:
            e = min(x + 300 * 1000, b)
            d = None
            for r in range(3):
                try:
                    if kind == "f":
                        d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{coin}_USDT?interval=Min5&start={x}&end={e}")["data"]
                    else:
                        d = S.get(f"https://api.mexc.com/api/v3/klines?symbol={coin}USDT&interval=5m&startTime={x*1000}&endTime={e*1000}&limit=1000")
                    break
                except Exception:
                    time.sleep(1 + r)
            if kind == "f" and d and d.get("time"):
                for k in out:
                    out[k] += d[k]
            elif kind == "s":
                for z in d or []:
                    out["time"].append(int(z[0]) // 1000); out["open"].append(float(z[1])); out["high"].append(float(z[2])); out["low"].append(float(z[3])); out["close"].append(float(z[4]))
            x = e
        if len(out["time"]) > 300:
            seen, keep = set(), []
            for i, t in enumerate(out["time"]):
                if t not in seen:
                    seen.add(t); keep.append(i)
            return {k: np.array([out[k][i] for i in keep], float) for k in out}, kind
    return None, None


def first_hit(m, j0, long_, stop, tp, end_t):
    H, L, T = m["high"], m["low"], m["time"]
    for j in range(j0, len(T)):
        if T[j] > end_t:
            return None, j - 1
        if (long_ and L[j] <= stop) or ((not long_) and H[j] >= stop):
            return "stop", j
        if (long_ and H[j] >= tp) or ((not long_) and L[j] <= tp):
            return "tp", j
    return None, len(T) - 1


A, B = [], []
for r in D:
    if r["stop"] is None or r["tp1"] is None or r["drawn"] is None:
        continue
    long_ = r["side"] == "LONG"
    horizon = 60 if r["cls"] == "4س ويومي" else 14
    m, kind = get5(r["coin"], r["drawn"] - 3600, min(now, r["drawn"] + (horizon + 40) * 86400))
    if m is None:
        continue
    # (A) re-check triggered
    if r["res"] in ("هدف", "وقف") and r["act"]:
        ja = int(np.searchsorted(m["time"], r["act"]))
        hit, j = first_hit(m, ja, long_, r["stop"], r["tp1"], r["act"] + (horizon + 30) * 86400)
        mine = {"stop": "وقف", "tp": "هدف"}.get(hit)
        A.append((r["coin"], r["res"], mine, int(m["time"][j]) if hit else None, r["exit"]))
    # (B) market entry
    j0 = int(np.searchsorted(m["time"], r["drawn"]))
    if j0 >= len(m["time"]) - 3:
        continue
    e = m["open"][j0] * (1 + (0.001 if long_ else -0.001))
    if (long_ and (e >= r["tp1"] or e <= r["stop"])) or ((not long_) and (e <= r["tp1"] or e >= r["stop"])):
        B.append({**r, "skip": True}); continue
    end_t = r["drawn"] + horizon * 86400
    hit, j = first_hit(m, j0, long_, r["stop"], r["tp1"], end_t)
    sg = 1 if long_ else -1
    if hit == "stop":
        px = r["stop"]
    elif hit == "tp":
        px = r["tp1"]
    else:
        px = m["close"][j]
    gross = sg * (px / e - 1) * 100
    risk = abs(e - r["stop"]) / e * 100
    net = gross - 0.16 - 0.1
    B.append({**r, "skip": False, "hit": hit, "net": net, "Rm": net / risk, "kind": kind})
print("== (A) التحقق من 28 صفقة منفّذة في الملف")
agree = sum(1 for _, a, b, _, _ in A if a == b)
print(f"  نتيجتي (وقف/هدف أولاً) تطابق الملف في {agree} من {len(A)}")
for c, a, b, t, ex in A:
    if a != b:
        print(f"  اختلاف: {c}: الملف {a} · أنا {b}")
tm = [(abs(t - ex) / 3600) for _, a, b, t, ex in A if a == b and t and ex]
print(f"  فرق وقت الخروج: وسيط {np.median(tm):.1f} ساعة · أقصى {max(tm):.1f}" if tm else "")
done = [b for b in B if not b["skip"]]
print(f"\n== (B) دخول بسعر السوق لحظة الرسم (بدل الأمر المعلّق): رُسمت {len(B)} · تجاوزها السعر وقت الرسم {sum(1 for b in B if b['skip'])} · قيست {len(done)}")


def rep(rows, title):
    if len(rows) < 3:
        print(f"  {title}: n={len(rows)}"); return
    net = np.array([x["net"] for x in rows]); w = net > 0
    bs = [rng.choice(net, len(net)).mean() for _ in range(3000)]
    print(f"  {title}: n={len(net)} · فوز {w.mean()*100:.0f}% · متوسط {net.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(net):+.2f}% · مجموع {net.sum():+.0f}% · بدون أفضل 3: {np.sort(net)[:-3].mean() if len(net)>6 else float('nan'):+.2f}% · لم تُحسم {sum(1 for x in rows if x['hit'] is None)}")


rep(done, "الكل")
rep([x for x in done if x["cls"] == "4س ويومي"], "فئة 4س ويومي")
rep([x for x in done if x["cls"] != "4س ويومي"], "فئة 15د وساعة")
rep([x for x in done if x["side"] == "LONG"], "LONG")
rep([x for x in done if x["side"] == "SHORT"], "SHORT")
rep([x for x in done if x["side"] == "LONG" and x["cls"] == "4س ويومي"], "LONG + 4س ويومي")
print("\nالتفاصيل (دخول سوق):")
for x in sorted(done, key=lambda x: -x["net"]):
    print(f"  {x['coin']:12s} {x['side']:5s} {x['frame']:18s} {x['hit'] or 'مفتوحة':6s} صافي {x['net']:+6.1f}% R {x['Rm']:+5.1f}")
