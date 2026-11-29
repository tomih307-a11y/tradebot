"""Full evaluation of the channel's signals (channel_signals.json, parsed from the Telegram export). Each signal: market entry at the first candle at/after the exact post time (+0.1% slippage each side, 0.2% fees),
stop and TPs exactly as posted, 7-day horizon, stop checked before TP in the same candle (conservative), best available candle resolution (futures first, spot fallback; 1m/5m/15m/60m).
Position = equal tranches on the posted TPs; remaining tranches exit at the stop or at the 7-day mark. Era split at the channel sale (14 Oct 2026 19:27 UTC)."""
import json
import statistics as st
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
SALE = int(datetime(2026, 10, 14, 19, 27, tzinfo=timezone.utc).timestamp())
SIG = json.load(open("channel_signals.json"))
SLIP, FEE = 0.1, 0.2
RES = [("Min1", "1m", 60), ("Min5", "5m", 300), ("Min15", "15m", 900), ("Min60", "60m", 3600)]
rng = np.random.default_rng(5)


def fut(sym, itv, a, b, step):
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}_USDT?interval={itv}&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            for k in out:
                out[k] += d[k]
        a = e
    return out


def spot(sym, itv, a, b, step):
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://api.mexc.com/api/v3/klines?symbol={sym}USDT&interval={itv}&startTime={a*1000}&endTime={e*1000}&limit=1000"); break
            except Exception:
                time.sleep(1 + r)
        for x in d or []:
            out["time"].append(int(x[0]) // 1000); out["open"].append(float(x[1])); out["high"].append(float(x[2])); out["low"].append(float(x[3])); out["close"].append(float(x[4]))
        a = e
    return out


def candles(s):
    a, b = s["ts"] - 3600, min(now, s["ts"] + 7 * 86400)
    for fi, fn in (("عقود", fut), ("سبوت", spot)):
        for itv_f, itv_s, step in RES:
            m = fn(s["coin"], itv_f if fn is fut else itv_s, a, b, step)
            n = len(m["time"])
            if n >= 0.7 * (b - a) / step:
                seen, keep = set(), []
                for i, t in enumerate(m["time"]):
                    if t not in seen:
                        seen.add(t); keep.append(i)
                return {k: np.array([m[k][i] for i in keep], float) for k in m}, fi, step
    return None, None, None


def evaluate(s):
    m, src, step = candles(s)
    if m is None:
        return {"id": s["id"], "ok": False}
    T, O, H, L, C = (m[k] for k in ("time", "open", "high", "low", "close"))
    i0 = int(np.searchsorted(T, s["ts"]))
    if i0 >= len(T) - 2:
        return {"id": s["id"], "ok": False}
    long_ = s["direction"] == "LONG"
    sg = 1 if long_ else -1
    e = O[i0] * (1 + sg * SLIP / 100)
    tps, stop = s["tps"], s["stop"]
    late = (long_ and e >= tps[0]) or ((not long_) and e <= tps[0])
    inval = (long_ and e <= stop) or ((not long_) and e >= stop)
    pct = lambda px: sg * (px / e - 1) * 100
    nxt, stopped, st_t, hit_t = 0, False, None, []
    exits = [None] * len(tps)
    for k in range(i0, len(T)):
        if (long_ and L[k] <= stop) or ((not long_) and H[k] >= stop):
            stopped, st_t = True, int(T[k])
            for n in range(nxt, len(tps)):
                exits[n] = pct(stop) - SLIP
            break
        while nxt < len(tps) and ((long_ and H[k] >= tps[nxt]) or ((not long_) and L[k] <= tps[nxt])):
            exits[nxt] = pct(tps[nxt]) - SLIP; hit_t.append(int(T[k])); nxt += 1
    if not stopped:
        for n in range(nxt, len(tps)):
            exits[n] = pct(C[-1]) - SLIP
    pos = float(np.mean(exits)) - FEE
    first_tp_t = hit_t[0] if hit_t else None
    return {"id": s["id"], "ok": True, "src": src, "step": step, "late": bool(late), "inval": bool(inval), "k": nxt, "n": len(tps), "stopped": stopped, "stop_t": st_t,
            "stop_before_tp1": bool(stopped and (first_tp_t is None or st_t < first_tp_t)), "pos": pos, "mins_to_tp1": (first_tp_t - s["ts"]) / 60 if first_tp_t else None,
            "dev_stated": (e / s["entry"] - 1) * 100}


with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(evaluate, SIG))
json.dump(res, open("event_rows.json", "w"))
by = {s["id"]: s for s in SIG}
R = [(by[r["id"]], r) for r in res if r["ok"]]
print(f"توصيات {len(SIG)} · قابلة للقياس {len(R)} · دقة: " + ", ".join(f"{k} {v}" for k, v in sorted({f'{r['src']} {r['step']//60}د': 0 for _, r in R}.items())))
cnt = {}
for _, r in R:
    k = f"{r['src']} {r['step']//60}د"; cnt[k] = cnt.get(k, 0) + 1
print("   ", cnt)


def report(rows, title):
    n = len(rows)
    if n < 5:
        print(f"\n== {title}: عدد قليل ({n})"); return
    rr = [r for _, r in rows]
    pos = np.array([r["pos"] for r in rr])
    mo = np.array([datetime.fromtimestamp(s["ts"], timezone.utc).strftime("%Y-%m") for s, _ in rows])
    um = np.unique(mo)
    bs = [np.concatenate([pos[mo == m] for m in rng.choice(um, len(um))]).mean() for _ in range(1000)]
    adm = sum(1 for s, r in rows if r["stop_before_tp1"] and any("stop" in e["kinds"] for e in s["events"]))
    sb = sum(r["stop_before_tp1"] for r in rr)
    print(f"\n== {title} · n={n}")
    print(f"  بلغت هدفاً على الأقل قبل الوقف: {sum(r['k']>=1 for r in rr)/n*100:.0f}% · ≥2 أهداف: {sum(r['k']>=2 for r in rr)/n*100:.0f}% · ≥3: {sum(r['k']>=3 for r in rr)/n*100:.0f}% · كل الأهداف: {sum(r['k']==r['n'] for r in rr)/n*100:.0f}%")
    print(f"  الوقف قبل أي هدف: {sb/n*100:.0f}% ({sb}) · منها أُعلن للقناة: {adm} · لمس الوقف خلال 7 أيام (بعد الهدف أو قبله): {sum(r['stopped'] for r in rr)/n*100:.0f}%")
    print(f"  متوسط المركز (شرائح متساوية، بعد الرسوم والانزلاق): {pos.mean():+.2f}% (CI {np.percentile(bs, 2.5):+.2f}..{np.percentile(bs, 97.5):+.2f}) · وسيط {np.median(pos):+.2f}% · موجب {np.mean(pos>0)*100:.0f}%")
    lt = sum(r["late"] for r in rr)
    ms = [r["mins_to_tp1"] for r in rr if r["mins_to_tp1"] is not None]
    print(f"  السعر لحظة النشر بلغ TP1 أصلاً (متأخر): {lt} · وسيط الدقائق حتى TP1: {np.median(ms):.0f}" if ms else "")


report(R, "كل التوصيات")
report([x for x in R if x[0]["ts"] < SALE], "العهد السابق (قبل البيع 14 أكتوبر 2026)")
report([x for x in R if x[0]["ts"] >= SALE], "العهد الحالي (راكان)")
report([x for x in R if x[0]["ts"] >= SALE and x[0]["direction"] == "LONG"], "الحالي، شراء فقط")
report([x for x in R if x[1]["step"] <= 300], "بشموع 1-5 دقائق فقط (الأدق)")
report([x for x in R if not x[1]["late"]], "بدون المتأخرة (السعر لم يبلغ TP1 لحظة النشر)")
print("\n== حسب الشهر (n · هدف على الأقل · وقف قبل أي هدف · متوسط المركز)")
mm = {}
for s, r in R:
    mm.setdefault(datetime.fromtimestamp(s["ts"], timezone.utc).strftime("%Y-%m"), []).append(r)
for k in sorted(mm):
    v = mm[k]
    print(f"  {k}: {len(v):3d} · {sum(r['k']>=1 for r in v)/len(v)*100:3.0f}% · {sum(r['stop_before_tp1'] for r in v)/len(v)*100:3.0f}% · {np.mean([r['pos'] for r in v]):+.2f}%")
