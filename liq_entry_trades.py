"""Does the agreed 'liquidity entry' condition improve PAST trades?  Condition (same as liquidity_test7): at entry time
 1H frame OK and 4H frame OK (MACD ok or PMO ok) [loose], + 4H PMO rising [pass2], strict green variant [pass].
Trades: (1) channel LONG signals (event_rows.json from channel_eval, realistic costs) (2) SAMA live triggers (4h hold, stop as logged, costs 0.4%).
Also tests a volume version: 15m volume of the last 2h vs 10-day median >= 3x."""
import json, time, statistics as st
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scanner as S

SEC = {"Min15": 900, "Min60": 3600, "Hour4": 14400}
rng = np.random.default_rng(3)


def kl(sym, itv, a, b):
    d = None
    for r in range(3):
        try:
            d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}_USDT?interval={itv}&start={int(a)}&end={int(b)}")["data"]; break
        except Exception:
            time.sleep(1 + r)
    if not d or not d.get("time"):
        return None
    return d


def frame(t, c, period, tc, price):
    series = [c[k] for k in range(len(t)) if t[k] + period <= tc][-700:] + [price]
    if len(series) < 120:
        return None
    p, s = S.pmo(series)
    ml = [a - b for a, b in zip(S.ema(series, 12), S.ema(series, 26))]
    sg = S.ema(ml, 9)
    h = [a - b for a, b in zip(ml, sg)]
    n = len(series) - 1
    macd_ok = h[n] > 0 or h[n] > h[n - 1]
    green = h[n] > 0 or any(ml[k - 1] <= sg[k - 1] and ml[k] > sg[k] for k in range(n - 2, n + 1))
    gap, gp = p[n] - s[n], p[n - 1] - s[n - 1]
    pmo_ok = gap > 0 or (p[n] > p[n - 1] and gap > gp)
    return {"green": green, "ok": macd_ok or pmo_ok, "rise2": p[n] > p[n - 2]}


def feats(sym, ts, price):
    k60 = kl(sym, "Min60", ts - 12 * 86400, ts + 3600)
    k4 = kl(sym, "Hour4", ts - 45 * 86400, ts + 14400)
    k15 = kl(sym, "Min15", ts - 11 * 86400, ts + 900)
    if not k60 or not k4:
        return None
    f1, f4 = frame(k60["time"], k60["close"], 3600, ts, price), frame(k4["time"], k4["close"], 14400, ts, price)
    if not f1 or not f4:
        return None
    vm = None
    if k15:
        T, V = k15["time"], k15["vol"]
        idx = [i for i in range(len(T)) if T[i] + 900 <= ts]
        if len(idx) > 200:
            base = st.median(V[i] for i in idx[:-8]) or 1e-12
            vm = max(V[i] for i in idx[-8:]) / base
    return {"loose": f1["ok"] and f4["ok"] and f4["rise2"], "loose0": f1["ok"] and f4["ok"], "pass": f1["green"] and f4["green"], "pass2": f1["green"] and f4["green"] and f4["rise2"], "vm": vm}


def stats(name, pos):
    pos = np.array(pos, float)
    if len(pos) < 5:
        print(f"  {name:34s} n={len(pos)} (قليل)"); return
    bs = [rng.choice(pos, len(pos)).mean() for _ in range(2000)]
    print(f"  {name:34s} n={len(pos):3d} · رابحة {np.mean(pos>0)*100:3.0f}% · متوسط {pos.mean():+6.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(pos):+6.2f}% · بدون أفضل 3: {np.sort(pos)[:-3].mean():+.2f}%")


def compare(title, rows):
    print(f"\n===== {title}  (قابلة للقياس {len(rows)})")
    for key, lab in (("loose", "سيولة (1س+4س OK + 4س صاعد)"), ("loose0", "سيولة (1س+4س OK)"), ("pass", "سيولة صارمة (أخضر)"), ("pass2", "صارمة + 4س صاعد")):
        a = [r["pos"] for r in rows if r["f"][key]]
        b = [r["pos"] for r in rows if not r["f"][key]]
        print(f" -- {lab}")
        stats("مع الشرط", a); stats("بدون الشرط", b)
    a = [r["pos"] for r in rows if r["f"]["vm"] is not None and r["f"]["vm"] >= 3]
    b = [r["pos"] for r in rows if r["f"]["vm"] is not None and r["f"]["vm"] < 3]
    print(" -- حجم الـ15د ≥3× الوسيط")
    stats("حجم عالٍ", a); stats("حجم عادي", b)
    stats("الكل", [r["pos"] for r in rows])


def channel():
    sig = {s["id"]: s for s in json.load(open("channel_signals.json"))}
    ev = [r for r in json.load(open("event_rows.json")) if r["ok"] and sig[r["id"]]["direction"] == "LONG"]
    def w(r):
        s = sig[r["id"]]
        f = feats(s["coin"] + "", s["ts"], s["entry"])
        return {"pos": r["pos"], "f": f, "ts": s["ts"]} if f else None
    with ThreadPoolExecutor(6) as ex:
        out = [x for x in ex.map(w, ev) if x]
    compare("توصيات القناة (لونق، أهدافها ووقفها كما نُشرت، بتكاليف واقعية)", out)
    mid = sorted(r["ts"] for r in out)[len(out) // 2]
    compare("القناة — النصف الأول زمنياً", [r for r in out if r["ts"] < mid])
    compare("القناة — النصف الثاني زمنياً", [r for r in out if r["ts"] >= mid])


def sama():
    log = json.load(open("sama_live_log.json"))["triggers"]
    def w(t):
        sym = t["sym"]
        k = kl(sym, "Min15", t["ts"] - 11 * 86400, t["ts"] + 4 * 3600 + 900)
        if not k: return None
        T, O, H, L, C = k["time"], k["open"], k["high"], k["low"], k["close"]
        i0 = next((i for i, x in enumerate(T) if x >= t["ts"]), None)
        if i0 is None or i0 + 16 >= len(T): return None
        e = O[i0] * 1.001
        exit_ = C[i0 + 15]
        for j in range(i0, i0 + 16):
            if L[j] <= t["stop"]:
                exit_ = t["stop"]; break
        pos = (exit_ * 0.999 / e - 1) * 100 - 0.2
        f = feats(sym, t["ts"], t["entry"])
        return {"pos": pos, "f": f, "ts": t["ts"]} if f else None
    with ThreadPoolExecutor(6) as ex:
        out = [x for x in ex.map(w, log) if x]
    compare("إشارات SAMA الحية (دخول بعد الإشارة، خروج 4 ساعات أو الوقف، تكاليف 0.4%)", out)


if __name__ == "__main__":
    channel(); sama()
