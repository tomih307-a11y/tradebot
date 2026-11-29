"""Verify the SAMA-MOMENTUM live paper record (sama_live_log.json parsed from the Telegram bot export: 94 LONG triggers Aug 26 - Oct 26 2026 and 78 logged closes).
Replays every trigger on MEXC 5m candles with the program's own exit (stop 4%, trail 3% after +4%, floor = entry), in two ways:
 (A) paper replica: entry = logged entry price, path starts at the 4H close (as the program tracks);
 (B) realistic: entry = open of the first 5m candle at/after the message time (+slippage), same exit, fees 0.2% + slippage on exit.
Compares with the logged pnl, splits by liquidity flag, concentration (top winners), month, and prints the best/worst trades with their replication."""
import json
import time
from datetime import datetime, timezone
import numpy as np
import scanner as S

now = int(time.time())
LOG = json.load(open("sama_live_log.json"))
TR, CL = LOG["triggers"], LOG["closes"]
rng = np.random.default_rng(55)
CAP = 25 * 86400


def fetch(sym, a, b):
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    fut = True
    for kind in ("f", "s"):
        out = {k: [] for k in out}
        x = a
        while x < b:
            e = min(x + 300 * 1000, b)
            d = None
            for r in range(3):
                try:
                    if kind == "f":
                        d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}_USDT?interval=Min5&start={x}&end={e}")["data"]
                    else:
                        d = S.get(f"https://api.mexc.com/api/v3/klines?symbol={sym}USDT&interval=5m&startTime={x*1000}&endTime={e*1000}&limit=1000")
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
        if len(out["time"]) > 200:
            seen, keep = set(), []
            for i, t in enumerate(out["time"]):
                if t not in seen:
                    seen.add(t); keep.append(i)
            return {k: np.array([out[k][i] for i in keep], float) for k in out}, ("عقود" if kind == "f" else "سبوت")
    return None, None


def trail(m, j0, e):
    """returns gross pct, closed?, exit time"""
    T, H, L, C = m["time"], m["high"], m["low"], m["close"]
    sl, peak, act = e * 0.96, e, False
    for j in range(j0, len(T)):
        if T[j] - T[j0] > CAP:
            break
        if L[j] <= sl:
            return (sl / e - 1) * 100, True, int(T[j])
        if H[j] > peak:
            peak = H[j]
        if not act and (peak - e) / e * 100 >= 4.0:
            act = True
        if act:
            sl = max(sl, peak * 0.97, e)
    return (C[-1] / e - 1) * 100, False, int(T[-1])


rows = []
for t in TR:
    start = t["ts"] // 14400 * 14400
    m, src = fetch(t["sym"], start - 300, min(now, start + CAP))
    if m is None:
        rows.append({**t, "ok": False}); continue
    j4 = int(np.searchsorted(m["time"], start))
    j5 = int(np.searchsorted(m["time"], t["ts"]))
    if j4 >= len(m["time"]) - 3 or j5 >= len(m["time"]) - 3:
        rows.append({**t, "ok": False}); continue
    gA, clA, _ = trail(m, j4, t["entry"])
    eB = m["open"][j5]
    gB, clB, _ = trail(m, j5, eB)
    logged = [c["pnl"] for c in CL if c["sym"] == t["sym"] and c["ts"] >= t["ts"]]
    rows.append({**t, "ok": True, "src": src, "gA": gA, "gB": gB, "closedA": clA, "closedB": clB, "gap_entry": (eB / t["entry"] - 1) * 100,
                 "logged": min(logged, key=lambda v: 0) if False else (logged[0] if logged else None)})
ok = [r for r in rows if r["ok"]]
print(f"إشارات لونغ مسجلة {len(TR)} · قابلة للمحاكاة {len(ok)} · إغلاقات مسجلة {len(CL)}")
gaps = np.array([r["gap_entry"] for r in ok])
print(f"فرق سعر الدخول الواقعي (أول شمعة 5د بعد وقت الرسالة) عن السعر المسجل: متوسط {gaps.mean():+.2f}% · وسيط {np.median(gaps):+.2f}% · أسوأ 10% {np.percentile(gaps, 90):+.2f}%")


def stats(arr, title):
    a = np.array(arr)
    bs = [rng.choice(a, len(a)).mean() for _ in range(2000)]
    print(f"  {title}: n={len(a)} · رابحة {np.mean(a>0)*100:.0f}% · متوسط {a.mean():+.2f}% (CI {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}) · وسيط {np.median(a):+.2f}% · مجموع {a.sum():+.0f}% · بدون أفضل 5: {np.sort(a)[:-5].mean():+.2f}% · بدون أفضل 10: {np.sort(a)[:-10].mean():+.2f}%")


print("\n== (A) إعادة تشغيل ورقية (سعره المسجل وبدء الشمعة 4س) — بلا تكاليف")
stats([r["gA"] for r in ok], "إعادة الورقي")
lg = [r["logged"] for r in ok if r["logged"] is not None]
print(f"  السجل الأصلي لنفس الإشارات التي لها إغلاق مسجل: n={len(lg)} · متوسط {np.mean(lg):+.2f}% · رابحة {np.mean(np.array(lg)>0)*100:.0f}%")
mat = [(r["gA"], r["logged"]) for r in ok if r["logged"] is not None]
close_match = sum(1 for a, b in mat if abs(a - b) < 1.5)
print(f"  تطابق إعادتي مع المسجل (فرق أقل من 1.5 نقطة): {close_match} من {len(mat)}")
for slip in (0.1, 0.3, 0.5):
    print(f"\n== (B) دخول واقعي (أول شمعة بعد الرسالة) · انزلاق {slip}% لكل جهة + رسوم 0.2%")
    stats([r["gB"] - 0.2 - 2 * slip for r in ok], "كل الإشارات")
    stats([r["gB"] - 0.2 - 2 * slip for r in ok if not r["weak_liq"]], "بدون المعلّمة «سيولة ضعيفة»")
    wl = [r["gB"] - 0.2 - 2 * slip for r in ok if r["weak_liq"]]
    if len(wl) > 3:
        stats(wl, "المعلّمة سيولة ضعيفة")
print("\n== حسب الشهر (B، انزلاق 0.3%)")
mo = {}
for r in ok:
    mo.setdefault(datetime.fromtimestamp(r["ts"], timezone.utc).strftime("%Y-%m"), []).append(r["gB"] - 0.2 - 0.6)
for k in sorted(mo):
    v = np.array(mo[k]); print(f"  {k}: n={len(v)} متوسط {v.mean():+.2f}% رابحة {np.mean(v>0)*100:.0f}% بدون أفضل 3 {np.sort(v)[:-3].mean():+.2f}%")
print("\n== أكبر 8 رابحة: (المسجل · إعادتي الورقية · الواقعية) ")
for r in sorted(ok, key=lambda r: -r["gA"])[:8]:
    print(f"  {datetime.fromtimestamp(r['ts'], timezone.utc):%m-%d %H:%M} {r['sym']:8s} دخول مسجل {r['entry']:.6g} · فرق الدخول الواقعي {r['gap_entry']:+.1f}% · ورقي {r['gA']:+.1f}% · واقعي {r['gB']:+.1f}% · مسجل {r['logged'] if r['logged'] is not None else '—'} · {r['src']} · سيولة24س {r['liq_usd'] if r['liq_usd'] else '—'}")
print("\n== أسوأ 3 فروقات دخول (دخول واقعي أبعد من المسجل)")
for r in sorted(ok, key=lambda r: -r["gap_entry"])[:3]:
    print(f"  {r['sym']:8s} فرق {r['gap_entry']:+.1f}% · واقعي {r['gB']:+.1f}%")
