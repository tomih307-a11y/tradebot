"""Study of EVAA_USDT from the start of the rise: (1) big daily legs, (2) 2H moving-average squeezes (SMA 5/10/20/30/60, spread <= 3% on >=10 of 20 bars) and what followed each breakout,
(3) the latest episode (the user's circle): timeline, MA behaviour on the way up, pullbacks, results of exits by MA5/MA10/MA20, (4) the current state since the peak."""
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import scanner as S

SYM = "EVAA_USDT"
now = int(time.time())
u3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%m-%d %H:%M")
d3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%d")


def fetch(itv, days, step):
    a, b = now - days * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{SYM}?interval={itv}&start={a}&end={e}")["data"]; break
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
    O, H, L, C, T = [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < hours:
            continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600))
    return {"time": np.array(T), "open": np.array(O), "high": np.array(H), "low": np.array(L), "close": np.array(C)}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


tk = next(x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"] == SYM)
price = float(tk["lastPrice"])
dd = fetch("Day1", 420, 86400)
h1 = fetch("Min60", 420, 3600)
m = resample(h1, 2)
print(f"==== دراسة EVAA/USDT · الآن {u3(now)} (UTC+3) · السعر {price} · بيانات من {d3(dd['time'][0])} ({len(dd['time'])} يوماً)")
# ---- (1) daily legs
C, H, L, T = dd["close"], dd["high"], dd["low"], dd["time"]
legs, lo_i, hi_i, mode = [], 0, 0, "up"
for i in range(1, len(C)):
    if mode == "up":
        if H[i] > H[hi_i]: hi_i = i
        if L[i] < H[hi_i] * 0.65:
            legs.append(("صعود", lo_i, hi_i)); mode = "down"; lo_i = i
    else:
        if L[i] < L[lo_i]: lo_i = i
        if H[i] > L[lo_i] * 1.5:
            legs.append(("هبوط", hi_i, lo_i)); mode = "up"; hi_i = i
legs.append(("صعود" if mode == "up" else "هبوط", lo_i if mode == "up" else hi_i, hi_i if mode == "up" else lo_i))
print("\n== (1) الموجات اليومية الكبرى (انعكاس ≥35% يبدّل الموجة)")
for kind, a, b in legs[-8:]:
    pa = L[a] if kind == "صعود" else H[a]; pb = H[b] if kind == "صعود" else L[b]
    print(f"  {kind}: {d3(T[a])} ({pa:.4g}) → {d3(T[b])} ({pb:.4g}) · {(pb/pa-1)*100:+.0f}% في {b-a} يوماً")
print(f"  القاع الأدنى في البيانات: {L.min():.4g} ({d3(T[int(np.argmin(L))])}) · القمة الأعلى: {H.max():.5g} ({d3(T[int(np.argmax(H))])})")
# ---- (2) squeezes on 2H
Cc, Hh, Ll, Oo, Tt = m["close"], m["high"], m["low"], m["open"], m["time"]
PER = (5, 10, 20, 30, 60)
M = {p: sma(Cc, p) for p in PER}
top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER])
spread = (top - bot) / Cc * 100
n = len(Cc)
ev = []
for i in range(80, n - 1):
    if Cc[i] > top[i] and Cc[i - 1] <= top[i - 1] and M[5][i] > M[10][i] and (spread[i - 20:i] <= 3).sum() >= 10:
        if ev and i - ev[-1] < 12:
            continue
        ev.append(i)
print(f"\n== (2) اختراقات بعد انضغاط على فريم ساعتين (قاعدة الدائرة): {len(ev)} حدث")


def trade(i, exit_ma=10):
    e = Oo[i + 1] * 1.001; stop = Ll[i - 9:i + 1].min() * 0.997
    for j in range(i + 1, min(n, i + 1 + 400)):
        if Ll[j] <= stop:
            return (stop / e - 1) * 100, j, "وقف"
        if Cc[j] < M[exit_ma][j]:
            return (Cc[j] / e - 1) * 100, j, f"MA{exit_ma}"
    return (Cc[-1] / e - 1) * 100, n - 1, "مفتوحة"


for i in ev:
    e = Oo[i + 1]
    fw = lambda k: (Cc[min(i + k, n - 1)] / e - 1) * 100
    mx = (Hh[i + 1:min(n, i + 121)].max() / e - 1) * 100
    mn = (Ll[i + 1:min(n, i + 121)].min() / e - 1) * 100
    r10, j10, why10 = trade(i, 10)
    print(f"  {u3(Tt[i])}: دخول {e:.4g} · بعد 12/24/48 شمعة {fw(12):+.0f}%/{fw(24):+.0f}%/{fw(48):+.0f}% · أعلى {mx:+.0f}% · أدنى {mn:+.0f}% (في 10 أيام) · خروج MA10: {r10:+.1f}% ({why10} بعد {(j10-i)*2} ساعة)")
# ---- (3) latest episode: the circle (first breakout after the squeeze that preceded the rally)
cand = [i for i in ev if Tt[i] >= now - 12 * 86400]
print("\n== (3) الحلقة الأخيرة (دائرتك)")
# find the squeeze: last stretch before the surge where spread was lowest
lo_w = int(np.argmin(Cc[-120:])) + n - 120
w0 = lo_w
sq0 = max(80, w0 - 60)
print(f"  أدنى إغلاق ساعتين في آخر 10 أيام: {Cc[lo_w]:.4g} في {u3(Tt[lo_w])} · عرض الحزمة حينها {spread[lo_w]:.1f}%")
# first bar after lo_w where close > top (even without strict squeeze) = the user's breakout
bo = next((i for i in range(lo_w, n - 1) if Cc[i] > top[i] and Cc[i - 1] <= top[i - 1] and M[5][i] > M[10][i]), None)
if bo is None:
    bo = next((i for i in range(lo_w, n - 1) if Cc[i] > top[i]), lo_w + 1)
e = Oo[bo + 1] * 1.001
print(f"  أول إغلاق فوق كل المتوسطات: {u3(Tt[bo])} عند {Cc[bo]:.4g} · قمة الحزمة {top[bo]:.4g} · عرض الحزمة {spread[bo-1]:.1f}% · MA5/10/20 = {M[5][bo]:.4g}/{M[10][bo]:.4g}/{M[20][bo]:.4g}")
print(f"  دخول افتراضي (فتح الشمعة التالية) {e:.4g} · وقف = أدنى 10 شموع {Ll[bo-9:bo+1].min()*0.997:.4g} ({(Ll[bo-9:bo+1].min()*0.997/e-1)*100:.1f}%)")
pk = bo + int(np.argmax(Hh[bo:]))
print(f"  القمة: {Hh[pk]:.5g} في {u3(Tt[pk])} ← {(Hh[pk]/e-1)*100:+.0f}% من الدخول بعد {(pk-bo)*2} ساعة")
for k, tgt in enumerate((100, 300, 500, 700, 900)):
    j = next((j for j in range(bo + 1, n) if Hh[j] / e - 1 >= tgt / 100), None)
    if j: print(f"    بلغ +{tgt}% في {u3(Tt[j])} (بعد {(j-bo)*2} ساعة)")
# MA behaviour on the way up
below5 = [j for j in range(bo + 1, n) if Cc[j] < M[5][j]]
below10 = [j for j in range(bo + 1, n) if Cc[j] < M[10][j]]
below20 = [j for j in range(bo + 1, n) if Cc[j] < M[20][j]]
print(f"  إغلاقات ساعتين تحت MA5: {len(below5)} · تحت MA10: {len(below10)} · تحت MA20: {len(below20)} (من {n-1-bo} شمعة منذ الاختراق)")
if below10:
    print(f"  أول إغلاق تحت MA10: {u3(Tt[below10[0]])} عند {Cc[below10[0]]:.4g} (مقابل الدخول {(Cc[below10[0]]/e-1)*100:+.0f}%) · آخر مرة: {u3(Tt[below10[-1]])}")
for p in (5, 10, 20):
    r, j, why = trade(bo, p)
    print(f"  الخروج عند أول إغلاق تحت MA{p}: {r:+.0f}% ({why} · {u3(Tt[j])} · بعد {(j-bo)*2} ساعة)")
# deepest pullback after reaching +100%
run = np.maximum.accumulate(Hh[bo:])
dd2 = (Ll[bo:] / run - 1) * 100
print(f"  أعمق تراجع من قمة جارية منذ الاختراق: {dd2.min():.0f}% ({u3(Tt[bo+int(np.argmin(dd2))])})")
# ---- (4) now
print(f"\n== (4) الآن")
i = n - 1
print(f"  السعر {price:.4g} · MA5 {M[5][i]:.4g} · MA10 {M[10][i]:.4g} · MA20 {M[20][i]:.4g} · MA30 {M[30][i]:.4g} · MA60 {M[60][i]:.4g}")
print(f"  تراجع عن القمة {(price/Hh[pk]-1)*100:+.1f}% · السعر فوق MA5 بـ{(price/M[5][i]-1)*100:.1f}% وفوق MA10 بـ{(price/M[10][i]-1)*100:.1f}% وفوق MA20 بـ{(price/M[20][i]-1)*100:.0f}%")
gaps = [(M[a][i] / M[b][i] - 1) * 100 for a, b in ((5, 10), (10, 20), (20, 30), (30, 60))]
print(f"  اتساع المروحة: MA5/MA10 {gaps[0]:+.0f}% · MA10/MA20 {gaps[1]:+.0f}% · MA20/MA30 {gaps[2]:+.0f}% · MA30/MA60 {gaps[3]:+.0f}%")
print("  آخر 8 إغلاقات ساعتين: " + " ".join(f"{c:.4g}" for c in Cc[-8:]))
