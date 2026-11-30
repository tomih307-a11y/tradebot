"""EVAA case study (no trading): daily table of the last 16 days with turnover, volume behaviour at the three big breakouts (27 Oct, 14 Nov, 28 Nov), funding history during the surge
(short-squeeze signature?), wick/volatility statistics, relative performance vs BTC over the same windows, phases and what is known / not known."""
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import scanner as S

SYM = "EVAA_USDT"
now = int(time.time())
u3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%m-%d %H:%M")
d3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%m-%d")


def fetch(sym, itv, days, step):
    a, b = now - days * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close", "amount")}
    while a < b:
        e = min(a + step * 1000, b)
        d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval={itv}&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            n = len(d["time"])
            for k in out:
                out[k] += d.get(k) or [0] * n
        a = e
    seen, keep = set(), []
    for i, t in enumerate(out["time"]):
        if t not in seen:
            seen.add(t); keep.append(i)
    return {k: np.array([out[k][i] for i in keep], float) for k in out}


def resample(m, hours=2):
    t = (m["time"] // (hours * 3600)).astype(int)
    O, H, L, C, T, A = [], [], [], [], [], []
    for k in np.unique(t):
        sel = np.where(t == k)[0]
        if len(sel) < hours:
            continue
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); A.append(m["amount"][sel].sum()); T.append(int(k * hours * 3600))
    return {"time": np.array(T), "open": np.array(O), "high": np.array(H), "low": np.array(L), "close": np.array(C), "amount": np.array(A)}


tk = next(x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"] == SYM)
price = float(tk["lastPrice"])
dd = fetch(SYM, "Day1", 200, 86400)
h1 = fetch(SYM, "Min60", 60, 3600)
m2 = resample(h1, 2)
btc = fetch("BTC_USDT", "Day1", 200, 86400)
print(f"==== دراسة حالة EVAA/USDT · {u3(now)} (UTC+3) · السعر {price} · تمويل الآن {float(tk.get('fundingRate') or 0)*100:+.4f}% · مراكز مفتوحة {float(tk.get('holdVol') or 0):,.0f} عقد · حجم 24س {float(tk.get('amount24') or 0)/1e6:.0f}م$")
# --- daily table
print("\n== (1) آخر 16 يوماً")
print(f"{'اليوم':6s} {'فتح':>8s} {'أعلى':>8s} {'أدنى':>8s} {'إغلاق':>8s} {'المدى%':>7s} {'تغير%':>7s} {'حجم م$':>8s} {'×متوسط 20 يوم قبلها':>20s}")
A = dd["amount"]
for i in range(len(dd["time"]) - 16, len(dd["time"])):
    base = np.mean(A[max(0, i - 20):i]) or 1
    print(f"{d3(dd['time'][i]):6s} {dd['open'][i]:8.4g} {dd['high'][i]:8.4g} {dd['low'][i]:8.4g} {dd['close'][i]:8.4g} {(dd['high'][i]/dd['low'][i]-1)*100:6.0f}% {(dd['close'][i]/dd['open'][i]-1)*100:+6.0f}% {A[i]/1e6:8.1f} {A[i]/base:19.1f}×")
pre = np.mean(A[-60:-20])
print(f"  متوسط الحجم اليومي قبل (41 إلى 60 يوماً مضت) {pre/1e6:.1f}م$ · آخر 5 أيام {np.mean(A[-5:])/1e6:.0f}م$ ({np.mean(A[-5:])/pre:.0f}×)")
# --- volume at breakouts
print("\n== (2) حجم شمعة الاختراق (ساعتان) نسبةً لوسيط 24 شمعة قبلها")
Cc, Aa, Tt = m2["close"], m2["amount"], m2["time"]
def find(ts_local):
    return int(np.argmin(np.abs(Tt - ts_local)))
for lab, mm_dd_hh in (("27 أكتوبر", (10, 27, 9)), ("14 نوفمبر", (11, 14, 13)), ("28 نوفمبر", (11, 28, 19))):
    ts = int(datetime(2026, mm_dd_hh[0], mm_dd_hh[1], mm_dd_hh[2], tzinfo=timezone.utc).timestamp()) - 3 * 3600
    i = find(ts)
    if i < 30: continue
    med = np.median(Aa[i - 24:i]) or 1
    print(f"  {lab}: شمعة {u3(Tt[i])} · حجمها {Aa[i]/1e6:.1f}م$ = {Aa[i]/med:.1f}× وسيط 24 شمعة قبلها · حجم 12 شمعة قبلها {Aa[i-12:i].sum()/1e6:.1f}م$ · حجم 12 شمعة بعدها {Aa[i:i+12].sum()/1e6:.1f}م$")
# --- funding
print("\n== (3) التمويل (كل 8 ساعات)")
rec = {}
for pg in (1, 2, 3):
    try:
        d = S.get(f"https://contract.mexc.com/api/v1/contract/funding_rate/history?symbol={SYM}&page_num={pg}&page_size=100")["data"]
    except Exception:
        break
    for x in d.get("resultList", []):
        rec[int(x["settleTime"]) // 1000] = float(x["fundingRate"]) * 100
    if not d.get("resultList"):
        break
ks = sorted(rec)
if ks:
    byday = {}
    for k in ks:
        byday.setdefault(d3(k), []).append(rec[k])
    days = sorted(byday, key=lambda s: (int(s[:2]), int(s[3:])))
    print("  آخر 12 يوماً (متوسط يومي · أدنى · أعلى): " + " | ".join(f"{dy} {np.mean(byday[dy]):+.3f} ({min(byday[dy]):+.3f}/{max(byday[dy]):+.3f})" for dy in days[-12:]))
    print(f"  أدنى تمويل في الفترة {min(rec.values()):+.3f}% · أعلى {max(rec.values()):+.3f}% · الحد المعتاد ±0.01%")
# --- wicks / volatility
print("\n== (4) طبيعة الشموع (ساعتان، آخر 10 أيام)")
rg = (m2["high"] / m2["low"] - 1) * 100
body = np.abs(m2["close"] / m2["open"] - 1) * 100
last = slice(-120, None)
print(f"  شموع بمدى >30%: {int((rg[last]>30).sum())} من {len(rg[last])} · أكبر مدى {rg[last].max():.0f}% ({u3(Tt[-120:][int(np.argmax(rg[last]))])}) · وسيط المدى {np.median(rg[last]):.0f}%")
wick_dn = (np.minimum(m2["open"], m2["close"]) / m2["low"] - 1) * 100
wick_up = (m2["high"] / np.maximum(m2["open"], m2["close"]) - 1) * 100
j = int(np.argmax(wick_dn[last])); k = int(np.argmax(wick_up[last]))
print(f"  أطول فتيل سفلي: {wick_dn[last][j]:.0f}% ({u3(Tt[-120:][j])}) · أطول فتيل علوي: {wick_up[last][k]:.0f}% ({u3(Tt[-120:][k])})")
r2 = np.diff(np.log(Cc[-120:])) * 100
print(f"  الانحراف المعياري لعائد 2 ساعة: {r2.std():.1f}% (للمقارنة BTC نحو 0.5%)")
# --- relative to BTC
print("\n== (5) مقابل البيتكوين في نفس الأيام")
for lab, a_ in (("منذ 21 نوفمبر", (11, 21)), ("منذ 28 نوفمبر", (11, 28)), ("منذ 14 نوفمبر", (11, 14))):
    ts = int(datetime(2026, a_[0], a_[1], tzinfo=timezone.utc).timestamp()) - 3 * 3600
    ie, ib = int(np.argmin(np.abs(dd["time"] - ts))), int(np.argmin(np.abs(btc["time"] - ts)))
    print(f"  {lab}: EVAA {(dd['close'][-1]/dd['open'][ie]-1)*100:+.0f}% · BTC {(btc['close'][-1]/btc['open'][ib]-1)*100:+.1f}%")
# --- phases
print("\n== (6) مراحل الحالة (إغلاقات يومية)")
for lab, a_, b_ in (("قبل الأولى (يونيو-أكتوبر)", (6, 1), (10, 26)), ("27 أكتوبر - 13 نوفمبر", (10, 27), (11, 13)), ("14-20 نوفمبر", (11, 14), (11, 20)), ("21-27 نوفمبر (فوضى)", (11, 21), (11, 27)), ("28-30 نوفمبر (الانفجار)", (11, 28), (11, 30))):
    ta = int(datetime(2026, a_[0], a_[1], tzinfo=timezone.utc).timestamp()) - 3 * 3600; tb = int(datetime(2026, b_[0], b_[1], 23, tzinfo=timezone.utc).timestamp())
    sel = np.where((dd["time"] >= ta) & (dd["time"] <= tb))[0]
    if len(sel) == 0: continue
    print(f"  {lab}: من {dd['low'][sel].min():.4g} إلى {dd['high'][sel].max():.5g} · متوسط الحجم اليومي {np.mean(A[sel])/1e6:.1f}م$ · أيام بمدى >50%: {int(((dd['high'][sel]/dd['low'][sel]-1)*100>50).sum())}/{len(sel)}")
