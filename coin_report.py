"""Full single-coin report (ELSA_USDT by default): market state, trend, indicators on 15m/1H/4H/Daily (PMO 35,20,10 / MACD / StochRSI / ADX / RSI), BTC regime,
alive LuxAlgo-style order blocks (1H/4H/Daily) with distances, key levels, and candidate setups in the user's style with the checklist
(BTC regime, HTF only, reward/risk >= 2, stop <= 3.5%, liquidity)."""
import sys
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import luxalgo_ob as LX
import scanner as S

COIN = (sys.argv[1] if len(sys.argv) > 1 else "ELSA").upper()
SYM = COIN + "_USDT"
now = int(time.time())
dt4 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=4)).strftime("%d %b %H:%M")


def fetch(sym, itv, days, step):
    a, b = now - days * 86400, now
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


def ema(x, a):
    r, v = np.empty(len(x)), None
    for i, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.zeros(len(c)), np.zeros(len(c))
    if len(c) <= n:
        return np.full(len(c), np.nan)
    au[n] = up[1:n + 1].mean(); ad[n] = dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n; ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    return 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))


def sma(x, n):
    r = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not np.isnan(w).any():
            r[i] = w.mean()
    return r


def stoch(c):
    r = rsi(c); raw = np.full(len(c), np.nan)
    for i in range(27, len(c)):
        w = r[i - 13:i + 1]; raw[i] = (r[i] - w.min()) / ((w.max() - w.min()) or 1e-12) * 100
    K = sma(raw, 3); return K, sma(K, 3)


def adx(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    up = H - np.concatenate([[H[0]], H[:-1]]); dn = np.concatenate([[L[0]], L[:-1]]) - L
    a = 1 / n
    st, sp, sm_ = ema(tr, a), ema(np.where((up > dn) & (up > 0), up, 0.0), a), ema(np.where((dn > up) & (dn > 0), dn, 0.0), a)
    pdi, mdi = 100 * sp / np.where(st == 0, 1e-12, st), 100 * sm_ / np.where(st == 0, 1e-12, st)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, 1e-12, pdi + mdi)
    return ema(dx, a), pdi, mdi


def atr(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    return ema(tr, 1 / n)


def indicators(m):
    C, H, L = m["close"], m["high"], m["low"]
    roc = np.concatenate([[0.0], (C[1:] / C[:-1] - 1) * 100])
    pmo = ema(10 * ema(roc, 2 / 35), 2 / 20); sig = ema(pmo, 2 / 11)
    e12, e26 = ema(C, 2 / 13), ema(C, 2 / 27); macd = e12 - e26; hist = macd - ema(macd, 2 / 10)
    K, D = stoch(C); A, P, M = adx(H, L, C)
    i = len(C) - 1
    return {"pmo": pmo[i], "sig": sig[i], "pmo_up": pmo[i] > pmo[i - 1], "hist": hist[i], "hist_up": hist[i] > hist[i - 1], "K": K[i], "D": D[i], "rsi": rsi(C)[i],
            "adx": A[i], "pdi": P[i], "mdi": M[i], "price": C[i], "atr_pct": atr(H, L, C)[i] / C[i] * 100}


det = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
tk = next(x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"] == SYM)
price = float(tk["lastPrice"])
print(f"==== تحليل {COIN}/USDT (عقود MEXC) · {dt4(now)} (UTC+4)")
print(f"السعر {price} · تغير 24س {float(tk.get('riseFallRate') or 0)*100:+.1f}% · حجم 24س {float(tk.get('amount24') or 0)/1e6:.2f} مليون$ · تمويل {float(tk.get('fundingRate') or 0)*100:+.4f}% · مراكز مفتوحة {float(tk.get('holdVol') or 0):,.0f} · مصادر السعر: {det[SYM].get('indexOrigin')}")
d1 = fetch(SYM, "Day1", 400, 86400)
h4 = fetch(SYM, "Hour4", 200, 14400)
h1 = fetch(SYM, "Min60", 60, 3600)
m15 = fetch(SYM, "Min15", 30, 900)
btc = fetch("BTC_USDT", "Day1", 120, 86400)
print(f"عمر العقد (أيام بيانات يومية): {len(d1['time'])}")
# ---- trend
C = d1["close"]
def pct(n): return (C[-1] / C[-1 - n] - 1) * 100 if len(C) > n else float("nan")
e20, e50 = ema(C, 2 / 21)[-1], ema(C, 2 / 51)[-1]
e200 = ema(C, 2 / 201)[-1] if len(C) > 200 else float("nan")
hi90, lo90 = d1["high"][-90:].max(), d1["low"][-90:].min()
print(f"\n== الاتجاه اليومي: 7 أيام {pct(7):+.1f}% · 30 يوماً {pct(30):+.1f}% · 90 يوماً {pct(90):+.1f}% · موقع السعر من نطاق 90 يوماً {(C[-1]-lo90)/(hi90-lo90)*100:.0f}% (قاع {lo90:.5g} · قمة {hi90:.5g})")
print(f"   السعر مقابل EMA20 {(C[-1]/e20-1)*100:+.1f}% · EMA50 {(C[-1]/e50-1)*100:+.1f}%" + (f" · EMA200 {(C[-1]/e200-1)*100:+.1f}%" if not np.isnan(e200) else ""))
a1 = atr(d1["high"], d1["low"], d1["close"])[-1] / C[-1] * 100
print(f"   التذبذب اليومي (ATR14) {a1:.1f}% من السعر")
# ---- BTC regime
bc = btc["close"]; be20, be50 = ema(bc, 2 / 21)[-1], ema(bc, 2 / 51)[-1]
reg = "صاعد" if bc[-1] > be20 else "هابط"
print(f"\n== اتجاه البيتكوين: إغلاق {bc[-1]:,.0f} · مقابل EMA20 {(bc[-1]/be20-1)*100:+.1f}% · EMA50 {(bc[-1]/be50-1)*100:+.1f}% → الاتجاه {reg} (فلترنا)")
# ---- indicators
print("\n== المؤشرات (آخر شمعة مكتملة تقريباً)")
IND = {}
for nm, m in (("15 دقيقة", m15), ("ساعة", h1), ("4 ساعات", h4), ("يومي", d1)):
    if len(m["close"]) < 80:
        continue
    x = indicators(m); IND[nm] = x
    print(f"  {nm:8s}: PMO {x['pmo']:+.2f} ({'فوق' if x['pmo']>x['sig'] else 'تحت'} خطه، {'صاعد' if x['pmo_up'] else 'هابط'}، {'فوق' if x['pmo']>0 else 'تحت'} الصفر) · ماكد هيست {x['hist']:+.2e} ({'يتحسن' if x['hist_up'] else 'يضعف'}) · ستوك K {x['K']:.0f}/D {x['D']:.0f} · RSI {x['rsi']:.0f} · ADX {x['adx']:.0f} ({'+DI أقوى' if x['pdi']>x['mdi'] else '-DI أقوى'}) · ATR {x['atr_pct']:.1f}%")
# ---- order blocks
print("\n== مناطق الأوردر بلوك الحية (LuxAlgo الداخلي) — المسافة من السعر الحالي")
OBS = {}
for nm, m in (("ساعة", h1), ("4 ساعات", h4), ("يومي", d1)):
    if len(m["close"]) < 120:
        continue
    _, snaps = LX.run(list(m["open"]), list(m["high"]), list(m["low"]), list(m["close"]))
    alive = snaps[-1]
    OBS[nm] = alive
    for ob in alive:
        side = "صاعد" if ob["bias"] == 1 else "هابط"
        mid = (ob["hi"] + ob["lo"]) / 2
        inside = ob["lo"] <= price <= ob["hi"]
        dist = (mid / price - 1) * 100
        print(f"  {nm:8s} {side}: {ob['lo']:.5g} – {ob['hi']:.5g} (عرض {(ob['hi']/ob['lo']-1)*100:.1f}%) · {'السعر داخلها الآن' if inside else f'تبعد {dist:+.1f}%'} · عمر {len(m['close'])-1-ob['t']} شمعة")
# ---- key levels
k4h, k4l = h4["high"][-60:].max(), h4["low"][-60:].min()
print(f"\n== مستويات رئيسية: قمة آخر 10 أيام (4س) {k4h:.5g} ({(k4h/price-1)*100:+.1f}%) · قاع {k4l:.5g} ({(k4l/price-1)*100:+.1f}%) · قمة أمس/قاعه {d1['high'][-2]:.5g}/{d1['low'][-2]:.5g}")
# ---- candidate setups (4H/daily, user's style)
print("\n== صفقات مرشحة بأسلوبك (4 ساعات/يومي) مع قائمة التحقق")
liq_ok = float(tk.get("amount24") or 0) >= 3e6
cands = 0
for nm in ("4 ساعات", "يومي"):
    m = h4 if nm == "4 ساعات" else d1
    A = atr(m["high"], m["low"], m["close"])[-1]
    for ob in OBS.get(nm, []):
        if ob["bias"] == 1 and ob["hi"] < price * 1.0:   # bullish OB below price: wait for retest (limit at zone high)
            e = ob["hi"]; stop = ob["lo"] - 0.25 * A
            tp = m["high"][-60:].max()
            if tp <= e: continue
            R = (tp - e) / (e - stop); sd = (e - stop) / e * 100
            ok = [("اتجاه البيتكوين صاعد", reg == "صاعد"), ("R ≥ 2", R >= 2), ("وقف ≤ 3.5%", sd <= 3.5), ("سيولة كافية", liq_ok)]
            cands += 1
            print(f"  شراء عند إعادة اختبار {nm}: دخول {e:.5g} ({(e/price-1)*100:+.1f}% من الآن) · وقف {stop:.5g} ({-sd:.1f}%) · هدف {tp:.5g} ({(tp/e-1)*100:+.1f}%) · R={R:.1f} · " + " · ".join(f"{'✔' if v else '✘'} {k}" for k, v in ok))
        if ob["bias"] == -1 and ob["lo"] > price:
            e = ob["lo"]; stop = ob["hi"] + 0.25 * A
            tp = m["low"][-60:].min()
            if tp >= e: continue
            R = (e - tp) / (stop - e); sd = (stop - e) / e * 100
            ok = [("اتجاه البيتكوين هابط", reg == "هابط"), ("R ≥ 2", R >= 2), ("وقف ≤ 3.5%", sd <= 3.5), ("سيولة كافية", liq_ok)]
            cands += 1
            print(f"  بيع عند إعادة اختبار {nm}: دخول {e:.5g} ({(e/price-1)*100:+.1f}% من الآن) · وقف {stop:.5g} (+{sd:.1f}%) · هدف {tp:.5g} ({(tp/e-1)*100:+.1f}%) · R={R:.1f} · " + " · ".join(f"{'✔' if v else '✘'} {k}" for k, v in ok))
if not cands:
    print("  لا توجد مناطق أوردر بلوك قابلة للإعادة الآن بهذه الشروط")
# ---- recent behaviour around the Nov 26 channel signal
print("\n== مسار العملة منذ توصية القناة (دخول 0.09577 يوم 26 نوفمبر 13:00)")
m = m15
j0 = int(np.searchsorted(m["time"], now - 4 * 86400))
print(f"  أعلى سعر منذ 4 أيام {m['high'][j0:].max():.5g} · أدنى {m['low'][j0:].min():.5g} · الآن {price:.5g}")
