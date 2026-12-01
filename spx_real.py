"""Real S&P 500 index (^GSPC) analysis from Yahoo Finance (not the MEXC perpetual): daily 2y + 1H (60 days) + 15m (30 days), VIX, ES futures, 10y yield, dollar index.
Daily MAs (20/50/100/200), RSI, MACD, PMO(35,20,10), StochRSI, ADX, ATR, 52-week range, swing levels, LuxAlgo-style order blocks (daily and 1H), today's session vs previous close,
key levels, and the state of each timeframe. Times UTC+3."""
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import luxalgo_ob as LX

now = int(time.time())
u3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%a %d %b %H:%M")
d3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%d %b %Y")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}


def yahoo(sym, rng_, itv):
    for host in ("query1", "query2"):
        try:
            url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}?range={rng_}&interval={itv}&includePrePost=false"
            d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))["chart"]["result"][0]
            q = d["indicators"]["quote"][0]
            ts = np.array(d["timestamp"], float)
            arr = {k: np.array([np.nan if v is None else v for v in q[k]], float) for k in ("open", "high", "low", "close", "volume")}
            ok = ~np.isnan(arr["close"])
            return {"time": ts[ok], **{k: v[ok] for k, v in arr.items()}, "meta": d["meta"]}
        except Exception as e:
            err = type(e).__name__ + " " + str(e)[:60]
    print(f"  فشل جلب {sym} {itv}: {err}")
    return None


def ema(x, a):
    r, v = np.empty(len(x)), None
    for i, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


def sma(x, n):
    r = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        r[i] = x[i - n + 1:i + 1].mean()
    return r


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.zeros(len(c)), np.zeros(len(c))
    au[n] = up[1:n + 1].mean(); ad[n] = dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n; ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    return 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))


def stoch(c):
    r = rsi(c); raw = np.full(len(c), np.nan)
    for i in range(27, len(c)):
        w = r[i - 13:i + 1]; raw[i] = (r[i] - w.min()) / ((w.max() - w.min()) or 1e-12) * 100
    K = sma(np.nan_to_num(raw, nan=50.0), 3); return K, sma(K, 3)


def adx(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]]); tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    up = H - np.concatenate([[H[0]], H[:-1]]); dn = np.concatenate([[L[0]], L[:-1]]) - L
    a = 1 / n
    st, sp, sm_ = ema(tr, a), ema(np.where((up > dn) & (up > 0), up, 0.0), a), ema(np.where((dn > up) & (dn > 0), dn, 0.0), a)
    pdi, mdi = 100 * sp / np.where(st == 0, 1e-12, st), 100 * sm_ / np.where(st == 0, 1e-12, st)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, 1e-12, pdi + mdi)
    return ema(dx, a), pdi, mdi


def atr(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]]); return ema(np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc))), 1 / n)


def state(m):
    C, H, L = m["close"], m["high"], m["low"]
    roc = np.concatenate([[0.0], (C[1:] / C[:-1] - 1) * 100])
    pmo = ema(10 * ema(roc, 2 / 35), 2 / 20); sig = ema(pmo, 2 / 11)
    macd = ema(C, 2 / 13) - ema(C, 2 / 27); hist = macd - ema(macd, 2 / 10)
    K, D = stoch(C); A, P, M = adx(H, L, C); i = len(C) - 1
    return {"pmo": pmo[i], "above": pmo[i] > sig[i], "up": pmo[i] > pmo[i - 1], "hist": hist[i], "hup": hist[i] > hist[i - 1], "K": K[i], "D": D[i], "rsi": rsi(C)[i], "adx": A[i], "pdi": P[i], "mdi": M[i]}


d = yahoo("%5EGSPC", "2y", "1d")
if d is None:
    raise SystemExit("لا يمكن جلب مؤشر S&P 500 من Yahoo")
h1 = yahoo("%5EGSPC", "60d", "60m"); m15 = yahoo("%5EGSPC", "30d", "15m")
vix = yahoo("%5EVIX", "1y", "1d"); es = yahoo("ES%3DF", "30d", "60m"); tnx = yahoo("%5ETNX", "6mo", "1d"); dxy = yahoo("DX-Y.NYB", "6mo", "1d")
meta = d["meta"]
C, H, L, O, T = d["close"], d["high"], d["low"], d["open"], d["time"]
last_t = int(T[-1]); price = float(meta.get("regularMarketPrice", C[-1]))
print(f"==== تحليل مؤشر S&P 500 الحقيقي (^GSPC · Yahoo) · {u3(now)} (UTC+3)")
print(f"السعر {price:,.2f} · إغلاق أمس {meta.get('chartPreviousClose', C[-2]):,.2f} · آخر تحديث للسعر {u3(int(meta.get('regularMarketTime', last_t)))} · حالة السوق {meta.get('marketState', meta.get('exchangeName', '؟'))}")
# today's session (last daily bar vs previous close)
pc = float(C[-2]); today = {"open": float(O[-1]), "high": float(H[-1]), "low": float(L[-1]), "close": price}
print(f"\n== جلسة اليوم ({d3(last_t)}): فتح {today['open']:,.2f} ({(today['open']/pc-1)*100:+.2f}% فجوة عن الإغلاق السابق) · أعلى {today['high']:,.2f} · أدنى {today['low']:,.2f} · الآن {price:,.2f} ({(price/pc-1)*100:+.2f}%) · مدى {(today['high']/today['low']-1)*100:.2f}%")
print("\n== آخر 8 جلسات")
for i in range(len(C) - 8, len(C)):
    print(f"  {d3(int(T[i]))}: فتح {O[i]:,.1f} أعلى {H[i]:,.1f} أدنى {L[i]:,.1f} إغلاق {C[i]:,.1f} ({(C[i]/C[i-1]-1)*100:+.2f}%) · مدى {(H[i]/L[i]-1)*100:.2f}%")
# trend
hi52, lo52 = H[-252:].max(), L[-252:].min(); ih = int(np.argmax(H[-252:])) + len(H) - 252
ytd0 = C[np.searchsorted(T, datetime(datetime.now(timezone.utc).year, 1, 1, tzinfo=timezone.utc).timestamp())]
print(f"\n== الاتجاه: 5 أيام {(price/C[-6]-1)*100:+.1f}% · 20 يوماً {(price/C[-21]-1)*100:+.1f}% · 60 يوماً {(price/C[-61]-1)*100:+.1f}% · منذ بداية السنة {(price/ytd0-1)*100:+.1f}% · قمة 52 أسبوعاً {hi52:,.0f} ({d3(int(T[ih]))}) والسعر {(price/hi52-1)*100:+.1f}% عنها · قاع 52 أسبوعاً {lo52:,.0f} (+{(price/lo52-1)*100:.0f}%)")
for n in (20, 50, 100, 200):
    ma = sma(C, n)[-1]
    print(f"  متوسط {n} يوماً: {ma:,.1f} (السعر {'فوقه' if price>ma else 'تحته'} بـ {abs(price/ma-1)*100:.1f}%) · ميل 5 أيام {(sma(C, n)[-1]/sma(C, n)[-6]-1)*100:+.2f}%")
a14 = atr(H, L, C)[-1]
print(f"  ATR يومي (14) {a14:,.1f} نقطة = {a14/price*100:.2f}% → المدى المعتاد اليوم {price-a14:,.0f} إلى {price+a14:,.0f}")
# indicators per timeframe
print("\n== المؤشرات")
for nm, m in (("يومي", d), ("ساعة", h1), ("15 دقيقة", m15)):
    if m is None or len(m["close"]) < 80:
        continue
    s = state(m)
    print(f"  {nm:8s}: PMO {s['pmo']:+.2f} ({'فوق' if s['above'] else 'تحت'} خطه، {'صاعد' if s['up'] else 'هابط'}، {'فوق' if s['pmo']>0 else 'تحت'} الصفر) · ماكد {'أخضر' if s['hist']>0 else 'أحمر'} ({'يتحسن' if s['hup'] else 'يضعف'}) · RSI {s['rsi']:.0f} · ستوك K {s['K']:.0f}/D {s['D']:.0f} · ADX {s['adx']:.0f} ({'+DI أقوى' if s['pdi']>s['mdi'] else '-DI أقوى'})")
# 1H MAs
if h1 is not None and len(h1["close"]) > 60:
    c1 = h1["close"]
    print("  متوسطات الساعة: " + " · ".join(f"MA{n} {sma(c1, n)[-1]:,.1f}" for n in (20, 50, 100)))
# swing levels
print("\n== قمم وقيعان يومية بارزة (±3 أيام) قريبة من السعر")
lv = []
for i in range(3, len(C) - 3):
    if H[i] == H[i - 3:i + 4].max(): lv.append((H[i], f"قمة {d3(int(T[i]))}"))
    if L[i] == L[i - 3:i + 4].min(): lv.append((L[i], f"قاع {d3(int(T[i]))}"))
near = sorted([x for x in lv if abs(x[0] / price - 1) <= 0.06], key=lambda x: -x[0])
for p, lab in near[:14]:
    print(f"  {p:,.1f} {lab} · {(p/price-1)*100:+.1f}%")
print(f"  أمس: أعلى {H[-2]:,.1f} · أدنى {L[-2]:,.1f} · إغلاق {C[-2]:,.1f}  ·  هذا الأسبوع: أعلى {H[-5:].max():,.1f} · أدنى {L[-5:].min():,.1f}")
# order blocks
print("\n== أوردر بلوك (LuxAlgo) الحية")
for nm, m in (("يومي", d), ("ساعة", h1)):
    if m is None or len(m["close"]) < 150:
        continue
    _, snaps = LX.run(list(m["open"]), list(m["high"]), list(m["low"]), list(m["close"]))
    for ob in snaps[-1]:
        mid = (ob["hi"] + ob["lo"]) / 2
        print(f"  {nm}: {'صاعد' if ob['bias']==1 else 'هابط'} [{ob['lo']:,.1f} – {ob['hi']:,.1f}] · {(ob['lo']/price-1)*100:+.1f}% إلى {(ob['hi']/price-1)*100:+.1f}% عن السعر{' (السعر داخلها)' if ob['lo']<=price<=ob['hi'] else ''}")
# context
print("\n== السياق")
if vix is not None:
    v = vix["close"]; print(f"  VIX (الخوف): {v[-1]:.2f} ({(v[-1]/v[-2]-1)*100:+.1f}% اليوم) · متوسط 20 يوماً {v[-20:].mean():.1f} · أعلى 3 أشهر {v[-63:].max():.1f} · أدنى {v[-63:].min():.1f}")
if tnx is not None:
    t = tnx["close"]; print(f"  عائد السندات 10 سنوات: {t[-1]:.3f}% ({t[-1]-t[-2]:+.3f}) · قبل 20 يوماً {t[-21]:.3f}%")
if dxy is not None:
    x = dxy["close"]; print(f"  مؤشر الدولار: {x[-1]:.2f} ({(x[-1]/x[-2]-1)*100:+.2f}% اليوم) · 20 يوماً {(x[-1]/x[-21]-1)*100:+.1f}%")
if es is not None:
    e = es["close"]; print(f"  عقود ES الآجلة: {e[-1]:,.1f} (آخر تحديث {u3(int(es['time'][-1]))}) · الفرق عن المؤشر {e[-1]-price:+.1f} نقطة")
