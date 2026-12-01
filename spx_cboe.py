"""Real S&P 500 index (SPX) from Cboe's official daily history (closes since 1975, updated to the last session) + VIX (OHLC). Close-based analysis: trend, MAs, RSI/MACD/PMO/StochRSI, volatility, drawdown, levels from closes, VIX context.
No intraday or high/low for the index and no live quote are available from the allowed sources. Dates shown as in the CSV (US trading dates)."""
import urllib.request
from datetime import datetime
import numpy as np

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read().decode()
rows = [l.split(",") for l in get("https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv").strip().split("\n")[1:]]
D = [datetime.strptime(r[0], "%m/%d/%Y") for r in rows]; C = np.array([float(r[1]) for r in rows])
vr = [l.split(",") for l in get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv").strip().split("\n")[1:]]
VD = [datetime.strptime(r[0], "%m/%d/%Y") for r in vr]; VC = np.array([float(r[4]) for r in vr]); VH = np.array([float(r[2]) for r in vr]); VL = np.array([float(r[3]) for r in vr])
fmt = lambda d: d.strftime("%a %d %b %Y")
i = len(C) - 1
print(f"==== تحليل مؤشر S&P 500 الحقيقي (SPX · بيانات Cboe الرسمية) · آخر جلسة {fmt(D[i])}")
print(f"آخر إغلاق {C[i]:,.2f} ({(C[i]/C[i-1]-1)*100:+.2f}% عن {fmt(D[i-1])}: {C[i-1]:,.2f}) · عدد الجلسات في البيانات {len(C)} (منذ {D[0].year})")
print("\n== آخر 10 جلسات (إغلاقات)")
for k in range(i - 9, i + 1):
    print(f"  {fmt(D[k])}: {C[k]:,.2f} ({(C[k]/C[k-1]-1)*100:+.2f}%)")
# ranges
ath_i = int(np.argmax(C)); y = slice(-252, None)
h52_i = int(np.argmax(C[y])) + len(C) - 252; l52_i = int(np.argmin(C[y])) + len(C) - 252
ytd0 = next(k for k in range(len(D)) if D[k].year == D[i].year) - 1
ret = lambda n: (C[i] / C[i - n] - 1) * 100
print(f"\n== الاتجاه: 1 يوم {ret(1):+.2f}% · 5 أيام {ret(5):+.1f}% · 20 يوماً {ret(20):+.1f}% · 60 يوماً {ret(60):+.1f}% · منذ بداية السنة {(C[i]/C[ytd0]-1)*100:+.1f}% · 12 شهراً {ret(252):+.1f}%")
print(f"  أعلى إغلاق تاريخي في البيانات: {C[ath_i]:,.2f} ({fmt(D[ath_i])}) · المؤشر {(C[i]/C[ath_i]-1)*100:+.1f}% عنه")
print(f"  نطاق 52 أسبوعاً (إغلاقات): {C[l52_i]:,.0f} ({fmt(D[l52_i])}) – {C[h52_i]:,.0f} ({fmt(D[h52_i])}) · موقع المؤشر {(C[i]-C[l52_i])/(C[h52_i]-C[l52_i])*100:.0f}% من النطاق")
def sma(x, n):
    r = np.full(len(x), np.nan)
    for k in range(n - 1, len(x)):
        r[k] = x[k - n + 1:k + 1].mean()
    return r
M = {n: sma(C, n) for n in (20, 50, 100, 200)}
print("\n== المتوسطات المتحركة (إغلاق)")
for n in (20, 50, 100, 200):
    print(f"  MA{n:<3d} {M[n][i]:,.1f} · المؤشر {'فوقه' if C[i]>M[n][i] else 'تحته'} بـ {abs(C[i]/M[n][i]-1)*100:.1f}% · ميل 5 جلسات {(M[n][i]/M[n][i-5]-1)*100:+.2f}%")
cross = np.sign(M[50] - M[200]); idx = np.where(np.diff(cross[200:]) != 0)[0]
if len(idx):
    kk = idx[-1] + 201
    print(f"  MA50 {'فوق' if M[50][i]>M[200][i] else 'تحت'} MA200 منذ {fmt(D[kk])} ({i-kk} جلسة) · الفرق الآن {(M[50][i]/M[200][i]-1)*100:+.2f}%")
order = sorted((20, 50, 100, 200), key=lambda n: -M[n][i]); print("  ترتيب المتوسطات من الأعلى: " + " > ".join(f"MA{n}" for n in order))
# indicators
def ema(x, a):
    r, v = np.empty(len(x)), None
    for k, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v; r[k] = v
    return r
def rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.zeros(len(c)), np.zeros(len(c)); au[n] = up[1:n + 1].mean(); ad[n] = dn[1:n + 1].mean()
    for k in range(n + 1, len(c)):
        au[k] = (au[k - 1] * (n - 1) + up[k]) / n; ad[k] = (ad[k - 1] * (n - 1) + dn[k]) / n
    return 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))
roc = np.concatenate([[0.0], (C[1:] / C[:-1] - 1) * 100]); pmo = ema(10 * ema(roc, 2 / 35), 2 / 20); sig = ema(pmo, 2 / 11)
macd = ema(C, 2 / 13) - ema(C, 2 / 27); hist = macd - ema(macd, 2 / 10); r = rsi(C)
raw = np.full(len(C), 50.0)
for k in range(27, len(C)):
    w = r[k - 13:k + 1]; raw[k] = (r[k] - w.min()) / ((w.max() - w.min()) or 1e-12) * 100
K = sma(raw, 3); Dd = sma(K, 3)
print("\n== المؤشرات اليومية (على الإغلاق)")
print(f"  PMO(35,20,10): {pmo[i]:+.2f} ({'فوق' if pmo[i]>sig[i] else 'تحت'} خطه، {'صاعد' if pmo[i]>pmo[i-1] else 'هابط'}، {'فوق' if pmo[i]>0 else 'تحت'} الصفر)")
print(f"  MACD(12,26,9): هيستوغرام {hist[i]:+.2f} ({'أخضر' if hist[i]>0 else 'أحمر'}، {'يتحسن' if hist[i]>hist[i-1] else 'يضعف'}) · خط ماكد {macd[i]:+.1f}")
print(f"  RSI14: {r[i]:.0f} · ستوك RSI K={K[i]:.0f} D={Dd[i]:.0f}")
# volatility and drawdown
rets = np.diff(np.log(C)) * 100
rv20 = rets[-20:].std() * np.sqrt(252); mad14 = np.abs(C[i-13:i+1] - C[i-14:i]).mean()
pk = np.maximum.accumulate(C[-60:]); dd = (C[-60:] / pk - 1) * 100
print(f"\n== التقلب: متوسط الحركة اليومية (14 جلسة) {mad14:,.1f} نقطة = {mad14/C[i]*100:.2f}% · التقلب المحقق 20 يوماً {rv20:.1f}% سنوياً · أكبر تراجع من قمة جارية في 60 جلسة {dd.min():.1f}% · الآن {dd[-1]:.1f}% من قمة الـ60 جلسة")
v = VC[-1]
print(f"  VIX: {v:.2f} ({(VC[-1]/VC[-2]-1)*100:+.1f}% عن الجلسة السابقة · {VD[-1].strftime('%d %b')}) · متوسط 20 يوماً {VC[-20:].mean():.1f} · أعلى سنة {VC[-252:].max():.1f} · أدنى {VC[-252:].min():.1f} · موقعه {(VC[-252:] < v).mean()*100:.0f}% من آخر سنة · مدى الجلسة الأخيرة {VL[-1]:.1f}–{VH[-1]:.1f}")
print(f"  التقلب الضمني (VIX) مقابل المحقق: {v:.1f}% مقابل {rv20:.1f}% ({'الخوف أعلى من الواقع' if v>rv20 else 'الواقع أعلى من الخوف'})")
# levels from closes
print("\n== مستويات من الإغلاقات (قمم/قيعان ±3 جلسات خلال 120 جلسة، ضمن ±6% من المؤشر)")
lv = []
for k in range(i - 120, i - 2):
    w = C[k - 3:k + 4]
    if C[k] == w.max(): lv.append((C[k], f"قمة إغلاق {fmt(D[k])}"))
    if C[k] == w.min(): lv.append((C[k], f"قاع إغلاق {fmt(D[k])}"))
for p_, lab in sorted([x for x in lv if abs(x[0] / C[i] - 1) <= 0.06], key=lambda x: -x[0])[:14]:
    print(f"  {p_:,.1f} {lab} · {(p_/C[i]-1)*100:+.1f}%")
print(f"  أعلى إغلاق 20 جلسة {C[-20:].max():,.1f} · أدنى {C[-20:].min():,.1f} · أرقام دائرية قريبة: " + " · ".join(f"{x:,}" for x in range(6750, 8000, 250) if abs(x / C[i] - 1) <= 0.07))
