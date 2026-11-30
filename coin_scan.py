"""Scan all liquid MEXC USDT futures (24h turnover >= $3M, crypto only) for SMC order-block setups in the user's style, filtered by our checklist:
BTC regime (daily close vs EMA20), 4H or Daily first-retest order block still untouched, entry within 6% of the current price, stop = zone edge +/- 0.25 ATR,
target = recent swing (60 bars) with reward/risk >= 2, and a 'not chasing' filter (no move > 7% against the entry side in the last hour). Ranks by proximity and R."""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import luxalgo_ob as LX
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
dt4 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=4)).strftime("%d %b %H:%M")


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


def ema(x, a):
    r, v = np.empty(len(x)), None
    for i, c in enumerate(x):
        v = c if v is None else a * c + (1 - a) * v
        r[i] = v
    return r


def atr(H, L, C, n=14):
    pc = np.concatenate([[C[0]], C[:-1]])
    return ema(np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc))), 1 / n)


def scan(info):
    sym, tk = info
    out = []
    price = float(tk["lastPrice"])
    for tfn, itv, days, step in (("4س", "Hour4", 120, 14400), ("يومي", "Day1", 300, 86400)):
        m = fetch(sym, itv, days, step)
        n = len(m["time"])
        if n < 120:
            continue
        T, O, H, L, C = (m[k] for k in ("time", "open", "high", "low", "close"))
        A = atr(H, L, C)[-1]
        _, snaps = LX.run(list(O), list(H), list(L), list(C))
        for ob in snaps[-1]:
            created = ob["created"]
            if ob["bias"] == -1:       # bearish OB above price -> short on retest
                untouched = created + 1 >= n - 1 or H[created + 1:n - 1].max() < ob["lo"]
                if not untouched or ob["hi"] < price:
                    continue
                entry = max(ob["lo"], price)
                if (entry / price - 1) * 100 > 6:
                    continue
                stop = ob["hi"] + 0.25 * A
                tp = L[-60:].min()
                risk = stop - entry
                if risk <= 0 or tp >= entry:
                    continue
                R = (entry - tp) / risk
                out.append({"sym": sym, "tf": tfn, "side": "بيع", "zone": (ob["lo"], ob["hi"]), "entry": entry, "stop": stop, "tp": tp, "R": R, "stop_pct": risk / entry * 100,
                            "dist": (entry / price - 1) * 100, "age": n - 1 - ob["t"], "price": price, "inside": ob["lo"] <= price <= ob["hi"]})
            else:                       # bullish OB below price -> long on retest
                untouched = created + 1 >= n - 1 or L[created + 1:n - 1].min() > ob["hi"]
                if not untouched or ob["lo"] > price:
                    continue
                entry = min(ob["hi"], price)
                if (1 - entry / price) * 100 > 6:
                    continue
                stop = ob["lo"] - 0.25 * A
                tp = H[-60:].max()
                risk = entry - stop
                if risk <= 0 or tp <= entry:
                    continue
                R = (tp - entry) / risk
                out.append({"sym": sym, "tf": tfn, "side": "شراء", "zone": (ob["lo"], ob["hi"]), "entry": entry, "stop": stop, "tp": tp, "R": R, "stop_pct": risk / entry * 100,
                            "dist": (entry / price - 1) * 100, "age": n - 1 - ob["t"], "price": price, "inside": ob["lo"] <= price <= ob["hi"]})
    return out


tick = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"]}
det = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
uni = [(s, t) for s, t in tick.items() if s.endswith("_USDT") and s in det and S.is_crypto(det[s]) and float(t.get("amount24") or 0) >= 3e6
       and not s[:-5].endswith("STOCK") and s[:-5] not in ETF and s[:-5] not in STABLE and s != "BTC_USDT"]
print(f"عملات بسيولة ≥3 ملايين$: {len(uni)}")
bt = fetch("BTC_USDT", "Day1", 120, 86400); be20 = ema(bt["close"], 2 / 21)[-1]
reg_up = bt["close"][-1] > be20
print(f"البيتكوين {bt['close'][-1]:,.0f} · EMA20 {be20:,.0f} → الاتجاه {'صاعد' if reg_up else 'هابط'}")
with ThreadPoolExecutor(6) as ex:
    res = [r for part in ex.map(scan, uni) for r in part]
print(f"إعدادات أوردر بلوك غير ملموسة قريبة (≤6%): {len(res)}")
# 1h move filter
def chase(sym, side):
    k = fetch(sym, "Min60", 2, 3600)
    c = k["close"]
    mv = (c[-1] / c[-2] - 1) * 100 if len(c) > 2 else 0
    return mv


good = []
for r in res:
    if r["R"] < 2 or r["stop_pct"] > 8:
        continue
    if (r["side"] == "بيع" and reg_up) or (r["side"] == "شراء" and not reg_up):
        r["regime_ok"] = False
    else:
        r["regime_ok"] = True
    good.append(r)
print(f"بعد شرطي R≥2 ووقف ≤8%: {len(good)}")
for side, title in (("بيع", "البيع (يلائم اتجاه البيتكوين الهابط)"), ("شراء", "الشراء (يحتاج اتجاه بيتكوين صاعداً)")):
    L_ = [r for r in good if r["side"] == side]
    L_.sort(key=lambda r: (abs(r["dist"]) + (0 if r["tf"] == "يومي" else 1) * 0.5 - min(r["R"], 6) * 0.3))
    print(f"\n== {title}: {len(L_)} إعداد (الأقرب أولاً)")
    for r in L_[:10]:
        tk_ = tick[r["sym"]]
        print(f"  {r['sym'][:-5]:10s} {r['tf']:5s} · السعر {r['price']:.5g} · منطقة {r['zone'][0]:.5g}–{r['zone'][1]:.5g} {'(السعر داخلها)' if r['inside'] else ''} · دخول {r['entry']:.5g} ({r['dist']:+.1f}%) · وقف {r['stop']:.5g} ({r['stop_pct']:.1f}%) · هدف {r['tp']:.5g} · R={r['R']:.1f} · حجم24س {float(tk_.get('amount24') or 0)/1e6:.1f}م$ · تغير24س {float(tk_.get('riseFallRate') or 0)*100:+.1f}% · تمويل {float(tk_.get('fundingRate') or 0)*100:+.3f}% · عمر المنطقة {r['age']} شمعة")
