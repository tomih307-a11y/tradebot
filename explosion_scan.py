"""EVAA-like scanner + alert sender (runs on GitHub Actions every ~30 min). All thresholds come from the EVAA study.
Types (liquid MEXC USDT futures, 24h turnover >= $1M, crypto only):
 1 'تسارع حجم مبكر'  : 24h turnover >= 5x the median daily turnover of days 10-40 ago, >= $3M, 24h change -5%..+40%, price above 2H MA20 and <= 60% above it.
 2 'اختراق انضغاط'   : the user's circle rule on 2H (SMA 5/10/20/30/60 squeezed <= 3% on >= 10 of the 20 bars, first close above all, MA5 > MA10).
 4 'اختراق انضغاط 4 ساعات': same rule on 4H candles (from the timeframe test: 4H is the strongest frame; breakout volume >= 2x flagged).
 3 'انفجار جارٍ'      : 24h change >= +50% and turnover >= 10x baseline (late; information only).
Each alert is logged with its price; after 24h/72h the scanner records what happened (return, run-up, drawdown) and prints its own track record.
Telegram: set repo secrets TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID; without them it only writes alerts.txt. State: alerts.json (restored from the alerts-results branch)."""
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
PER = (5, 10, 20, 30, 60)
u3 = lambda x: (datetime.fromtimestamp(x, timezone.utc) + timedelta(hours=3)).strftime("%d %H:%M")
STATE = json.load(open("alerts.json")) if os.path.exists("alerts.json") else {"alerts": [], "last": {}}
TOKEN, CHAT = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
COOL = {1: 12 * 3600, 2: 12 * 3600, 3: 24 * 3600, 4: 24 * 3600}
NAME = {1: "🔎 تسارع حجم مبكر", 2: "📐 اختراق انضغاط المتوسطات", 3: "🚀 انفجار جارٍ (متأخر)", 4: "📐 اختراق انضغاط 4 ساعات"}


def kl(sym, itv, a, b):
    out = {k: [] for k in ("time", "open", "high", "low", "close", "amount")}
    step = {"Min60": 3600, "Day1": 86400}[itv]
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
        O.append(m["open"][sel[0]]); H.append(m["high"][sel].max()); L.append(m["low"][sel].min()); C.append(m["close"][sel[-1]]); T.append(int(k * hours * 3600)); A.append(m["amount"][sel].sum() if "amount" in m else 0.0)
    return {"time": np.array(T), "open": np.array(O), "high": np.array(H), "low": np.array(L), "close": np.array(C), "amount": np.array(A)}


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0)); r = np.full(len(x), np.nan); r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def scan(info):
    sym, tk = info
    price = float(tk["lastPrice"]); v24 = float(tk.get("amount24") or 0); chg = float(tk.get("riseFallRate") or 0) * 100
    fund = float(tk.get("fundingRate") or 0) * 100
    dd = kl(sym, "Day1", now - 60 * 86400, now)
    if len(dd["time"]) < 45:
        return []
    base = max(float(np.median(dd["amount"][-41:-10])), 3e5)
    ratio = v24 / base
    h1 = kl(sym, "Min60", now - 25 * 86400, now)
    m = resample(h1)
    if len(m["time"]) >= 2 and m["time"][-1] + 7200 > now:
        m = {k: v[:-1] for k, v in m.items()}
    m4 = resample(h1, 4)
    if len(m4["time"]) >= 2 and m4["time"][-1] + 14400 > now:
        m4 = {k: v[:-1] for k, v in m4.items()}
    out = []
    if len(m["time"]) >= 90:
        C, H, L = m["close"], m["high"], m["low"]
        M = {p: sma(C, p) for p in PER}
        top = np.maximum.reduce([M[p] for p in PER]); bot = np.minimum.reduce([M[p] for p in PER])
        spread = (top - bot) / C * 100
        n = len(C)
        i = n - 1
        ext20 = (price / M[20][i] - 1) * 100
        stop0 = float(L[i - 9:i + 1].min() * 0.997)
        stop1 = max(stop0, float(M[10][i]) * 0.985)      # types 1 and 3: tied to the MA10 exit rule so the stop is never absurdly far
        high10 = float(H[-120:].max())
        if ratio >= 5 and v24 >= 3e6 and -5 <= chg <= 40 and price > M[20][i] and ext20 <= 60:
            out.append({"type": 1, "sym": sym, "price": price, "ratio": ratio, "v24": v24, "chg": chg, "fund": fund, "ext20": ext20, "ma10": float(M[10][i]), "stop": stop1, "high10": high10})
        for back in (0, 1):
            j = n - 1 - back
            if C[j] > top[j] and C[j - 1] <= top[j - 1] and M[5][j] > M[10][j] and (spread[j - 20:j] <= 3).sum() >= 10 and v24 >= 1e6:
                stop = float(L[j - 9:j + 1].min() * 0.997)
                if price > stop and (price - stop) / price <= 0.15:
                    out.append({"type": 2, "sym": sym, "price": price, "ratio": ratio, "v24": v24, "chg": chg, "fund": fund, "stop": stop, "ma10": float(M[10][-1]), "spread": float(spread[j - 1]), "high10": high10,
                                "vr": float(m["amount"][j] / max(m["amount"][j - 20:j].mean(), 1e-9))})
                    break
    if len(m4["time"]) >= 90 and v24 >= 1e6:
        C4, H4, L4 = m4["close"], m4["high"], m4["low"]
        M4 = {p: sma(C4, p) for p in PER}
        top4 = np.maximum.reduce([M4[p] for p in PER]); bot4 = np.minimum.reduce([M4[p] for p in PER])
        sp4 = (top4 - bot4) / C4 * 100
        n4 = len(C4)
        for back in (0, 1):
            j = n4 - 1 - back
            if C4[j] > top4[j] and C4[j - 1] <= top4[j - 1] and M4[5][j] > M4[10][j] and (sp4[j - 20:j] <= 3).sum() >= 10:
                stop = float(L4[j - 9:j + 1].min() * 0.997)
                if price > stop and (price - stop) / price <= 0.15:
                    out.append({"type": 4, "sym": sym, "price": price, "ratio": ratio, "v24": v24, "chg": chg, "fund": fund, "stop": stop, "ma10": float(M4[10][-1]), "spread": float(sp4[j - 1]),
                                "high10": float(H4[-60:].max()), "vr": float(m4["amount"][j] / max(m4["amount"][j - 20:j].mean(), 1e-9))})
                    break
    if chg >= 50 and ratio >= 10:
        r3 = {"type": 3, "sym": sym, "price": price, "ratio": ratio, "v24": v24, "chg": chg, "fund": fund}
        if len(m["time"]) >= 90:
            r3["stop"] = max(float(m["low"][-10:].min() * 0.997), float(M[10][-1]) * 0.985); r3["high10"] = float(m["high"][-120:].max())
        out.append(r3)
    return out


def send(text):
    if not (TOKEN and CHAT):
        return False
    try:
        req = urllib.request.Request(f"https://api.telegram.org/bot{TOKEN}/sendMessage", data=json.dumps({"chat_id": CHAT, "text": text}).encode(), headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=15).read()
        return True
    except Exception as e:
        print("telegram failed:", type(e).__name__)
        return False


def levels(a):
    """entry = alert price; stop as logged; targets at 1R/2R/3R above the entry"""
    st = a.get("stop")
    if not st or st >= a["price"]:
        return None
    risk = a["price"] - st
    return {"entry": a["price"], "stop": st, "risk_pct": risk / a["price"] * 100, "t1": a["price"] + risk, "t2": a["price"] + 2 * risk, "t3": a["price"] + 3 * risk}


def fmt(a):
    s = f"{NAME[a['type']]}\n{a['sym'][:-5]}/USDT · السعر {a['price']:.5g}\nحجم 24س {a['v24']/1e6:.1f} مليون$ ({a['ratio']:.1f}× المعتاد) · تغير 24س {a['chg']:+.0f}% · تمويل {a['fund']:+.3f}%"
    if a["type"] == 1:
        s += f"\nالسعر فوق MA20 (2س) بـ {a['ext20']:.0f}% · قاعدة الخروج: إغلاق ساعتين تحت MA10 = {a['ma10']:.5g}"
    if a["type"] in (2, 4):
        if a.get("vr") is not None:
            s += f"\n{'🔥 حجم اختراق مرتفع' if a['vr'] >= 2 else 'حجم اختراق عادي'}: {a['vr']:.1f}× متوسط آخر 20 شمعة (فرضية قيد التتبع: ≥2× أفضل، لم تثبت بعد)"
        s += f"\nاخترق حزمة متوسطات منضغطة ({a['spread']:.1f}%) · وقف تحت {a['stop']:.5g} ({-(a['price']-a['stop'])/a['price']*100:.1f}%) · خروج: إغلاق {'4 ساعات' if a['type'] == 4 else 'ساعتين'} تحت MA10 = {a['ma10']:.5g}"
    if a["type"] == 3:
        s += "\nمتأخر: العملة انفجرت بالفعل؛ للمتابعة فقط، والتراجع الحاد وارد."
    lv = levels(a)
    if lv:
        s += f"\n📍 الدخول {lv['entry']:.6g} · الوقف {lv['stop']:.6g} ({-lv['risk_pct']:.1f}%) · أهداف: 1R={lv['t1']:.6g} · 2R={lv['t2']:.6g} · 3R={lv['t3']:.6g}"
        if a.get("high10"):
            s += f" · قمة 10 أيام {a['high10']:.6g} ({(a['high10']/a['price']-1)*100:+.0f}%)"
    return s




def status(rec):
    """live P/L of one logged alert vs its entry price"""
    sym = rec["sym"]; e = rec["price"]; st = rec.get("stop"); t0 = rec["ts"]
    cur = float(tick[sym]["lastPrice"])
    m1 = kl(sym, "Min60", t0 - 3600, now)
    j0 = int(np.searchsorted(m1["time"], t0))
    hi = m1["high"][j0:].max() if j0 < len(m1["time"]) else cur
    lo = m1["low"][j0:].min() if j0 < len(m1["time"]) else cur
    hi, lo = max(hi, cur), min(lo, cur)
    first, hit = None, {"t1": False, "t2": False, "t3": False}
    if st and rec.get("t1"):
        for j in range(j0, len(m1["time"])):
            if m1["low"][j] <= st:
                first = "stop"; break
            for k in ("t1", "t2", "t3"):
                if m1["high"][j] >= rec[k]:
                    hit[k] = True
    # MA10 exit on 2H closes after the alert
    hh = 4 if rec["type"] == 4 else 2
    m2 = resample(kl(sym, "Min60", now - 25 * 86400, now), hh)
    ma_exit = None
    if len(m2["time"]) > 40:
        c2 = m2["close"]; ma10 = sma(c2, 10)
        for j in range(len(c2)):
            if m2["time"][j] + hh * 3600 > t0 and m2["time"][j] + hh * 3600 <= now and not np.isnan(ma10[j]) and c2[j] < ma10[j]:
                ma_exit = (int(m2["time"][j] + hh * 3600), float(c2[j])); break
    R = (cur - e) / (e - st) if st and e > st else None
    return {"cur": cur, "pl": (cur / e - 1) * 100, "R": R, "hi": (hi / e - 1) * 100, "lo": (lo / e - 1) * 100, "stop_hit": first == "stop", **hit, "ma_exit": ma_exit}

# ---------------- run
tick = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"]}
det = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
uni = [(s, t) for s, t in tick.items() if s.endswith("_USDT") and s in det and S.is_crypto(det[s]) and float(t.get("amount24") or 0) >= 1e6
       and not s[:-5].endswith("STOCK") and s[:-5] not in ETF and s[:-5] not in STABLE]
with ThreadPoolExecutor(6) as ex:
    found = [a for part in ex.map(scan, uni) for a in part]
new = []
for a in sorted(found, key=lambda a: (a["type"], -a["ratio"])):
    key = f"{a['sym']}#{a['type']}"
    if now - STATE["last"].get(key, 0) < COOL[a["type"]]:
        prev = next((r for r in reversed(STATE["alerts"]) if r["sym"] == a["sym"] and r["type"] == a["type"]), None)
        if prev is not None and prev.get("stopv") != 2 and a.get("stop") and a["stop"] < prev["price"] and "ev24" not in prev:
            risk = prev["price"] - a["stop"]
            prev.update({"stop": a["stop"], "high10": a.get("high10"), "entry": prev["price"], "t1": prev["price"] + risk, "t2": prev["price"] + 2 * risk, "t3": prev["price"] + 3 * risk, "stopv": 2})
        continue
    STATE["last"][key] = now
    rec = dict(a, ts=now, sent=False)
    lv0 = levels(a)
    if lv0:
        rec.update({"entry": lv0["entry"], "t1": lv0["t1"], "t2": lv0["t2"], "t3": lv0["t3"], "stopv": 2})
    rec["sent"] = send(fmt(a))
    STATE["alerts"].append(rec); new.append(a)
# ---------------- evaluation of old alerts
def evaluate(rec, hours):
    t0 = rec["ts"]
    m = kl(rec["sym"], "Min60", t0 - 3600, t0 + hours * 3600 + 3600)
    if len(m["time"]) < hours // 2:
        return None
    j0 = int(np.searchsorted(m["time"], t0))
    j1 = int(np.searchsorted(m["time"], t0 + hours * 3600))
    if j1 >= len(m["time"]):
        j1 = len(m["time"]) - 1
    p0 = rec["price"]
    res = {"ret": (m["close"][j1] / p0 - 1) * 100, "up": (m["high"][j0:j1 + 1].max() / p0 - 1) * 100, "dn": (m["low"][j0:j1 + 1].min() / p0 - 1) * 100}
    st = rec.get("stop")
    if st and st < p0 and rec.get("t1"):
        first = None
        hit = {"t1": False, "t2": False, "t3": False}
        for j in range(j0, j1 + 1):
            if m["low"][j] <= st:
                first = first or "stop"; break      # stop first inside a candle
            for k in ("t1", "t2", "t3"):
                if m["high"][j] >= rec[k]:
                    hit[k] = True
            first = first or ("t1" if hit["t1"] else None)
        res.update({"stopped": first == "stop" or (first is None and False), "first": first, **hit})
        res["stopped"] = any(m["low"][j] <= st for j in range(j0, j1 + 1))
    return res


for rec in STATE["alerts"][-300:]:
    for hrs, key in ((24, "ev24"), (72, "ev72")):
        if key not in rec and now - rec["ts"] >= hrs * 3600 + 3600:
            rec[key] = evaluate(rec, hrs)
STATE["alerts"] = STATE["alerts"][-500:]
json.dump(STATE, open("alerts.json", "w"), ensure_ascii=False)
# ---------------- report
with open("alerts.txt", "w") as o:
    o.write(f"فحص {u3(now)} (UTC+3) · عملات مفحوصة {len(uni)} · حالات مطابقة {len(found)} · تنبيهات جديدة {len(new)} · تيليجرام {'مفعّل' if TOKEN and CHAT else 'غير مفعّل (لا أسرار)'}\n\n")
    newk = {(a["sym"], a["type"]) for a in new}
    o.write("== كل الحالات المطابقة الآن:\n")
    for a in sorted(found, key=lambda a: (a["type"], -a["ratio"])):
        o.write(("[جديد] " if (a["sym"], a["type"]) in newk else "[مكرر قبل أقل من 12 ساعة] ") + fmt(a) + "\n\n")
    o.write("== حالة كل تنبيه الآن (الربح/الخسارة من سعر الدخول):\n")
    for r in [x for x in STATE["alerts"] if now - x["ts"] <= 7 * 86400][-45:]:
        try:
            q = status(r)
        except Exception as ex_:
            o.write(f"  {r['sym'][:-5]}: تعذر الحساب ({type(ex_).__name__})\n"); continue
        flag = "❌ الوقف ضُرب" if q["stop_hit"] else ("✅ " + ("3R" if q["t3"] else "2R" if q["t2"] else "1R" if q["t1"] else "") + " بلغ" if (q["t1"]) else "مفتوحة")
        mx = f" · ⚠️ إغلاق ساعتين تحت MA10 في {u3(q['ma_exit'][0])} عند {q['ma_exit'][1]:.6g}" if q["ma_exit"] else ""
        rr = f" · {q['R']:+.2f}R" if q["R"] is not None else ""
        o.write(f"  {u3(r['ts'])} {r['sym'][:-5]:8s} {NAME[r['type']][:12]}{' 4س' if r['type'] == 4 else ''} | دخول {r['price']:.6g} → الآن {q['cur']:.6g} = {q['pl']:+.2f}%{rr} | أعلى {q['hi']:+.1f}% · أدنى {q['lo']:+.1f}% | {flag}{mx}\n")
    o.write("\n")
    ev = [r for r in STATE["alerts"] if r.get("ev24")]
    o.write("== سجل أداء التنبيهات السابقة (ما حدث بعد 24 ساعة من كل تنبيه)\n")
    for t in (1, 2, 3, 4):
        x = [r["ev24"] for r in ev if r["type"] == t]
        if len(x) >= 3:
            ret = np.array([e["ret"] for e in x]); up = np.array([e["up"] for e in x]); dn = np.array([e["dn"] for e in x])
            sx = [e for e in x if "stopped" in e]
            extra = (f" · لمس الوقف {np.mean([e['stopped'] for e in sx])*100:.0f}% · بلغ 1R {np.mean([e['t1'] for e in sx])*100:.0f}% · 2R {np.mean([e['t2'] for e in sx])*100:.0f}% · 3R {np.mean([e['t3'] for e in sx])*100:.0f}% (n={len(sx)})") if len(sx) >= 3 else ""
            o.write(f"  {NAME[t]}: n={len(x)} · متوسط العائد {ret.mean():+.1f}% · موجب {np.mean(ret>0)*100:.0f}% · وسيط {np.median(ret):+.1f}% · أعلى صعود وسيط {np.median(up):+.1f}% · أسوأ تراجع وسيط {np.median(dn):+.1f}% · وصل +20% {np.mean(up>=20)*100:.0f}% · هبط -10% {np.mean(dn<=-10)*100:.0f}%{extra}\n")
        else:
            o.write(f"  {NAME[t]}: عدد التقييمات {len(x)} (يحتاج 3 على الأقل)\n")
    o.write(f"\nإجمالي التنبيهات المسجلة: {len(STATE['alerts'])}\n")
print(open("alerts.txt").read())
