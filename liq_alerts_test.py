"""Liquidity-entry condition on the scanner's logged alerts (alerts_snapshot.json). Outcome per alert: enter at logged price (+0.1% slip), exit at the logged stop if touched
(hourly lows after the alert), else at last close; also fixed 24h return. Costs 0.4% round trip."""
import json, time
import numpy as np
import liq_entry_trades as L

A = json.load(open("alerts_snapshot.json"))["alerts"]
now = int(time.time())
rows = []
for a in A:
    if now - a["ts"] < 6 * 3600:
        continue
    sym = a["sym"].replace("_USDT", "")
    f = L.feats(sym, a["ts"], a["price"])
    k = L.kl(sym, "Min60", a["ts"] - 3600, now)
    if not f or not k:
        continue
    T, H, Lo, C = k["time"], k["high"], k["low"], k["close"]
    j0 = next((i for i, t in enumerate(T) if t >= a["ts"]), None)
    if j0 is None:
        continue
    e = a["price"] * 1.001
    st = a.get("stop")
    ex = C[-1]
    for j in range(j0, len(T)):
        if st and Lo[j] <= st:
            ex = st; break
    pos = (ex * 0.999 / e - 1) * 100 - 0.2
    j24 = min(j0 + 24, len(T) - 1)
    p24 = (C[j24] * 0.999 / e - 1) * 100 - 0.2 if now - a["ts"] >= 24 * 3600 else None
    rows.append({"pos": pos, "p24": p24, "f": f, "type": a["type"], "ts": a["ts"], "sym": sym})
print(f"تنبيهات قابلة للقياس {len(rows)} (مر عليها 6 ساعات فأكثر)")
L.compare("تنبيهات الماسح (مع الوقف المسجل ثم السعر الحالي)", rows)
r24 = [dict(r, pos=r["p24"]) for r in rows if r["p24"] is not None]
L.compare("تنبيهات الماسح — عائد ثابت 24 ساعة (بلا وقف)", r24)
for t in (1, 2, 3):
    sub = [r for r in rows if r["type"] == t]
    if sub:
        print(f"\n== نوع {t}: n={len(sub)} متوسط {np.mean([r['pos'] for r in sub]):+.2f}% رابحة {np.mean([r['pos']>0 for r in sub])*100:.0f}% · مع سيولة {np.mean([r['pos'] for r in sub if r['f']['loose0']] or [np.nan]):+.2f}% (n={sum(r['f']['loose0'] for r in sub)})")
