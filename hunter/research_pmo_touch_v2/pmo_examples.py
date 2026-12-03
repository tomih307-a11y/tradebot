"""Example charts of actual phase-2 events (random, seeded, NOT cherry-picked): per event type 3 hits + 3 misses at the 24h horizon.
python3 pmo_examples.py EVENTS_DIR OUT_DIR --tf Hour4|Day1 [--per 3] [--types touch_up,touch_down,...]
Each chart: event-TF candles+PMO | 1D (or 4H) candles+PMO | 15m candles+PMO with PMO/Signal crossovers; dashed line = event bar close (everything right of it = what followed); title states the realised 24h move in the expected direction."""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pmo_lib as L, pmo_fetch as F
from pmo_charts import candles
ap = argparse.ArgumentParser(); ap.add_argument("events"); ap.add_argument("out"); ap.add_argument("--tf", default="Hour4"); ap.add_argument("--per", type=int, default=3); ap.add_argument("--types", default="touch_up,touch_down,cross_up,cross_down,turn_above,turn_below"); ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed)
def rd(f):
    try: return pd.read_csv(f)
    except Exception: return None
ev = pd.concat([x for x in (rd(f) for f in glob.glob(f"{a.events}/events/*.csv.gz")) if x is not None and len(x)], ignore_index=True)
ev = ev[(ev.tc > time.time() - 330 * 86400)]  # recent year only so that 15m data exists for the entry-timing panel
STEP = {"Hour4": 14400, "Day1": 86400}[a.tf]; idx = []
for tp in a.types.split(","):
    for lab, m in (("hit", ev.r24 > 0), ("miss", ev.r24 < 0)):
        pool = ev[(ev.type == tp) & m]
        if len(pool): idx += [(tp, lab, int(i)) for i in rng.choice(pool.index.values, min(a.per, len(pool)), replace=False)]
rows = []
for tp, lab, i in idx:
    r = ev.loc[i]; sym, tc = r.sym, int(r.tc)
    try:
        e_ = F.klines(sym, a.tf, tc - 260 * STEP - 120 * 86400 if a.tf == "Day1" else tc - 700 * STEP, tc + 4 * 86400)
        c_ = F.klines(sym, "Day1" if a.tf == "Hour4" else "Hour4", tc - 450 * 86400, tc + 4 * 86400)
        m15 = F.klines(sym, "Min15", tc - 6 * 86400, tc + 4 * 86400)
        fig, axs = plt.subplots(3, 2, figsize=(17, 11), gridspec_kw=dict(height_ratios=[2, 1.2, 1.4]))
        for col, (nm, d, lb) in enumerate(((a.tf, e_, 50 * STEP), ("1D" if a.tf == "Hour4" else "4H", c_, 70 * 86400 if a.tf == "Hour4" else 30 * 86400))):
            p, s = L.pmo(d.close.values); m = (d.time >= tc - lb) & (d.time <= tc + 4 * 86400); ii = np.where(m)[0]; dd = d.iloc[ii]; x = pd.to_datetime(dd.time, unit="s")
            candles(axs[0][col], dd, None); axs[1][col].plot(x, p[ii], label="PMO"); axs[1][col].plot(x, s[ii], label="Signal"); axs[1][col].axhline(0, color="k", lw=.8)
            for k in (0, 1): axs[k][col].axvline(pd.to_datetime(tc, unit="s"), color="k", ls="--"); axs[k][col].axvspan(pd.to_datetime(tc, unit="s"), pd.to_datetime(tc + 86400, unit="s"), color="gold", alpha=.15)
            axs[0][col].set_title(f"{sym} {nm} candles · PMO below"); axs[1][col].legend(fontsize=7)
        if len(m15) > 50:
            p15, s15 = L.pmo(m15.close.values); cr = L.cross_signal(p15, s15); x = pd.to_datetime(m15.time, unit="s")
            candles(axs[2][0], m15, None); axs[2][0].axvline(pd.to_datetime(tc, unit="s"), color="k", ls="--"); axs[2][0].set_title("15m price · ▲▼ PMO/Signal crossovers (entry-timing candidates)")
            for j in np.where(cr != 0)[0]: axs[2][0].scatter(x.iloc[j], m15.close.iloc[j], marker="^" if cr[j] > 0 else "v", color="#06d6a0" if cr[j] > 0 else "#d62828", s=24, zorder=5)
            axs[2][1].plot(x, p15, label="PMO 15m"); axs[2][1].plot(x, s15, label="Signal 15m"); axs[2][1].axhline(0, color="k", lw=.8); axs[2][1].axvline(pd.to_datetime(tc, unit="s"), color="k", ls="--"); axs[2][1].legend(fontsize=7)
        fig.suptitle(f"{tp} [{lab.upper()}] {sym} · event bar closed {pd.to_datetime(tc, unit='s')} UTC · 24h move in expected direction {r.r24*100:+.2f}% · baseline same-month mean {r.b_r24*100:+.2f}% · MFE72 {r.mfe72*100:.1f}% MAE72 {r.mae72*100:.1f}%", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, .96]); fn = f"{a.out}/{tp}_{lab}_{sym}_{tc}.png"; fig.savefig(fn, dpi=70); plt.close(fig)
        rows.append(dict(type=tp, outcome=lab, sym=sym, tc=tc, tc_utc=str(pd.to_datetime(tc, unit="s")), r24_pct=r.r24 * 100, base_r24_pct=r.b_r24 * 100, mfe72_pct=r.mfe72 * 100, mae72_pct=r.mae72 * 100, file=os.path.basename(fn)))
        print("ok", fn, flush=True)
    except Exception as ex: print("FAIL", tp, lab, sym, type(ex).__name__, ex, flush=True)
pd.DataFrame(rows).to_csv(f"{a.out}/index.csv", index=False)
