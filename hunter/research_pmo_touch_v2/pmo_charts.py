"""Phase-1 visual tool. python3 pmo_charts.py DATADIR OUTDIR SYM... ; PMO params from env PMO_LEN1/LEN2/SIG (default 35/20/10) -- UNVERIFIED vs user's indicator.
Per symbol: (1) overview 1D chart (candles + PMO + signal + zero line + event markers); (2) event panels (1D | 4H | 15m) for a seeded non-cherry-picked sample per event type
 plus the best/worst 3-day outcomes; panels end at event time + 3d with a vertical line at the event close (everything right of it is 'what followed', shown for review only)."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pmo_lib as L
P = dict(len1=int(os.environ.get("PMO_LEN1", 35)), len2=int(os.environ.get("PMO_LEN2", 20)), sig=int(os.environ.get("PMO_SIG", 10)), variant=os.environ.get("PMO_VARIANT", "tv"))
A, B_, K = float(os.environ.get("PMO_A", .25)), float(os.environ.get("PMO_B", .08)), 5
COL = {"approach_up": "#2a9d8f", "touch_up": "#06d6a0", "cross_up": "#118ab2", "turn_below": "#8ecae6", "approach_down": "#e76f51", "touch_down": "#d62828", "cross_down": "#9b2226", "turn_above": "#f4a261"}
STEP = dict(Min15=900, Min60=3600, Hour4=14400, Day1=86400)
def load(d, sym, itv):
    f = f"{d}/{sym}_{itv}.csv"; return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
def candles(ax, d, t):
    x = pd.to_datetime(d.time, unit="s"); w = (x.iloc[1] - x.iloc[0]) * 0.7 if len(x) > 1 else pd.Timedelta(hours=1)
    up = d.close >= d.open; ax.vlines(x, d.low, d.high, color=np.where(up, "#2a9d8f", "#d62828"), lw=.7)
    ax.bar(x, (d.close - d.open).abs().clip(lower=1e-12), bottom=np.minimum(d.open, d.close), width=w, color=np.where(up, "#2a9d8f", "#d62828"))
def pmo_panel(ax, d, until=None):
    p, s = L.pmo(d.close.values, **P); x = pd.to_datetime(d.time, unit="s"); ax.plot(x, p, lw=1.1, label="PMO"); ax.plot(x, s, lw=.9, label="Signal"); ax.axhline(0, color="k", lw=.8); return p, s
def overview(d1, ev, sym, out):
    p, s = L.pmo(d1.close.values, **P); fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.4]))
    candles(a1, d1, None); x = pd.to_datetime(d1.time, unit="s"); a1.set_yscale("log"); a1.set_title(f"{sym} 1D — PMO({P['len1']},{P['len2']},{P['sig']}) UNVERIFIED definition · markers at event bar close")
    a2.plot(x, p, lw=1.2, label="PMO"); a2.plot(x, s, lw=.9, label="Signal"); a2.axhline(0, color="k", lw=.9)
    for e in ev:
        a2.scatter(x.iloc[e["i"]], p[e["i"]], s=28 if "cross" not in e["type"] else 40, color=COL[e["type"]], zorder=5, marker={"approach": "o", "touch": "D", "cross": "X", "turn": "v"}[e["type"].split("_")[0]])
        a1.axvline(x.iloc[e["i"]], color=COL[e["type"]], alpha=.12, lw=1)
    h = [plt.Line2D([], [], marker="o", ls="", color=c, label=t) for t, c in COL.items()]; a2.legend(handles=h + a2.get_legend_handles_labels()[0], ncol=5, fontsize=7, loc="upper left")
    plt.tight_layout(); fig.savefig(out, dpi=90); plt.close(fig)
def panel(sym, e, d1, d4, d15, out):
    t0 = d1.time.iloc[e["i"]] + 86400  # event known at close of that 1D bar
    fig, axs = plt.subplots(3, 2, figsize=(16, 10), gridspec_kw=dict(height_ratios=[2, 1.2, 1.2]))
    for col, (name, d, lb, fw) in enumerate((("1D", d1, 120 * 86400, 12 * 86400),)):
        pass
    cfg = [("1D", d1, 150 * 86400, 12 * 86400), ("4H", d4, 40 * 86400, 12 * 86400)]
    for k, (nm, d, lb, fw) in enumerate(cfg):
        if d.empty: continue
        m = (d.time >= t0 - lb) & (d.time <= t0 + fw); full_p, full_s = L.pmo(d.close.values, **P); idx = np.where(m)[0]
        if len(idx) < 5: continue
        dd = d.iloc[idx]; x = pd.to_datetime(dd.time, unit="s"); candles(axs[0][k], dd, None); axs[0][k].axvline(pd.to_datetime(t0, unit="s"), color="k", ls="--"); axs[0][k].set_title(f"{sym} {nm} · {e['type']} @ {pd.to_datetime(t0, unit='s')} UTC (right of dashed line = what followed)")
        axs[1][k].plot(x, full_p[idx], label="PMO"); axs[1][k].plot(x, full_s[idx], label="Signal"); axs[1][k].axhline(0, color="k", lw=.8); axs[1][k].axvline(pd.to_datetime(t0, unit="s"), color="k", ls="--")
    if not d15.empty:
        m = (d15.time >= t0 - 10 * 86400) & (d15.time <= t0 + 6 * 86400); idx = np.where(m)[0]
        if len(idx) > 20:
            p15, s15 = L.pmo(d15.close.values, **P); cr = L.cross_signal(p15, s15); dd = d15.iloc[idx]; x = pd.to_datetime(dd.time, unit="s")
            candles(axs[2][0], dd, None); axs[2][0].axvline(pd.to_datetime(t0, unit="s"), color="k", ls="--"); axs[2][0].set_title("15m price · ▲▼ = PMO/Signal crossovers (entry-timing candidates)")
            for j in idx:
                if cr[j] != 0: axs[2][0].scatter(pd.to_datetime(d15.time.iloc[j], unit="s"), d15.close.iloc[j], marker="^" if cr[j] > 0 else "v", color="#06d6a0" if cr[j] > 0 else "#d62828", s=26, zorder=5)
            axs[2][1].plot(x, p15[idx], label="PMO 15m"); axs[2][1].plot(x, s15[idx], label="Signal 15m"); axs[2][1].axhline(0, color="k", lw=.8); axs[2][1].axvline(pd.to_datetime(t0, unit="s"), color="k", ls="--"); axs[2][1].legend(fontsize=7)
    plt.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)
def outcome(d1, e):
    i = e["i"]; c = d1.close.values
    return (c[min(i + 3, len(c) - 1)] / c[i] - 1) if i + 3 < len(c) else np.nan
if __name__ == "__main__":
    data, out = sys.argv[1:3]; syms = sys.argv[3:]; os.makedirs(out, exist_ok=True); summary = []; rng = np.random.default_rng(7)
    for sym in syms:
        d1, d4, d15 = load(data, sym, "Day1"), load(data, sym, "Hour4"), load(data, sym, "Min15")
        if len(d1) < 400: print(sym, "1D too short", len(d1)); continue
        p, s = L.pmo(d1.close.values, **P); ev = L.detect_events(p, A, B_, K); overview(d1, ev, sym, f"{out}/{sym}_1D_overview.png")
        cnt = pd.Series([e["type"] for e in ev]).value_counts().to_dict(); summary.append(dict(sym=sym, bars_1d=len(d1), first=int(d1.time.iloc[0]), events=cnt)); print(sym, cnt)
        for tp in sorted(set(e["type"] for e in ev)):
            es = [e for e in ev if e["type"] == tp]; pick = list(rng.choice(len(es), min(2, len(es)), replace=False)); oc = [outcome(d1, e) for e in es]
            ok = [j for j, v in enumerate(oc) if not np.isnan(v)]
            if ok:
                best = max(ok, key=lambda j: oc[j]); worst = min(ok, key=lambda j: oc[j]); pick += [best, worst]
            for n, j in enumerate(dict.fromkeys(pick)): panel(sym, es[j], d1, d4, d15, f"{out}/{sym}_{tp}_{n}.png")
    json.dump(dict(params=P, a=A, b=B_, k=K, summary=summary), open(f"{out}/phase1_summary.json", "w"), indent=1, default=str)
