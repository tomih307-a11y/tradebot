"""Seeded example charts for PMO 4/20/10 vs 35/20/10. Usage: pmo_new_charts.py INDIR OUTDIR [--final] [--synthetic] [--per N]
Categories (never successes only): trade_win, trade_loss, s4_before_s35, s4_early_false, s35_better. Selection = random with fixed seed from dev+val rows (plus final only with --final)."""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_reversal"))
import pmo_new as N, pmo_lib as L, rev_stats as RS
FINAL = "--final" in sys.argv; SYN = "--synthetic" in sys.argv; args = [a for a in sys.argv[1:] if not a.startswith("--")]; IN, OUT = args[0], args[1]; os.makedirs(OUT, exist_ok=True)
PER = ["dev", "val"] + (["final"] if FINAL else []); PERN = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 4; SEED = 20261203
def rd(nm):
    dfs = [pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(f"{IN}/{nm}/*.csv.gz")) if os.path.getsize(f) > 50]; dfs = [d for d in dfs if len(d)]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
rng = np.random.default_rng(SEED); ev, pv, tr = rd("events"), rd("pivots"), rd("trades")
tr = tr[tr.status == "ok"].copy(); tr["window"] = tr.sig_time.map(N.st_window); tr = tr[tr.window.isin(PER)]; ev = ev[ev.period.isin(PER)]; pv = pv[pv.period.isin(PER)]
RS.add_r(tr, RS.PRIMARY); tr["R"] = tr[f"R_{RS.PRIMARY}"]
sel = []
def pick(df, k): return df.iloc[rng.choice(len(df), min(k, len(df)), replace=False)] if len(df) else df
at = tr[(tr.setting == "s4") & (tr.fam == "AT") & (tr.scen.isin(["A", "B"]))]
for r in pick(at[at.R > 0], PERN).itertuples(): sel.append(("trade_win", "trade", r._asdict()))
for r in pick(at[at.R <= 0], PERN).itertuples(): sel.append(("trade_loss", "trade", r._asdict()))
L_ = []
for base in ("approach", "touch", "cross"):
    a, b = pv[f"lead_s35_{base}"], pv[f"lead_s4_{base}"]; d = pv[a.notna() & b.notna()].copy(); d["base"] = base; d["l35"] = d[f"lead_s35_{base}"]; d["l4"] = d[f"lead_s4_{base}"]; L_.append(d)
L_ = pd.concat(L_) if L_ else pd.DataFrame()
if len(L_):
    for r in pick(L_[L_.l4 < L_.l35 - 1], PERN).itertuples(): sel.append(("s4_before_s35", "pivot", r._asdict()))
    for r in pick(L_[L_.l35 < L_.l4 - 1], PERN).itertuples(): sel.append(("s35_better", "pivot", r._asdict()))
e4 = ev[(ev.setting == "s4") & ev.base.isin(["approach", "touch"]) & (ev.correct == 0) & (ev.r24 < 0)]
for r in pick(e4, PERN).itertuples(): sel.append(("s4_early_false", "event", r._asdict()))
cache = {}
def data(sym):
    if sym not in cache:
        ld = N.synth_loader() if SYN else N.load_api; cache[sym] = ld(sym)
    return cache[sym]
def candles(ax, t, o, h, l, c):
    x = np.arange(len(t)); up = c >= o; ax.vlines(x, l, h, color="#888", lw=.6); ax.bar(x, np.abs(c - o), bottom=np.minimum(o, c), color=np.where(up, "#2a9d8f", "#d62728"), width=.7); return x
idx_rows = []
for k, (cat, kind, r) in enumerate(sel):
    sym = r["sym"]; d1, d4, h1, m15 = data(sym); fn = f"{cat}_{k:02d}_{sym}.png"
    try:
        if kind == "trade":
            t = m15.time.values; j = int(np.searchsorted(t, r["entry_time"])); lo, hi = max(0, j - 160), min(len(t), j + 130)
            fig, axs = plt.subplots(3, 1, figsize=(12, 9), gridspec_kw=dict(height_ratios=[3, 1.3, 1.3]), sharex=True); x = candles(axs[0], t[lo:hi], *(m15[q].values[lo:hi] for q in ("open", "high", "low", "close")))
            stop = r["entry"] * (1 - r["dir"] * r["rf"]); tp = r["entry"] * (1 + r["dir"] * 2 * r["rf"]); ja = int(np.searchsorted(t, r["t_alert"])) - lo
            for y, cl, nm in ((r["entry"], "k", "entry"), (stop, "r", "stop"), (tp, "g", "TP 2R")): axs[0].axhline(y, color=cl, lw=.8, ls="--")
            axs[0].axvline(j - lo, color="b", lw=.8); axs[0].axvline(ja, color="orange", lw=1, ls=":"); axs[0].set_title(f"{sym} {'LONG' if r['dir']==1 else 'SHORT'} {r['setting']} scen {r['scen']} alert={r['alert_type']}@{r['alert_tf']} | net R={r['R']:.2f} MFE72={r['mfe72_r']:.1f}R MAE72={r['mae72_r']:.1f}R | exit {r['tags']}", fontsize=9)
            for q, (ax, (nm, l1)) in enumerate(zip(axs[1:], (("PMO s35", 35), ("PMO s4", 4)))):
                P, S = L.pmo(m15.close.values, len1=l1); ax.plot(x, P[lo:hi], label="PMO"); ax.plot(x, S[lo:hi], label="Signal"); ax.axhline(0, color="k", lw=.5); ax.axvline(j - lo, color="b", lw=.8); ax.set_ylabel(nm); ax.axvline(ja, color="orange", lw=1, ls=":")
            when = int(r["sig_time"])
        else:
            tf = r["tf"]; d = d1 if tf == "Day1" else d4; t = d.time.values; stp = N.STEP[tf]; tt = r["p_time"] if kind == "pivot" else r["tc"] - stp; i0 = int(np.searchsorted(t, tt)); lo, hi = max(0, i0 - 70), min(len(t), i0 + 35)
            fig, axs = plt.subplots(3, 1, figsize=(12, 9), gridspec_kw=dict(height_ratios=[3, 1.3, 1.3]), sharex=True); x = candles(axs[0], t[lo:hi], *(d[q].values[lo:hi] for q in ("open", "high", "low", "close")))
            axs[0].axvline(i0 - lo, color="b", lw=1, ls="--")
            for ax, (nm, s_, l1) in zip(axs[1:], (("PMO s35", "s35", 35), ("PMO s4", "s4", 4))):
                T = N.htf(d, l1); ax.plot(x, T["P"][lo:hi], label="PMO"); ax.plot(x, T["S"][lo:hi], label="Signal"); ax.axhline(0, color="k", lw=.5); ax.set_ylabel(nm); ax.axvline(i0 - lo, color="b", lw=1, ls="--")
                for ei, ty, dr in T["ev"]:
                    if lo <= ei < hi and (kind != "pivot" or N.base_of(ty) == r["base"]) and (kind != "event" or (s_ == "s4" and ty == r["type"] and ei == i0)): ax.scatter([ei - lo], [T["P"][ei]], color="green" if dr > 0 else "red", s=40, zorder=5)
            axs[0].set_title(f"{sym} {tf} " + (f"pivot {'LOW' if r['dir']==1 else 'HIGH'} (blue dashed) | {r['base']}: s35 lead {r['l35']:+.0f} bars vs s4 lead {r['l4']:+.0f}" if kind == "pivot" else f"s4 {r['type']} (false alert, blue dashed) | next-24h move {r['r24']*100:+.1f}%"), fontsize=9); when = int(tt)
        axs[-1].set_xticks([]); plt.tight_layout(); plt.savefig(f"{OUT}/{fn}", dpi=75); plt.close()
        idx_rows.append(dict(category=cat, file=fn, sym=sym, kind=kind, time_utc=pd.to_datetime(when, unit="s").strftime("%Y-%m-%d %H:%M"), data=json.dumps({a: (None if (isinstance(b, float) and np.isnan(b)) else b) for a, b in r.items() if a != "Index"}, default=str)))
    except Exception as ex: print("chart failed", fn, type(ex).__name__, ex)
pd.DataFrame(idx_rows).to_csv(f"{OUT}/index.csv", index=False); print(len(idx_rows), "charts"); print(pd.DataFrame(idx_rows).groupby("category").size().to_dict() if idx_rows else {})
