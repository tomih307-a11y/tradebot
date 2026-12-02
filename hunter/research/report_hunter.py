"""Builds the Crypto Hunter research tables from the frozen run (final block), the clean older-data OOS run, and the analysis outputs. Read-only."""
import json, os
import numpy as np
import pandas as pd
import run_hunter as R
from stats import metrics, cluster_ci, mdd

RES = "results"; pd.set_option("display.width", 250)
fz = json.load(open("config_frozen.json"))
fa = pd.read_csv(f"{RES}/trades_frozen_all.csv.gz", low_memory=False); sg = pd.read_csv(f"{RES}/signals_frozen_all.csv.gz", low_memory=False); ct = pd.read_csv(f"{RES}/controls.csv")
ot = pd.read_csv(f"{RES}/old_trades.csv.gz", low_memory=False); oc = pd.read_csv(f"{RES}/old_controls.csv")
for d in (fa, ot): d["coin"] = d["sym"].str.split("#").str[0]
DAYS = dict(dev=(R.CUT1 - R.MARGIN * 3600 - R.T0) / 86400, val=(R.CUT2 - R.CUT1 - R.MARGIN * 3600) / 86400, final=(R.T1 - R.CUT2) / 86400, old=(ot.t_entry.max() - ot.t_entry.min()) / 86400)
md_ = lambda df, d=3: ("(لا بيانات)" if df is None or len(df) == 0 else "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join(["---"] * len(df.columns)) + "|\n" + "\n".join("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v)) for v in r) + " |" for r in df.values))
wk = lambda df: pd.to_datetime(df["t_entry"], unit="s").dt.strftime("%G-%V")


def pf(R_):
    w, l = R_[R_ > 0].sum(), abs(R_[R_ <= 0].sum()); return w / l if l else float("inf")


def portfolio(tr, risk=0.02, maxpos=5, maxrisk=0.08, maxlev=5.0):
    """sequential account simulation: 2% of CURRENT equity risked per trade, size from the stop distance, leverage capped (so leverage never raises the risk), max concurrent positions and max total open risk"""
    ev = tr.sort_values("t_entry"); eq, peak, mdd_, open_, taken, skipped = 1.0, 1.0, 0.0, [], 0, 0
    for _, r in ev.iterrows():
        done = [x for x in open_ if x[0] <= r.t_entry]
        open_ = [x for x in open_ if x[0] > r.t_entry]
        for te, rk, pnl in done: eq += pnl
        peak = max(peak, eq); mdd_ = max(mdd_, 1 - eq / peak)
        frac = r.risk_pct / 100; rk = min(risk, maxlev * frac)
        if len(open_) >= maxpos or sum(x[1] for x in open_) + rk > maxrisk: skipped += 1; continue
        open_.append((r.t_exit, rk, eq * rk * r.R)); taken += 1
    for te, rk, pnl in sorted(open_): eq += pnl; peak = max(peak, eq); mdd_ = max(mdd_, 1 - eq / peak)
    return dict(trades_taken=taken, skipped=skipped, final_equity=eq, return_pct=(eq - 1) * 100, max_dd_pct=mdd_ * 100)


tabs, acc_rows, cost_rows, port_rows, mon_rows, reg_rows, coin_rows, wl_rows, cc_rows = [], [], [], [], [], [], [], [], []
btc = pd.read_csv("/dev/null") if False else None
import hcommon as C
bt = C.load_btc(); bd = pd.DataFrame({"t": bt[0], "c": bt[1]})
def regime(t, bt=bt):
    k = np.searchsorted(bt[0], t) - 1
    if k < 24 * 30: return "?"
    r = bt[1][k] / bt[1][k - 24 * 30] - 1; return "صاعد" if r > 0.08 else "هابط" if r < -0.08 else "جانبي"
oldbtc = pd.read_csv("/home/user/tradebot/export/old/data_old/1h/BTC_USDT.csv.gz"); obt = (oldbtc.time.values.astype(float), oldbtc.close.values.astype(float))
for m, c in fz["models"].items():
    v, x = c["variant"], c["exit"]
    for lab, vv in [("frozen", v)] + [(f"neighbour", nb) for nb in c["neighbours"]]:
        for w in ("dev", "val", "final"):
            t = fa[(fa.variant == vv) & (fa.exit == x) & (fa.window == w)]
            if len(t) == 0: continue
            met = metrics(t, DAYS[w], int((sg[(sg.variant == vv) & (sg.window == w)].shape[0]))); met.update(model=m, variant=vv, role=lab, exit=x, window=w, avg_hours=t.hours.mean()); tabs.append(met)
    # old-period (clean OOS) rows for B frozen and the A proxy
    for vv in ([v] if m == "B" else [v.replace("T15", "T0"), v.replace("T15", "T2")]):
        t = ot[(ot.variant == vv) & (ot.exit == x)]
        if len(t): met = metrics(t, DAYS["old"], None); met.update(model=m, variant=vv + (" (proxy)" if m == "A" else ""), role="old-OOS", exit=x, window="old 2022-04→2025-06", avg_hours=t.hours.mean()); tabs.append(met)
comp = pd.DataFrame(tabs); comp.to_csv(f"{RES}/comparison.csv", index=False)
cols = ["model", "variant", "role", "exit", "window", "n_signals", "n_trades", "win", "avg_win_R", "avg_loss_R", "exp_R", "ci_lo", "ci_hi", "exp_pct", "pf", "mdd_R", "sharpe_m", "sharpe_w", "reach1", "reach2", "reach3", "avg_hours", "fee_pct", "slip_pct", "fund_pct", "gross_pct", "risk_pct", "signals_per_day", "trades_per_day"]
comp = comp[[k for k in cols if k in comp.columns]]

for m, c in fz["models"].items():
    v, x = c["variant"], c["exit"]
    t = fa[(fa.variant == v) & (fa.exit == x) & (fa.window == "final")].sort_values("t_exit"); to = ot[(ot.variant == (v if m == "B" else v.replace("T15", "T0"))) & (ot.exit == x)]
    cf = ct[(ct.variant == v) & (ct.exit == x) & (ct.window == "final")]
    for lab, tt, cc in (("نهائي 2026", t, cf), ("قديم 2022–2025 (OOS نظيف)", to, oc[(oc.variant == (v if m == "B" else v.replace("T15", "T0"))) & (oc.exit == x)])):
        if len(cc) >= 20:
            d = (cc.R_signal - cc.R_ctrl); cd = cc.assign(t_entry=cc.t_entry, coin=cc.sym.str.split("#").str[0]); lo, hi = cluster_ci(d.values, wk(cd), cd.coin)
            cc_rows.append(dict(model=m, period=lab, n=len(cc), signal_R=cc.R_signal.mean(), matched_random_R=cc.R_ctrl.mean(), diff=d.mean(), ci=f"{lo:+.2f}..{hi:+.2f}", pf_signal=pf(cc.R_signal.values), pf_random=pf(cc.R_ctrl.values)))
    if len(t) == 0: continue
    met = metrics(t, DAYS["final"]); half = len(t) // 2; h1, h2 = t.iloc[:half].R.mean(), t.iloc[half:].R.mean()
    no5 = np.sort(t.R.values)[:-5].mean() if len(t) > 5 else np.nan; top5 = t.groupby("coin").R.sum().sort_values(ascending=False).index[:5]; noc = t[~t.coin.isin(top5)].R.mean() if t.coin.nunique() > 5 else np.nan
    mo = pd.to_datetime(t.t_entry, unit="s").dt.strftime("%Y-%m"); bm = t.groupby(mo).R.sum().idxmax(); nom = t[mo != bm].R.mean()
    nb = [fa[(fa.variant == n_) & (fa.exit == x) & (fa.window == "final")].R.mean() for n_ in c["neighbours"]]
    pfc = pf(cf.R_ctrl.values) if len(cf) else np.nan
    pf_ = met["pf"]; port = portfolio(t)
    ck = {"توقع>0 وCI>0": met["exp_R"] > 0 and met["ci_lo"] > 0, "PF>1.2 وأفضل من العشوائي": pf_ > 1.2 and pf_ > (pfc if not np.isnan(pfc) else 0), "OOS قديم نظيف موجب": (to.R.mean() > 0) if len(to) else False,
          "n≥100": len(t) >= 100, "R/أقصى تراجع≥1.5 وMDD حساب≤25%": bool((met["total_R"] / met["mdd_R"] >= 1.5 if met["mdd_R"] > 0 else False) and port["max_dd_pct"] <= 25), "بدون أفضل 5 عملات>0": bool(noc > 0),
          "بدون أفضل شهر>0": bool(nom > 0), "الجيران موجبان": all(b > 0 for b in nb), "موجب عند تكلفة 1.5×": t["R_1.5"].mean() > 0}
    acc_rows.append(dict(model=m, variant=v, exit=x, n_final=len(t), exp_R=met["exp_R"], ci=f"{met['ci_lo']:+.2f}..{met['ci_hi']:+.2f}", pf=pf_, pf_random=pfc, h1=h1, h2=h2, no_top5_trades=no5, no_top5_coins=noc, no_best_month=nom, neighbours=" / ".join(f"{b:+.3f}" for b in nb),
                         old_OOS_R=to.R.mean() if len(to) else np.nan, R_1_5x=t["R_1.5"].mean(), R_2x=t["R_2.0"].mean(), R_legacy=t["R_legacy"].mean(), passed=sum(ck.values()), of=len(ck), verdict="✅ مقبول" if all(ck.values()) else "❌ مرفوض", **{k: ("✅" if vv else "❌") for k, vv in ck.items()}))
    for lab, tt in (("نهائي 2026", t), ("قديم 2022–2025", to)):
        if len(tt): cost_rows.append(dict(model=m, period=lab, n=len(tt), R_api_1x=tt["R_1.0"].mean(), R_1_5x=tt["R_1.5"].mean(), R_2x=tt["R_2.0"].mean(), R_legacy=tt["R_legacy"].mean(), gross_pct=tt.gross.mean(), fee_pct=tt.fee.mean(), slip_pct=tt.slip.mean(), fund_pct=tt.fund.mean()))
        if len(tt): port_rows.append(dict(model=m, period=lab, **portfolio(tt)))
    # months / regimes / coins (final + dev + val frozen trades)
    allt = fa[(fa.variant == v) & (fa.exit == x)].copy(); allt["month"] = pd.to_datetime(allt.t_entry, unit="s").dt.strftime("%Y-%m"); allt["reg"] = allt.t_entry.map(regime)
    for k, g in allt.groupby("month"): mon_rows.append(dict(model=m, month=k, n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100, total_R=g.R.sum()))
    for k, g in allt.groupby("reg"): reg_rows.append(dict(model=m, regime=k, period="2026 (dev+val+final)", n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100))
    ow = ot[(ot.variant == (v if m == "B" else v.replace("T15", "T0"))) & (ot.exit == x)].copy(); ow["reg"] = ow.t_entry.map(lambda t_: regime(t_, obt))
    for k, g in ow.groupby("reg"): reg_rows.append(dict(model=m, regime=k, period="قديم 2022–2025", n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100))
    cg = t.groupby("coin").R.agg(["count", "mean", "sum"]); cg5 = cg[cg["count"] >= 5]
    coin_rows.append(dict(model=m, coins_traded=len(cg), coins_ge5=len(cg5), coins_positive=int((cg5["sum"] > 0).sum()), worst3=", ".join(f"{i[:-5]}({r['sum']:+.1f}R)" for i, r in cg5.sort_values("sum").head(3).iterrows()), best3=", ".join(f"{i[:-5]}({r['sum']:+.1f}R)" for i, r in cg5.sort_values("sum").tail(3).iterrows())))
    # winners vs losers
    pool = pd.concat([allt.assign(src="2026"), ow.assign(src="old")]); feats = [k for k in ("rng", "clv", "rv", "vdry_ratio", "atr_rank", "bb_rank", "rs24", "depth", "vs_ratio", "vr_ratio", "wick", "speed", "lag_h", "runup_6", "risk_pct", "hours", "mae_R", "mfe_R") if k in pool.columns and pool[k].notna().any()]
    win_, los_ = pool[pool.R > 0], pool[pool.R <= 0]
    for k in feats: wl_rows.append(dict(model=m, feature=k, winners_mean=win_[k].mean(), losers_mean=los_[k].mean(), n_win=len(win_), n_lose=len(los_)))
acc = pd.DataFrame(acc_rows); acc.to_csv(f"{RES}/acceptance_final.csv", index=False)
tables = dict(comp=comp, acc=acc, cost=pd.DataFrame(cost_rows), port=pd.DataFrame(port_rows), mon=pd.DataFrame(mon_rows), reg=pd.DataFrame(reg_rows), coin=pd.DataFrame(coin_rows), wl=pd.DataFrame(wl_rows), cc=pd.DataFrame(cc_rows))
for k, v_ in tables.items(): v_.to_csv(f"{RES}/tbl_{k}.csv", index=False)
out = ["# جداول النتائج (آلية)\n"] + [f"\n## {k}\n\n" + md_(v_) for k, v_ in tables.items()]
open(f"{RES}/TABLES.md", "w").write("\n".join(out)); print("\n".join(out)[:12000])
