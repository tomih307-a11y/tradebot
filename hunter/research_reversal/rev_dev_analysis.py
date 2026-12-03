"""PHASE 1 analysis (development + validation only). python3 rev_dev_analysis.py DATA_ROOT OUTDIR [universe=primary]
Produces: cells table (144 cells x window x slippage), Holm-adjusted p-values, per-TF frozen cell (validation, n_val>=100) -> config_frozen_reversal.json, walk-forward, signal-capture lift."""
import json, sys, os
import numpy as np
import pandas as pd
import rev_stats as S

root, out = sys.argv[1], sys.argv[2]; univ = sys.argv[3] if len(sys.argv) > 3 else "primary"
os.makedirs(out, exist_ok=True); U_ = json.load(open(f"{root}/universe.json")); syms = set(U_[univ]); rows, lift, frozen, wfrows = [], [], {"cells": {}}, []
for tf in ("Min15", "Min5"):
    raw = S.load(root, "dev", tf, syms)
    if raw.empty: print("no data", tf); continue
    df, ok = S.prep(raw)
    for s in S.SLIPS: S.add_r(df, s)
    print(tf, "rows", len(df), "valid trades", int(ok.sum()), df.status.value_counts().to_dict())
    tr = df[ok & df.window.isin(["dev", "val"])].copy()
    for c in S.CELLS:
        m = S.cell_mask(tr, c)
        for w in ("dev", "val"):
            sub = tr[m & (tr.window == w).values]
            for s in S.SLIPS:
                st = S.cell_stats(sub, s, boot=(s == S.PRIMARY)); st.update(tf=tf, cell=S.cname(c), T=c[0], R=c[1], N=c[2], window=w, slip=s); rows.append(st)
    cs = pd.DataFrame(rows); cs = cs[cs.tf == tf]
    # Holm over all cells of this TF on dev+val pooled (primary slippage)
    pooled = []
    for c in S.CELLS:
        sub = tr[S.cell_mask(tr, c)]; st = S.cell_stats(sub, S.PRIMARY); st.update(tf=tf, cell=S.cname(c), window="dev+val", slip=S.PRIMARY); pooled.append(st)
    pooled = pd.DataFrame(pooled); pooled["p_holm"] = S.holm(pooled.p_le0.fillna(1.0).values); pooled.to_csv(f"{out}/cells_pooled_{tf}.csv", index=False)
    # frozen cell: best validation expectancy at the primary slippage with n_val >= 100
    v = cs[(cs.window == "val") & (cs.slip == S.PRIMARY) & (cs.n >= 100)].sort_values("exp_R", ascending=False)
    base = cs[(cs.window == "val") & (cs.slip == S.PRIMARY) & (cs.cell == "T0_R0_N0")]
    frozen["cells"][tf] = dict(frozen=(v.iloc[0].cell if len(v) else None), frozen_val_exp_R=(float(v.iloc[0].exp_R) if len(v) else None), frozen_val_n=(int(v.iloc[0].n) if len(v) else None), baseline="T0_R0_N0", baseline_val_exp_R=(float(base.iloc[0].exp_R) if len(base) else None), n_cells_with_n100=int(len(v)))
    # signal capture (valid trades): share whose 24h favourable excursion reached +5/10/20% vs the matched random entries
    for lab, m in (("base T0_R0_N0", S.cell_mask(tr, (0, 0, 0))),):
        sub = tr[m]
        for x, col in ((0.05, "ctrl_hit5"), (0.10, "ctrl_hit10"), (0.20, "ctrl_hit20")):
            lift.append(dict(tf=tf, set=lab, threshold=x, signals=len(sub), signal_rate=float((sub.mfe24 >= x).mean() * 100), control_rate=float(sub[col].mean() * 100), lift=float((sub.mfe24 >= x).mean() / max(sub[col].mean(), 1e-9)),
                             long_rate=float((sub[sub.dir == 1].mfe24 >= x).mean() * 100), short_rate=float((sub[sub.dir == -1].mfe24 >= x).mean() * 100)))
    # walk-forward monthly (expanding selection among the 72 cells, >=4 prior months, n>=100)
    tr["m"] = pd.to_datetime(tr.sig_time, unit="s").dt.strftime("%Y-%m"); months = sorted(tr.m.unique()); picks = []
    for i, mo in enumerate(months):
        if i < 4: continue
        prior = tr[tr.m.isin(months[:i])]; best = None
        for c in S.CELLS:
            pm = prior[S.cell_mask(prior, c)]
            if len(pm) >= 100 and (best is None or pm[f"R_{S.PRIMARY}"].mean() > best[0]): best = (pm[f"R_{S.PRIMARY}"].mean(), c)
        if best:
            cur = tr[(tr.m == mo) & S.cell_mask(tr, best[1])]
            if len(cur): wfrows.append(cur.assign(pick=S.cname(best[1])))
    if wfrows:
        wf = pd.concat([w for w in wfrows if w.tf.iloc[0] == tf]) if any(w.tf.iloc[0] == tf for w in wfrows) else pd.DataFrame()
        if len(wf) >= 20:
            lo, hi, p = S.cluster_boot(wf[f"R_{S.PRIMARY}"].values, wf.week.values, wf.sym.values); base_all = tr[tr.m.isin(months[4:]) & S.cell_mask(tr, (0, 0, 0))][f"R_{S.PRIMARY}"].mean()
            frozen["cells"][tf]["walk_forward"] = dict(months=int(wf.m.nunique()), trades=int(len(wf)), exp_R=float(wf[f"R_{S.PRIMARY}"].mean()), ci=[float(lo), float(hi)], baseline_all_signals_exp_R=float(base_all))
    # exclusion accounting
    df.groupby(["status"]).size().rename("n").to_csv(f"{out}/status_{tf}.csv")
pd.DataFrame(rows).to_csv(f"{out}/cells_by_window.csv", index=False); pd.DataFrame(lift).to_csv(f"{out}/signal_capture_lift.csv", index=False)
frozen["freeze_utc"] = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"); json.dump(frozen, open(f"{out}/config_frozen_reversal.json", "w"), indent=1); print(json.dumps(frozen, indent=1))
