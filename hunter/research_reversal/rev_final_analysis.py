"""FINAL block analysis (run ONCE, after the frozen config exists). python3 rev_final_analysis.py DATA_ROOT OUTDIR FROZEN_JSON [universe=primary]
Only the frozen cell of each timeframe and the baseline cell T0_R0_N0 are evaluated; nothing is selected here."""
import json, os, sys
import numpy as np
import pandas as pd
import rev_stats as S

root, out, fz_path = sys.argv[1:4]; univ = sys.argv[4] if len(sys.argv) > 4 else "primary"
os.makedirs(out, exist_ok=True); fz = json.load(open(fz_path))["cells"]; U_ = json.load(open(f"{root}/universe.json")); syms = set(U_[univ]); res, months, longshort, crit_rows, lift, acct, pvals = [], [], [], [], [], [], {}


def account(d, s=S.PRIMARY, risk=0.02, maxpos=5, lev=10.0):
    d = d.sort_values("entry_time"); taken = 0
    eq, curve, opens = 100.0, [100.0], []
    for _, r in d.iterrows():
        done = [x for x in opens if x[0] <= r.entry_time]; opens = [x for x in opens if x[0] > r.entry_time]
        for te, pnl in done: eq += pnl; curve.append(eq)
        if len(opens) >= maxpos or eq <= 1: continue
        used = min(risk, lev * r.rf); opens.append((r.exit_time, eq * used * r[f"R_{s}"])); taken += 1
    for te, pnl in sorted(opens): eq += pnl; curve.append(eq)
    c = np.array(curve); return dict(trades_taken=taken, final_equity=float(c[-1]), return_pct=float(c[-1] - 100), max_dd_pct=float(((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)).max() * 100))


for tf in ("Min15", "Min5"):
    raw = S.load(root, "final", tf, syms)
    if raw.empty or tf not in fz or fz[tf]["frozen"] is None: print("skip", tf); continue
    df, ok = S.prep(raw); [S.add_r(df, s) for s in S.SLIPS]; tr = df[ok & (df.window == "final")].copy(); cells = {"frozen": fz[tf]["frozen"], "baseline": "T0_R0_N0"}
    print(tf, "final signals", len(df), "valid", len(tr), df.status.value_counts().to_dict())
    for role, cn in cells.items():
        c = [x for x in S.CELLS if S.cname(x) == cn][0]; sub = tr[S.cell_mask(tr, c)].copy()
        for s in S.SLIPS:
            st = S.cell_stats(sub, s); st.update(tf=tf, role=role, cell=cn, slip=s); res.append(st)
        st0 = S.cell_stats(sub, S.PRIMARY); pvals[(tf, role)] = st0["p_le0"] if st0.get("n") else 1.0
        for k, g in sub.groupby("month"): months.append(dict(tf=tf, role=role, cell=cn, month=k, n=len(g), exp_R=g[f"R_{S.PRIMARY}"].mean(), win=(g[f"R_{S.PRIMARY}"] > 0).mean() * 100))
        for dname, dd in (("LONG", sub[sub.dir == 1]), ("SHORT", sub[sub.dir == -1])):
            if len(dd): x = S.cell_stats(dd, S.PRIMARY); x.update(tf=tf, role=role, cell=cn, side=dname); longshort.append(x)
        if len(sub):
            half = sub.sig_time.median(); h1, h2 = sub[sub.sig_time <= half][f"R_{S.PRIMARY}"].mean(), sub[sub.sig_time > half][f"R_{S.PRIMARY}"].mean()
            top5 = sub.groupby("sym")[f"R_{S.PRIMARY}"].sum().sort_values(ascending=False).index[:5]; no5 = sub[~sub.sym.isin(top5)][f"R_{S.PRIMARY}"].mean() if sub.sym.nunique() > 5 else np.nan
            bm = sub.groupby("month")[f"R_{S.PRIMARY}"].sum().idxmax(); nobm = sub[sub.month != bm][f"R_{S.PRIMARY}"].mean(); ac = account(sub)
            acct.append(dict(tf=tf, role=role, cell=cn, **ac))
            e20 = sub[f"R_{S.SLIPS[2]}"].mean()
            for x, col in ((0.05, "ctrl_hit5"), (0.10, "ctrl_hit10"), (0.20, "ctrl_hit20")):
                lift.append(dict(tf=tf, role=role, cell=cn, threshold=x, signals=len(sub), signal_rate=(sub.mfe24 >= x).mean() * 100, control_rate=sub[col].mean() * 100, lift=(sub.mfe24 >= x).mean() / max(sub[col].mean(), 1e-9)))
            crit_rows.append(dict(tf=tf, role=role, cell=cn, n=len(sub), exp_R=st0["exp_R"], ci_lo=st0["ci_lo"], pf=st0["pf"], diff_vs_random=st0["diff_R"], diff_lo=st0["diff_lo"], exp_R_slip020=e20, half1=h1, half2=h2, no_top5_contracts=no5, no_best_month=nobm, p_le0=st0["p_le0"]))
crit = pd.DataFrame(crit_rows)
if len(crit):
    fr = crit[crit.role == "frozen"].copy(); m = len(fr); fr["p_holm"] = np.minimum(1.0, fr.p_le0 * m)
    fr["C1_exp>0_ci>0"] = (fr.exp_R > 0) & (fr.ci_lo > 0); fr["C2_pf>=1.2"] = fr.pf >= 1.2; fr["C3_n>=300"] = fr.n >= 300; fr["C4_beats_random"] = (fr.diff_vs_random > 0) & (fr.diff_lo > 0)
    fr["C5_slip020>0"] = fr.exp_R_slip020 > 0; fr["C6_no_top5_no_best_month>0"] = (fr.no_top5_contracts > 0) & (fr.no_best_month > 0); fr["C7_both_halves>0"] = (fr.half1 > 0) & (fr.half2 > 0); fr["C8_holm<0.05"] = fr.p_holm < 0.05
    cc = [c for c in fr.columns if c.startswith("C")]; fr["passed"] = fr[cc].sum(axis=1); fr["verdict"] = np.where(fr[cc].all(axis=1), "ACCEPTED", "REJECTED"); fr.to_csv(f"{out}/final_criteria.csv", index=False); print(fr.T.to_string())
pd.DataFrame(res).to_csv(f"{out}/final_cells.csv", index=False); pd.DataFrame(months).to_csv(f"{out}/final_by_month.csv", index=False); pd.DataFrame(longshort).to_csv(f"{out}/final_long_short.csv", index=False)
pd.DataFrame(lift).to_csv(f"{out}/final_signal_capture.csv", index=False); pd.DataFrame(acct).to_csv(f"{out}/final_account_sim.csv", index=False); print("final analysis written to", out)
