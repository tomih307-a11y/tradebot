"""Statistics for PMO 4/20/10 vs 35/20/10 (PREREG_PMO_4_20_10.md + ADDENDUM_1). Usage: pmo_new_stats.py INDIR OUTDIR [--final]
Without --final the final period is never read (dev+val only)."""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "research_reversal"))
import rev_stats as RS
FINAL = "--final" in sys.argv; args = [a for a in sys.argv[1:] if not a.startswith("--")]; IN, OUT = args[0], args[1]; os.makedirs(OUT, exist_ok=True)
PER = ["dev", "val"] + (["final"] if FINAL else []); B = 1000
def rd(nm):
    fs = sorted(glob.glob(f"{IN}/{nm}/*.csv.gz")); dfs = []
    for f in fs:
        try: d = pd.read_csv(f, low_memory=False)
        except Exception: continue
        if len(d): dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
def week(t): return pd.to_datetime(t, unit="s").dt.strftime("%G-%V")
def day(t): return (t // 86400).astype(int)
def groups(lab):
    codes, uniq = pd.factorize(pd.Series(np.asarray(lab))); order = np.argsort(codes, kind="stable"); cuts = np.cumsum(np.bincount(codes))[:-1]; return order, cuts, len(uniq)
def boot_median(x, l1, l2, B=B, seed=1):
    x = np.asarray(x, float)
    if len(x) < 8: return (np.nan, np.nan, 1.0)
    rng = np.random.default_rng(seed); los, his, ps = [], [], []
    for lab in (l1, l2):
        order, cuts, k = groups(lab); parts = np.split(x[order], cuts); m = np.empty(B)
        for b in range(B): m[b] = np.median(np.concatenate([parts[i] for i in rng.integers(0, k, k)]))
        lo, hi = np.percentile(m, [2.5, 97.5]); los.append(lo); his.append(hi); ps.append(float(np.mean(m <= 0)))
    return (min(los), max(his), max(ps))
def paired_mean_diff(df, val, setcol, c1, c2, B=B, seed=2):
    """mean(s4) - mean(s35) with cluster bootstrap (clusters resampled jointly for both settings)"""
    d = df[[val, setcol, c1, c2]].dropna(subset=[val]); x4, x35 = d[d[setcol] == "s4"], d[d[setcol] == "s35"]
    est = x4[val].mean() - x35[val].mean() if len(x4) and len(x35) else np.nan
    if len(x4) < 8 or len(x35) < 8: return (est, np.nan, np.nan, 1.0)
    rng = np.random.default_rng(seed); los, his, ps = [], [], []
    for cl in (c1, c2):
        codes, uniq = pd.factorize(d[cl]); k = len(uniq); is4 = (d[setcol] == "s4").values; v = d[val].values
        s4 = np.bincount(codes[is4], weights=v[is4], minlength=k); n4 = np.bincount(codes[is4], minlength=k).astype(float)
        s3 = np.bincount(codes[~is4], weights=v[~is4], minlength=k); n3 = np.bincount(codes[~is4], minlength=k).astype(float)
        idx = rng.integers(0, k, size=(B, k)); m = s4[idx].sum(1) / np.maximum(n4[idx].sum(1), 1) - s3[idx].sum(1) / np.maximum(n3[idx].sum(1), 1)
        lo, hi = np.percentile(m, [2.5, 97.5]); los.append(lo); his.append(hi); ps.append(float(np.mean(m <= 0)))
    return (est, min(los), max(his), max(ps))
def cmean(x, l1, l2): return RS.cluster_boot(np.asarray(x, float), l1, l2, B=B)

# ============================================================ A (speed) and B (quality)
ev = rd("events"); pv = rd("pivots"); res = {}
if len(pv):
    pv = pv[pv.period.isin(PER)]; rowsA = []
    for tf in ("Day1", "Hour4"):
        for base in ("approach", "touch", "cross", "turn", "failed_bounce"):
            for dr in (1, -1):
                d = pv[(pv.tf == tf) & (pv.dir == dr)]; a, b = d[f"lead_s35_{base}"], d[f"lead_s4_{base}"]; both = d[a.notna() & b.notna()].copy()
                row = dict(tf=tf, base=base, dir=dr, n_pivots=len(d), cov35=float(a.notna().mean()) if len(d) else np.nan, cov4=float(b.notna().mean()) if len(d) else np.nan, n_both=len(both), primary=base in ("approach", "touch", "cross"))
                if len(both) >= 8:
                    diff = (both[f"lead_s35_{base}"] - both[f"lead_s4_{base}"]).values; lo, hi, p = boot_median(diff, both.sym.values, week(both.p_time).values)
                    row.update(med_lead35=float(both[f"lead_s35_{base}"].median()), med_lead4=float(both[f"lead_s4_{base}"].median()), med_diff=float(np.median(diff)), mean_diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, p=p,
                               share_4_earlier=float((diff > 0).mean()), share_same=float((diff == 0).mean()), share_4_later=float((diff < 0).mean()))
                    for per in PER:
                        dd = both[both.period == per]; row[f"med_diff_{per}"] = float(np.median(dd[f"lead_s35_{base}"] - dd[f"lead_s4_{base}"])) if len(dd) else np.nan
                rowsA.append(row)
    A = pd.DataFrame(rowsA); m = A.primary & A.p.notna(); A["p_holm"] = np.nan
    if m.any(): A.loc[m, "p_holm"] = RS.holm(A.loc[m, "p"].values)
    A["pass_A"] = A.primary & (A.p_holm < 0.05) & (A.ci_lo > 0) & (A.med_diff > 0) & np.logical_and.reduce([A[f"med_diff_{p_}"] > 0 for p_ in PER]) if m.any() else False
    A.to_csv(f"{OUT}/A_speed.csv", index=False); res["A_cells_passed"] = int(A.pass_A.sum()) if "pass_A" in A else 0
if len(ev):
    ev = ev[ev.period.isin(PER)].copy(); ev["wk"] = week(ev.tc); ev["dy"] = day(ev.tc); ev["excess"] = ev.correct - ev.base_correct; ev["r24x"] = ev.r24 - ev.base_r24; rowsB = []
    for tf in ("Day1", "Hour4"):
        for grp, bases in (("AT", ("approach", "touch")), ("approach", ("approach",)), ("touch", ("touch",)), ("cross", ("cross",)), ("turn", ("turn",)), ("failed_bounce", ("failed_bounce",))):
            d = ev[(ev.tf == tf) & ev.base.isin(bases)]
            for dr in (0, 1, -1):
                dd = d if dr == 0 else d[d.dir == dr]; row = dict(tf=tf, group=grp, dir=dr)
                for s in ("s35", "s4"):
                    x = dd[dd.setting == s]; row[f"n_{s}"] = len(x); row[f"correct_{s}"] = int(x.correct.sum()); row[f"false_{s}"] = int((1 - x.correct).sum()); row[f"early_correct_{s}"] = int(((x.correct == 1) & (x.lead < 0)).sum())
                    row[f"prec_{s}"] = float(x.correct.mean()) if len(x) else np.nan; row[f"base_prec_{s}"] = float(x.base_correct.mean()) if len(x) else np.nan
                    if len(x) >= 8:
                        lo, hi, p = cmean(x.excess.values, x.wk.values, x.sym.values); row[f"excess_{s}"] = float(x.excess.mean()); row[f"excess_lo_{s}"] = lo; row[f"excess_hi_{s}"] = hi
                        lo, hi, p = cmean(x.r24x.dropna().values, x.dy[x.r24x.notna()].values, x.sym[x.r24x.notna()].values); row[f"r24x_{s}"] = float(x.r24x.mean()); row[f"r24x_lo_{s}"] = lo; row[f"r24x_hi_{s}"] = hi
                        row[f"mfe72_{s}"] = float(x.mfe72.mean()); row[f"mae72_{s}"] = float(x.mae72.mean())
                est, lo, hi, p = paired_mean_diff(dd, "correct", "setting", "sym", "wk"); row.update(prec_diff=est, prec_diff_lo=lo, prec_diff_hi=hi, prec_diff_p=p)
                for per in PER:
                    x4 = dd[(dd.setting == "s4") & (dd.period == per)].correct.mean(); x3 = dd[(dd.setting == "s35") & (dd.period == per)].correct.mean(); row[f"prec_diff_{per}"] = float(x4 - x3) if not (np.isnan(x4) or np.isnan(x3)) else np.nan
                rowsB.append(row)
    Bt = pd.DataFrame(rowsB)
    def okB(r):
        v = [r["prec_diff_lo"], r.get("excess_lo_s4", np.nan), r.get("r24x_lo_s4", np.nan)] + [r[f"prec_diff_{p_}"] for p_ in PER]
        return bool(not any(pd.isna(x) for x in v) and r["prec_diff_lo"] > 0 and all(r[f"prec_diff_{p_}"] > 0 for p_ in PER) and r["excess_lo_s4"] > 0 and r["r24x_lo_s4"] > 0)
    Bt["pass_B_cell"] = [bool(r["group"] == "AT" and r["dir"] == 0 and okB(r)) for _, r in Bt.iterrows()]
    Bt.to_csv(f"{OUT}/B_quality.csv", index=False); res["B_AT_pass_tf"] = Bt[(Bt.group == "AT") & (Bt.dir == 0)].set_index("tf").pass_B_cell.to_dict()

# ============================================================ C (strategy)
tr = rd("trades")
if len(tr):
    cut = lambda t: "dev" if t < RS.CUT1 - 86400 else "gap" if t < RS.CUT1 else "val" if t < RS.CUT2 - 86400 else "gap2" if t < RS.CUT2 else "final"
    tr["window"] = tr.sig_time.map(cut); tr = tr[tr.window.isin(PER)]; tr["week"] = week(tr.sig_time); tr["month"] = pd.to_datetime(tr.sig_time, unit="s").dt.strftime("%Y-%m")
    ok = tr[tr.status == "ok"].copy(); ok["exit_time"] = ok.entry_time + ok.hold_h * 3600
    for s in RS.SLIPS: RS.add_r(ok, s)
    for s in RS.SLIPS: ok[f"Rcw_{s}"] = (ok.ctrlw_gross - 2 * ok.taker - 2 * s - ok.ctrlw_fund) / ok.rf
    rowsC = []
    for (setting, fam, scen, dr), d in list(ok.groupby(["setting", "fam", "scen", "dir"])) + [((s, f, sc, 0), x) for (s, f, sc), x in ok.groupby(["setting", "fam", "scen"])]:
        for win in PER + ["dev+val"] if len(PER) > 1 else PER:
            dd = d if win == "dev+val" else d[d.window == win]
            if win == "dev+val": dd = d[d.window.isin(["dev", "val"])]
            allr = tr[(tr.setting == setting) & (tr.fam == fam) & (tr.scen == scen) & ((tr.dir == dr) if dr else True) & ((tr.window.isin(["dev", "val"])) if win == "dev+val" else (tr.window == win))]
            row = dict(setting=setting, fam=fam, scen=scen, dir=dr, window=win, signals=len(allr), skipped_overlap=int((allr.status == "skipped_overlap").sum()), invalid=int(allr.status.fillna("").str.startswith(("invalid", "excluded")).sum()), avg_lag15=float(allr.lag15.mean()) if len(allr) else np.nan)
            if len(dd): row.update(RS.cell_stats(dd, boot=len(dd) >= 8)); row["mfe72_r"] = float(dd.mfe72_r.mean()); row["mae72_r"] = float(dd.mae72_r.mean()); row["mean_mfe_r"] = float(dd.mfe_r.mean()); row["mean_mae_r"] = float(dd.mae_r.mean())
            if len(dd):
                for s in (0.0005, 0.0020): row[f"exp_R_slip{int(s * 10000)}bp"] = float(dd[f"R_{s}"].mean())
                row["ctrlw_exp_R"] = float(dd[f"Rcw_{RS.PRIMARY}"].mean())
            rowsC.append(row)
    Cdf = pd.DataFrame(rowsC); Cdf.to_csv(f"{OUT}/C_strategy_cells.csv", index=False)
    rowsP = []
    for (fam, scen, dr), d in list(ok.groupby(["fam", "scen", "dir"])) + [((f, sc, 0), x) for (f, sc), x in ok.groupby(["fam", "scen"])]:
        for win in PER + ["dev+val"] if len(PER) > 1 else PER:
            dd = d[d.window.isin(["dev", "val"])] if win == "dev+val" else d[d.window == win]; row = dict(fam=fam, scen=scen, dir=dr, window=win)
            if len(dd[dd.setting == "s4"]) and len(dd[dd.setting == "s35"]):
                est, lo, hi, p = paired_mean_diff(dd, f"R_{RS.PRIMARY}", "setting", "sym", "week"); row.update(diff_R=est, diff_lo=lo, diff_hi=hi, p_le0=p, n4=int((dd.setting == "s4").sum()), n35=int((dd.setting == "s35").sum()))
            rowsP.append(row)
    Pdf = pd.DataFrame(rowsP)
    m = (Pdf.fam == "AT") & (Pdf.dir != 0) & (Pdf.window == (PER[-1] if FINAL else "dev+val")) & Pdf.p_le0.notna(); Pdf["p_holm"] = np.nan
    if m.any(): Pdf.loc[m, "p_holm"] = RS.holm(Pdf.loc[m, "p_le0"].values)
    Pdf.to_csv(f"{OUT}/C_paired_4_vs_35.csv", index=False)
    # account simulation (AT family): 100$, 2% risk, <=5 concurrent, oldest first
    sim = []
    for (setting, scen, win), d in ok[ok.fam == "AT"].groupby(["setting", "scen", "window"]):
        d = d.sort_values("entry_time"); eq = 100.0; peak = eq; mdd = 0.0; opens = []; taken = 0; Rv = d[f"R_{RS.PRIMARY}"].values
        for et, xt, rv in zip(d.entry_time.values, d.exit_time.values, Rv):
            opens = [e for e in opens if e > et]
            if len(opens) >= 5: continue
            opens.append(xt); eq *= 1 + 0.02 * rv; taken += 1; peak = max(peak, eq); mdd = max(mdd, (peak - eq) / peak)
        sim.append(dict(setting=setting, scen=scen, window=win, taken=taken, final_equity=eq, max_dd_pct=mdd * 100))
    pd.DataFrame(sim).to_csv(f"{OUT}/C_account_sim.csv", index=False)
json.dump(dict(periods=PER, **res), open(f"{OUT}/summary.json", "w"), indent=1, default=str); print(json.dumps(dict(periods=PER, **res), indent=1, default=str))
