"""Statistics for PMO + Impulse Confirmation (PREREG_PMO_IMPULSE.md v2 + ADDENDUM_2_PMO_IMPULSE.md). Dev+Val only; there is no flag that opens Final.
Usage: pmo_struct_stats.py NEW_DIR R0_TRADES_DIR OUT_DIR [--allow-synthetic]
  NEW_DIR        output of pmo_struct_v2.py (trades/, alerts/, meta/)
  R0_TRADES_DIR  phase_new_4_20_10/raw/trades (read-only; sha256 of its *.csv.gz is verified against FREEZE_PMO_IMPULSE.txt unless --allow-synthetic)
Confirmatory family = exactly 16 tests (2 settings x {SP-R0, SP_rt-R0} x scenarios A,B x LONG,SHORT); the table is built FIRST with p=1 defaults, so no test can drop out; Holm runs on all 16."""
import glob, hashlib, itertools, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_reversal"))
import rev_stats as RS, pmo_new as N
args = [a for a in sys.argv[1:] if not a.startswith("--")]; SYNTH = "--allow-synthetic" in sys.argv; NEW, R0DIR, OUT = args[:3]; os.makedirs(OUT, exist_ok=True)
R0_SHA = "27bfcfcb23d74f89b119248796d81f6504e623948ce9b221016b1b841e2a59ee"; B = 2000; PRIM = 0.0010; SL_HI = 0.0020; T_HI = N.CUT2 - 86400; NMIN = 100
SETTINGS = ("s35", "s4"); SCENS = ("A", "B"); DIRS = (1, -1); ARMS5 = ("S", "SP", "S_rt", "SP_rt", "SL"); ARMS_DESC = ("S_rt_ff", "SP_rt_ff"); ENTERED = ("ok", "skipped_overlap", "invalid_risk_too_small", "invalid_risk_too_large", "excluded_near_liquidation")
def window(t): return np.where(t < N.CUT1 - 86400, "dev", np.where((t >= N.CUT1) & (t < N.CUT2 - 86400), "val", "x"))        # same mapping as Study 2 (one-day gaps dropped); 'final' can never appear
def week(t): return pd.to_datetime(t, unit="s").dt.strftime("%G-%V")
def rd(d, pat="*.csv.gz"):
    fs = sorted(glob.glob(f"{d}/{pat}")); dfs = []
    for f in fs:
        try: x = pd.read_csv(f, low_memory=False)
        except pd.errors.EmptyDataError: continue                                                  # 51 contracts excluded earlier have empty R0 files
        if len(x): x["sym"] = x["sym"] if "sym" in x else os.path.basename(f)[:-7]; dfs.append(x)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(), fs

# ---------------------------------------------------------------------------------- bootstrap helpers (p = (k+1)/(B+1), clusters: ISO week and contract, the wider interval / larger p is used)
def _codes(a): return pd.factorize(pd.Series(np.asarray(a)))[0], len(pd.unique(pd.Series(np.asarray(a))))
def boot_mean(x, wk, sy, seed=1):
    x = np.asarray(x, float); ok = ~np.isnan(x); x, wk, sy = x[ok], np.asarray(wk)[ok], np.asarray(sy)[ok]
    if len(x) < 8: return np.nan, np.nan, 1.0
    rng = np.random.default_rng(seed); los, his, ps = [], [], []
    for lab in (wk, sy):
        codes, k = _codes(lab); s = np.bincount(codes, weights=x, minlength=k); n = np.bincount(codes, minlength=k).astype(float); idx = rng.integers(0, k, size=(B, k)); m = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        los.append(np.percentile(m, 2.5)); his.append(np.percentile(m, 97.5)); ps.append((np.sum(m <= 0) + 1) / (B + 1))
    return min(los), max(his), max(ps)
def boot_diff(xa, wa, sa, xb, wb, sb, seed=2):
    """mean(a) - mean(b); clusters (weeks / contracts) are resampled JOINTLY for both groups (paired by cluster); one-sided p for 'a better than b': (k+1)/(B+1)"""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    if len(xa) < 8 or len(xb) < 8: return np.nan, np.nan, np.nan, 1.0
    rng = np.random.default_rng(seed); los, his, ps = [], [], []
    for la, lb in ((wa, wb), (sa, sb)):
        codes, uniq = pd.factorize(pd.Series(np.concatenate([np.asarray(la), np.asarray(lb)]))); k = len(uniq); ca, cb = codes[:len(xa)], codes[len(xa):]
        sa_, na_ = np.bincount(ca, weights=xa, minlength=k), np.bincount(ca, minlength=k).astype(float); sb_, nb_ = np.bincount(cb, weights=xb, minlength=k), np.bincount(cb, minlength=k).astype(float)
        idx = rng.integers(0, k, size=(B, k)); m = sa_[idx].sum(1) / np.maximum(na_[idx].sum(1), 1) - sb_[idx].sum(1) / np.maximum(nb_[idx].sum(1), 1)
        los.append(np.percentile(m, 2.5)); his.append(np.percentile(m, 97.5)); ps.append((np.sum(m <= 0) + 1) / (B + 1))
    return float(xa.mean() - xb.mean()), min(los), max(his), max(ps)
def pf(x):
    x = np.asarray(x, float); w, l = x[x > 0].sum(), -x[x <= 0].sum(); return float(w / l) if l > 0 else (np.inf if w > 0 else np.nan)
def holm16(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0); assert len(p) == 16, f"Holm family must have exactly 16 tests, has {len(p)}"; return RS.holm(p)

# ---------------------------------------------------------------------------------- load
new, nf = rd(f"{NEW}/trades"); meta = [json.load(open(f)) for f in sorted(glob.glob(f"{NEW}/meta/*.json"))]; syms = sorted(m["sym"] for m in meta if m.get("ok"))
r0, r0f = rd(R0DIR); h = hashlib.sha256()
for f in sorted(glob.glob(f"{R0DIR}/*.csv.gz")): h.update(open(f, "rb").read())
sha = h.hexdigest(); sha_ok = sha == R0_SHA; print(f"R0 files={len(r0f)} sha256={sha} matches frozen value: {sha_ok}")
if not sha_ok and not SYNTH: sys.exit("R0 sha256 differs from FREEZE_PMO_IMPULSE.txt: refusing to run (use --allow-synthetic only for synthetic test data)")
# ADDENDUM_3: R0 is restricted to the contracts eligible in the new study (data capped at DATA_END); contracts only R0 qualified for (thanks to bars after DATA_END) are excluded and listed with the reason
_r0s = set(r0.sym.unique()); _excl = sorted(_r0s - set(syms)); assert not (set(syms) - _r0s), f"contracts only in the new study: {sorted(set(syms) - _r0s)[:5]}"
_mm = {m["sym"]: m for m in meta}; _rows = []
for _s in _excl:
    _m = _mm.get(_s, {}); _why = [w for w, bad in (("d1<400", _m.get("d1", 0) < 400), ("d4<600", _m.get("d4", 0) < 600), ("m15<=1000", _m.get("m15", 0) <= 1000)) if bad]
    _rows.append(dict(sym=_s, new_d1=_m.get("d1"), new_d4=_m.get("d4"), new_m15=_m.get("m15"), new_ok=_m.get("ok"), reason="below history minimum when data is capped at DATA_END: " + ",".join(_why)))
pd.DataFrame(_rows).to_csv(f"{OUT}/excluded_contracts.csv", index=False); r0 = r0[r0.sym.isin(syms)].copy()
assert set(r0.sym.unique()) == set(syms), "contract sets differ after restriction"; print(f"R0 restricted to the {len(syms)} contracts of the new study; excluded {len(_excl)}: {_excl}")
assert (new.sig_time.dropna() < T_HI).all() and (new.t_alert < T_HI).all(), "a row at/after T_HI exists"
# R0: only fam=AT, scenarios A/B, Dev+Val windows, the same contracts; duplicate keys from the old segment bug removed (first occurrence in file order; outcome-independent)
r0 = r0[(r0.fam == "AT") & r0.scen.isin(SCENS) & r0.sym.isin(syms) & r0.sig_time.notna()].copy(); r0["window"] = window(r0.sig_time.values); n_r0_all = len(r0); r0 = r0[r0.window != "x"]
for _c in ("ctrl_gross", "ctrl_fund", "ctrlw_gross", "ctrlw_fund"): r0[_c] = np.nan     # old R0 controls were drawn from whole-month / whole-window pools that can include post-DATA_END bars: HIDDEN, never used (ADDENDUM_2 follow-up)
dupk = ["sym", "setting", "scen", "t_alert", "sig_time"]; n_dup = int(r0.duplicated(dupk).sum()); r0 = r0.drop_duplicates(dupk, keep="first"); r0ok = r0[r0.status == "ok"].copy()
new = new[new.sym.isin(syms)].copy(); assert not new.duplicated(["sym", "setting", "scen", "arm", "t_alert"]).any(), "duplicate alert rows in the new engine output"
new["window_t"] = window(new.t_alert.values); newok = new[(new.status == "ok") & new.sig_time.notna()].copy(); newok["window"] = window(newok.sig_time.values); newok = newok[newok.window != "x"]
n_hcut = int(newok.horizon_cut.fillna(False).astype(bool).sum()); newok_all = newok.copy(); newok = newok[~newok.horizon_cut.fillna(False).astype(bool)].copy()     # PRIMARY analysis excludes trades whose 24h horizon is cut by the data end (ADDENDUM_2 B6)
for df in (r0ok, newok, newok_all):
    df["week"] = week(df.sig_time); df["month"] = pd.to_datetime(df.sig_time, unit="s").dt.strftime("%Y-%m")
    for s in (0.0005, PRIM, SL_HI):
        df[f"R_{s}"] = (df.gross - 2 * df.taker - 2 * s - df.fund) / df.rf; df[f"Rc_{s}"] = (df.ctrl_gross - 2 * df.taker - 2 * s - df.ctrl_fund) / df.rf
        df[f"Rcw_{s}"] = (df.ctrlw_gross - 2 * df.taker - 2 * s - df.ctrlw_fund) / df.rf
R = f"R_{PRIM}"

def sel(df, setting=None, scen=None, dr=None, win="dev+val", arm=None):
    m = np.ones(len(df), bool)
    if arm is not None: m &= (df.arm == arm).values
    if setting: m &= (df.setting == setting).values
    if scen: m &= (df.scen == scen).values
    if dr: m &= (df["dir"] == dr).values
    m &= df.window.isin(["dev", "val"]).values if win == "dev+val" else (df.window == win).values
    return df[m]
def cell(d):
    r = dict(n=len(d))
    if not len(d): return r
    lo, hi, p = boot_mean(d[R].values, d.week.values, d.sym.values); dl, dh, dp = boot_mean((d[R] - d[f"Rc_{PRIM}"]).values, d.week.values, d.sym.values); dwl, dwh, dwp = boot_mean((d[R] - d[f"Rcw_{PRIM}"]).values, d.week.values, d.sym.values)
    r.update(netR=float(d[R].mean()), netR_lo=lo, netR_hi=hi, p_le0=p, pf=pf(d[R].values), hit=float((d[R] > 0).mean()), netR_slip05=float(d[f"R_0.0005"].mean()), netR_slip20=float(d[f"R_{SL_HI}"].mean()),
             ctrl_netR=float(d[f"Rc_{PRIM}"].mean()), diff_vs_ctrl=float((d[R] - d[f"Rc_{PRIM}"]).mean()), diff_vs_ctrl_lo=dl, diff_vs_ctrl_hi=dh, ctrlw_netR=float(d[f"Rcw_{PRIM}"].mean()), diff_vs_ctrlw=float((d[R] - d[f"Rcw_{PRIM}"]).mean()), diff_vs_ctrlw_lo=dwl,
             false_signal_mfe_lt_1R=float((d.mfe_r < 1).mean()), mfe_r=float(d.mfe_r.mean()), mae_r=float(d.mae_r.mean()), mfe72_r=float(d.mfe72_r.mean()), lag15=float(d.lag15.mean()), zz_precision=float(d.zz_ok.mean()) if "zz_ok" in d else np.nan, zz_baseline=float(d.zz_base.mean()) if "zz_base" in d else np.nan)
    r["zz_excess"] = r["zz_precision"] - r["zz_baseline"]
    for w in ("dev", "val"): x = d[d.window == w]; r[f"netR_{w}"] = float(x[R].mean()) if len(x) else np.nan; r[f"n_{w}"] = len(x)
    return r

# ---------------------------------------------------------------------------------- 1. descriptive cells: R0 + every arm
rows = []
for setting, scen, dr, win in itertools.product(SETTINGS, SCENS, (0, 1, -1), ("dev+val", "dev", "val")):
    for arm in ("R0",) + ARMS5 + ARMS_DESC:
        d = sel(r0ok, setting, scen, dr, win) if arm == "R0" else sel(newok, setting, scen, dr, win, arm); rows.append(dict(arm=arm, setting=setting, scen=scen, dir=dr, window=win, **cell(d)))
cells = pd.DataFrame(rows); cells.to_csv(f"{OUT}/arm_cells_descriptive.csv", index=False)

# ---------------------------------------------------------------------------------- 2. CONFIRMATORY family (16 tests) + the six candidate conditions
conf = [dict(test_id=i, setting=s, comparison=c, scen=sc, dir=d, n_new=0, n_r0=0, diff=np.nan, diff_lo=np.nan, diff_hi=np.nan, p=1.0, note="not computed (p=1)") for i, (s, c, sc, d) in enumerate(itertools.product(SETTINGS, ("SP-R0", "SP_rt-R0"), SCENS, DIRS))]
assert len(conf) == 16
for t in conf:
    arm = t["comparison"].split("-")[0]; a = sel(newok, t["setting"], t["scen"], t["dir"], "dev+val", arm); b = sel(r0ok, t["setting"], t["scen"], t["dir"], "dev+val"); t.update(n_new=len(a), n_r0=len(b))
    if len(a) < NMIN or len(b) < NMIN: t["note"] = f"insufficient data (n_new={len(a)}, n_R0={len(b)}; need >= {NMIN} in both): p=1, test kept in the family"; continue
    est, lo, hi, p = boot_diff(a[R].values, a.week.values, a.sym.values, b[R].values, b.week.values, b.sym.values, seed=100 + t["test_id"]); t.update(diff=est, diff_lo=lo, diff_hi=hi, p=p, note="computed")
    if not np.isfinite(p): t["p"] = 1.0; t["note"] = "p not computable: set to 1"
cf = pd.DataFrame(conf); cf["p_holm"] = holm16(cf.p.values); assert len(cf) == 16 and cf.p_holm.notna().all()
def drop_top(d, kind):
    if not len(d): return d
    if kind == "top5_contracts": top = d.groupby("sym")[f"R_{SL_HI}"].sum().nlargest(5).index; return d[~d.sym.isin(top)]
    best = d.groupby("month")[f"R_{SL_HI}"].sum().idxmax(); return d[d.month != best]
crit = []
for t in conf:
    arm = t["comparison"].split("-")[0]; a = sel(newok, t["setting"], t["scen"], t["dir"], "dev+val", arm); c = cell(a); i = t["test_id"]; row = dict(test_id=i, setting=t["setting"], arm=arm, scen=t["scen"], dir=t["dir"], n=len(a))
    if len(a) >= 8:
        row["c1_net_pos_ci"] = bool(c["netR"] > 0 and c["netR_lo"] > 0); row["c2_dev_and_val_pos"] = bool(c["netR_dev"] > 0 and c["netR_val"] > 0) if c["n_dev"] and c["n_val"] else False
        row["c3_pf_n"] = bool(c["pf"] >= 1.2 and len(a) >= NMIN); row["c4_vs_R0"] = bool(cf.loc[i, "diff"] > 0 and cf.loc[i, "diff_lo"] > 0 and cf.loc[i, "p_holm"] < 0.05)
        row["c5_vs_ctrlw"] = bool(c["diff_vs_ctrlw_lo"] > 0)
        row["c6_slip20_top5_bestmonth"] = bool(c["netR_slip20"] > 0 and drop_top(a, "top5_contracts")[f"R_{SL_HI}"].mean() > 0 and drop_top(a, "best_month")[f"R_{SL_HI}"].mean() > 0)
    else: row.update(c1_net_pos_ci=False, c2_dev_and_val_pos=False, c3_pf_n=False, c4_vs_R0=False, c5_vs_ctrlw=False, c6_slip20_top5_bestmonth=False)
    row["candidate"] = bool(all(row[k] for k in ("c1_net_pos_ci", "c2_dev_and_val_pos", "c3_pf_n", "c4_vs_R0", "c5_vs_ctrlw", "c6_slip20_top5_bestmonth"))); crit.append(row)
crit = pd.DataFrame(crit); cf = cf.merge(crit[["test_id", "n", "c1_net_pos_ci", "c2_dev_and_val_pos", "c3_pf_n", "c4_vs_R0", "c5_vs_ctrlw", "c6_slip20_top5_bestmonth", "candidate"]], on="test_id"); cf.to_csv(f"{OUT}/confirmatory_16.csv", index=False)
VERDICT = "مرشّح للاختبار على بيانات جديدة" if cf.candidate.any() else "غير مثبت"

# ---------------------------------------------------------------------------------- 3. descriptive extras (never decide anything)
# 3a. non-execution denominators (all of them, per window of the ALERT time)
ne = []
for setting, scen, dr, win in itertools.product(SETTINGS, SCENS, (0, 1, -1), ("dev+val",)):
    for arm in ("S_rt", "SP_rt", "S_rt_ff", "SP_rt_ff"):
        d = new[(new.arm == arm) & (new.setting == setting) & (new.scen == scen) & (new.window_t.isin(["dev", "val"]))]
        if dr: d = d[d["dir"] == dr]
        vc = d.status.value_counts(); g = lambda k: int(vc.get(k, 0)); ex = sum(g(k) for k in ENTERED); can, exp_, de = g("rt_cancelled"), g("rt_expired"), g("rt_data_end"); armed = ex + can + exp_ + de; pre = g("rt_cancelled_before_arm")
        ne.append(dict(arm=arm, setting=setting, scen=scen, dir=dr, alerts=len(d), no_confirmation=g("no_confirmation"), cancelled_before_arm=pre, armed=armed, executed_entered=ex, cancelled_after_arm=can, expired=exp_, data_end=de,
                       share_cancelled_or_expired_of_armed=(can + exp_) / armed if armed else np.nan, share_cancelled_or_expired_of_executed=(can + exp_) / ex if ex else np.nan, share_incl_pre_arm_cancels=(can + exp_ + pre) / (armed + pre) if armed + pre else np.nan,
                       share_not_executed_of_all_alerts=(len(d) - ex) / len(d) if len(d) else np.nan))
pd.DataFrame(ne).to_csv(f"{OUT}/non_execution_denominators.csv", index=False)
# 3b. retest vs direct entry: all trades, margin_ok subset, and same-break pairs (closer isolation, NOT a full one)
rv = []
for setting, scen, dr, (rtarm, dirarm) in itertools.product(SETTINGS, SCENS, (0, 1, -1), (("S_rt", "S"), ("SP_rt", "SP"))):
    a = sel(newok, setting, scen, dr, "dev+val", rtarm); b = sel(newok, setting, scen, dr, "dev+val", dirarm); row = dict(retest_arm=rtarm, direct_arm=dirarm, setting=setting, scen=scen, dir=dr)
    def dd(x, y, nm):
        est, lo, hi, p = boot_diff(x[R].values, x.week.values, x.sym.values, y[R].values, y.week.values, y.sym.values); row.update({f"{nm}_n_rt": len(x), f"{nm}_n_direct": len(y), f"{nm}_diff": est, f"{nm}_lo": lo, f"{nm}_hi": hi})
    dd(a, b, "all"); dd(a, b[b.margin_ok.fillna(False).astype(bool)], "margin_ok_only")
    k = ["sym", "setting", "scen", "dir", "t_alert"] + (["break_time"] if rtarm == "S_rt" else ["break_time", "cross_time"]); m = a.merge(b, on=k, suffixes=("_rt", "_d")); row.update(same_break_pairs=len(m))
    if len(m) >= 8:
        diffs = (m[f"{R}_rt"] - m[f"{R}_d"]).values; lo, hi, p = boot_mean(diffs, m.week_rt.values, m.sym.values); row.update(pair_mean_diff=float(diffs.mean()), pair_lo=lo, pair_hi=hi, pair_fill_gap_open_share=float((m.fill_kind == "gap_open").mean()) if "fill_kind" in m else np.nan)
    rv.append(row)
pd.DataFrame(rv).to_csv(f"{OUT}/retest_vs_direct_descriptive.csv", index=False)
# 3c. keeping the good opportunities: by alert key against R0 (winners / losers at slippage 0.10%)
kp = []
r0k = r0ok.groupby(["sym", "setting", "scen", "dir", "t_alert"]).agg(R0=(R, "sum")).reset_index()
for arm in ARMS5 + ARMS_DESC:
    for setting, scen, dr in itertools.product(SETTINGS, SCENS, (0, 1, -1)):
        a = sel(newok, setting, scen, dr, "dev+val", arm)[["sym", "setting", "scen", "dir", "t_alert"]].drop_duplicates(); b = r0k[(r0k.setting == setting) & (r0k.scen == scen)]
        if dr: b = b[b["dir"] == dr]
        m = b.merge(a.assign(arm_trade=1), on=["sym", "setting", "scen", "dir", "t_alert"], how="left"); m["arm_trade"] = m.arm_trade.fillna(0) == 1; w = m[m.R0 > 0]; l = m[m.R0 <= 0]
        kw = float(w.arm_trade.mean()) if len(w) else np.nan; kl = float(l.arm_trade.mean()) if len(l) else np.nan
        kp.append(dict(arm=arm, setting=setting, scen=scen, dir=dr, r0_winners=len(w), r0_losers=len(l), winners_kept=kw, losers_kept=kl, losers_removed=1 - kl if len(l) else np.nan, ratio_winners_kept_to_losers_kept=kw / kl if kl and kl > 0 else np.nan))
pd.DataFrame(kp).to_csv(f"{OUT}/keep_opportunities_descriptive.csv", index=False)
# 3d. splits: MSS vs BOS, swept, fill_kind, margin_ok; counts of every flag
sp = []
for arm in ARMS5 + ARMS_DESC:
    for col in ("mtype", "swept", "fill_kind", "margin_ok", "k_le_x", "tp_in_fill_bar"):
        if col not in newok: continue
        for val, d in sel(newok, None, None, None, "dev+val", arm).groupby(col): sp.append(dict(arm=arm, split=col, value=val, **cell(d)))
pd.DataFrame(sp).to_csv(f"{OUT}/splits_descriptive.csv", index=False)
# 3e. alert-level estimand (unexecuted alert = 0R) and horizon-cut sensitivity and last-48h sensitivity
al = []
for setting, scen, dr in itertools.product(SETTINGS, SCENS, (0, 1, -1)):
    keys = new[(new.arm == "S") & (new.setting == setting) & (new.scen == scen) & new.window_t.isin(["dev", "val"])]
    if dr: keys = keys[keys["dir"] == dr]
    nal = len(keys)
    for arm in ("R0",) + ARMS5 + ARMS_DESC:
        d = sel(r0ok, setting, scen, dr, "dev+val") if arm == "R0" else sel(newok, setting, scen, dr, "dev+val", arm); al.append(dict(arm=arm, setting=setting, scen=scen, dir=dr, alerts=nal, trades=len(d), per_alert_netR_unexecuted_is_0=float(d[R].sum() / nal) if nal else np.nan, per_trade_netR=float(d[R].mean()) if len(d) else np.nan))
pd.DataFrame(al).to_csv(f"{OUT}/alert_level_descriptive.csv", index=False)
sens = []
for name, d_new in (("primary (horizon-cut excluded)", newok), ("horizon-cut trades kept", newok_all), ("excluding signals in the last 48h before T_HI", newok[newok.sig_time < T_HI - 48 * 3600])):
    for arm in ("SP", "SP_rt"):
        for setting, scen, dr in itertools.product(SETTINGS, SCENS, DIRS):
            d = sel(d_new, setting, scen, dr, "dev+val", arm); sens.append(dict(variant=name, arm=arm, setting=setting, scen=scen, dir=dr, **cell(d)))
pd.DataFrame(sens).to_csv(f"{OUT}/sensitivity_descriptive.csv", index=False)
summary = dict(mode="SYNTHETIC TEST MODE (R0 sha not verified)" if SYNTH else "REAL", r0_sha256=sha, r0_sha_matches_frozen=sha_ok, r0_files=len(r0f), symbols=len(syms), r0_rows_after_filters=int(len(r0)), r0_duplicate_rows_removed=n_dup, new_trades_ok=int(len(newok_all)), new_trades_horizon_cut_excluded=n_hcut,
               confirmatory_tests=16, holm_family_size=16, tests_computed=int((cf.note == "computed").sum()), tests_insufficient_p1=int(cf.note.str.startswith("insufficient").sum()), candidates=int(cf.candidate.sum()), verdict=VERDICT,
               note="maximum possible verdict is 'candidate for testing on new data'; trade-count reduction, fewer false signals or better precision alone are NOT evidence")
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(summary, indent=1, ensure_ascii=False)); print(cf[["test_id", "setting", "comparison", "scen", "dir", "n_new", "n_r0", "diff", "diff_lo", "p", "p_holm", "candidate", "note"]].to_string(index=False))
