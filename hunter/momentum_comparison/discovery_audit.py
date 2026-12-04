"""Light audit of the saved discovery candidates (NO new data, NO re-run of the study): how much of the move has already happened at the candidate bar, how many candidates are independent,
and whether the AUCs survive clustering. Usage: discovery_audit.py CANDIDATES_CSV_GZ OUT_DIR"""
import sys, os
import numpy as np, pandas as pd
E = pd.read_csv(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True); C = E[E.kind == "cand"].copy(); C = C.sort_values(["sym", "dir", "t"]).reset_index(drop=True)
CUT = 1783728000                                                                       # Dev/Val boundary used by the study (2026-07-11)
C["split"] = np.where(C.t < CUT, "dev", "val"); C["wk"] = pd.to_datetime(C.t, unit="s").dt.strftime("%G-%V")
# 1) how much has already happened at the candidate bar (all in ATR(1H) units, long frame)
rows = []
for d in (1, -1):
    for lb, nm in ((1, "launch"), (0, "fail")):
        x = C[(C["dir"] == d) & (C.launch == lb)]
        r = dict(dir=d, group=nm, n=len(x))
        for c in ("dist_lo24_atr", "ret4", "ret16", "ret96", "pos24", "bars_since_swing_low", "bar_ret_a15"):
            q = x[c].quantile([.1, .5, .9]).values; r[c + "_p10"], r[c + "_med"], r[c + "_p90"] = q
        r["share_close_>=2A_above_24h_low"] = float((x.dist_lo24_atr >= 2).mean()); r["share_close_>=4A_above_24h_low"] = float((x.dist_lo24_atr >= 4).mean()); r["share_ret96_>=3A"] = float((x.ret96 >= 3).mean()); r["share_pos24_>=0.8"] = float((x.pos24 >= 0.8).mean()); rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/audit_pre_move.csv", index=False)
b = [-100, 0, 2, 4, 6, 8, 100]; C["dl"] = pd.cut(C.dist_lo24_atr, b)
pd.DataFrame(C.groupby(["dir", "dl"], observed=True).launch.agg(["size", "mean"]).reset_index()).to_csv(f"{OUT}/audit_launch_rate_by_dist_from_24h_low.csv", index=False)
# 2) independence: episodes = consecutive candidates of one contract/direction less than 24h (96 bars) apart
C["gap"] = C.groupby(["sym", "dir"]).t.diff(); C["new"] = (C.gap.isna() | (C.gap > 96 * 900)); C["ep"] = C.groupby(["sym", "dir"]).new.cumsum(); C["epid"] = C.sym + "|" + C["dir"].astype(str) + "|" + C.ep.astype(str)
ep = C.groupby("epid").agg(dir=("dir", "first"), sym=("sym", "first"), t0=("t", "min"), n=("t", "size"), any_launch=("launch", "max"), n_launch=("launch", "sum"), split=("split", "first"))
res = []
for d in (1, -1):
    x = C[C["dir"] == d]; e = ep[ep["dir"] == d]; L = x[x.launch == 1]
    ln = L.copy(); ln["gap"] = ln.groupby("sym").t.diff(); lep = int((ln.gap.isna() | (ln.gap > 96 * 900)).sum())
    days = pd.to_datetime(L.t, unit="s").dt.strftime("%Y-%m-%d").value_counts(); top10 = float(days.head(10).sum() / days.sum())
    h4 = (L.t // 14400).astype(int); mkt = h4.value_counts(); res.append(dict(dir=d, candidates=len(x), episodes_symbol_24h=len(e), cand_per_episode_mean=float(e.n.mean()), cand_per_episode_max=int(e.n.max()), share_cand_in_multi_candidate_episodes=float((e.n[e.n > 1].sum()) / len(x)),
        launches=len(L), launch_episodes_symbol_24h=lep, launches_per_launch_episode=len(L) / lep, episodes_with_launch=int(e.any_launch.sum()), launch_days=len(days), launch_days_top10_share=top10, distinct_4h_bins_with_launch=len(mkt), launch_share_in_4h_bins_with_ge10_launches=float(mkt[mkt >= 10].sum() / mkt.sum()), symbols=int(x.sym.nunique()), weeks=int(x.wk.nunique())))
pd.DataFrame(res).to_csv(f"{OUT}/audit_independence.csv", index=False)
# 3) AUC: naive vs week-cluster bootstrap CI vs one-candidate-per-episode
def auc(a, b):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20: return np.nan
    r = pd.Series(np.r_[a, b]).rank().values; return (r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
feats = ["bbw_ratio", "atr_ratio", "vr12", "pmo35_1h_z", "pmo35_1h_minprev", "pmo35_4h_z", "pos24", "ret4", "bar_ret_a15", "fund_signed"]
rng = np.random.default_rng(3); out = []; first = C.groupby("epid").head(1); B = 200
for d in (1, -1):
    for sp in ("dev", "val"):
        x = C[(C["dir"] == d) & (C.split == sp)]; f1 = first[(first["dir"] == d) & (first.split == sp)]; wks = x.wk.unique(); idx = {w: np.flatnonzero((x.wk == w).values) for w in wks}
        for fc in feats:
            nv = auc(x[x.launch == 1][fc].values, x[x.launch == 0][fc].values); one = auc(f1[f1.launch == 1][fc].values, f1[f1.launch == 0][fc].values)
            bs = []
            for _ in range(B):
                pick = np.concatenate([idx[w] for w in rng.choice(wks, len(wks))]); y = x.iloc[pick]; bs.append(auc(y[y.launch == 1][fc].values, y[y.launch == 0][fc].values))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5]); out.append(dict(dir=d, split=sp, feature=fc, auc_naive=nv, auc_cluster_lo=lo, auc_cluster_hi=hi, ci_excludes_0p5=bool(lo > .5 or hi < .5), auc_first_candidate_per_episode=one, n_weeks=len(wks), n_first=len(f1)))
pd.DataFrame(out).to_csv(f"{OUT}/audit_auc_clustered.csv", index=False)
print("done")
# 4) first candidate of each episode (earliest bounce after >=24h without a candidate in that contract/direction) versus later candidates
cols = [c for c in C.columns if c not in ("sym", "t", "dir", "launch", "si", "kind", "split", "wk", "gap", "new", "ep", "epid", "dl")]
C["is_first"] = C.index.isin(first.index); rows = []; rate = []
for d in (1, -1):
    for sp in ("dev", "val"):
        x = C[(C["dir"] == d) & (C.split == sp)]
        for grp, y in (("first", x[x.is_first]), ("later", x[~x.is_first])): rate.append(dict(dir=d, split=sp, group=grp, n=len(y), launch_rate=float(y.launch.mean())))
        for fc in cols:
            f = x[x.is_first]; l = x[~x.is_first]; rows.append(dict(dir=d, split=sp, feature=fc, auc_first=auc(f[f.launch == 1][fc].values, f[f.launch == 0][fc].values), auc_later=auc(l[l.launch == 1][fc].values, l[l.launch == 0][fc].values), auc_all=auc(x[x.launch == 1][fc].values, x[x.launch == 0][fc].values)))
pd.DataFrame(rate).to_csv(f"{OUT}/audit_first_vs_later_rates.csv", index=False); pd.DataFrame(rows).to_csv(f"{OUT}/audit_first_vs_later_auc.csv", index=False)
f = C[C.is_first].copy(); f["bb"] = pd.cut(f.bbw_ratio, [0, .6, .8, 1.0, 1.3, 20]); pd.DataFrame(f.groupby(["dir", "split", "bb"], observed=True).launch.agg(["size", "mean"]).reset_index()).to_csv(f"{OUT}/audit_first_launch_rate_by_bbw.csv", index=False)
print("done part 2")
