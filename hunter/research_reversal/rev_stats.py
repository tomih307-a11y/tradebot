"""Statistics for the reversal study (rules: PREREG_REVERSAL.md). Net R of a trade at per-side slippage s:  R = (gross - 2*taker - 2*s - funding) / rf   (rf = stop distance as a fraction of entry)."""
import glob, json, os
import numpy as np
import pandas as pd

U = lambda y, m, d: int(pd.Timestamp(y, m, d, tz="UTC").timestamp())
E_END = U(2026, 12, 3); S_START = E_END - 360 * 86400; CUT1 = S_START + 216 * 86400; CUT2 = S_START + 288 * 86400
SLIPS = (0.0005, 0.0010, 0.0020); PRIMARY = 0.0010
CELLS = [(T, R, N) for T in (0, 1, 2) for R in (0, 1, 2) for N in (0, 1, 2, 3)]
cname = lambda c: f"T{c[0]}_R{c[1]}_N{c[2]}"


def load(root, phase, tf, syms=None):
    fs = sorted(glob.glob(f"{root}/{phase}/{tf}/*.csv.gz")); dfs = []
    for f in fs:
        s = os.path.basename(f)[:-7]
        if syms is not None and s not in syms: continue
        try: d = pd.read_csv(f, low_memory=False)
        except Exception: continue
        if len(d): dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def prep(df):
    df = df.copy(); ok = df.status.eq("ok")
    df["exit_time"] = df.entry_time + df.hold_h * 3600
    df["week"] = pd.to_datetime(df.sig_time, unit="s").dt.strftime("%G-%V"); df["month"] = pd.to_datetime(df.sig_time, unit="s").dt.strftime("%Y-%m")
    df["window"] = np.where(df.sig_time < CUT1 - 86400, "dev", np.where(df.sig_time < CUT1, "gap", np.where(df.sig_time < CUT2 - 86400, "val", np.where(df.sig_time < CUT2, "gap2", "final"))))
    for c in ("tr1", "tr2", "r1", "r2", "n1", "n2"): df[c] = df[c].eq(True) if c in df else False
    return df, ok


def add_r(df, s):
    df[f"R_{s}"] = (df.gross - 2 * df.taker - 2 * s - df.fund) / df.rf
    df[f"Rc_{s}"] = (df.ctrl_gross - 2 * df.taker - 2 * s - df.ctrl_fund) / df.rf
    return df


def cell_mask(df, c):
    T, R, N = c; m = np.ones(len(df), bool)
    if T == 1: m &= df.tr1.values
    if T == 2: m &= df.tr2.values
    if R == 1: m &= df.r1.values
    if R == 2: m &= df.r2.values
    if N == 1: m &= ~df.n1.values
    if N == 2: m &= ~df.n2.values
    if N == 3: m &= ~(df.n1.values | df.n2.values)
    return m


def cluster_boot(x, week, sym, B=2000, seed=1):
    """returns (lo, hi, p_one_sided_le0) with a week-cluster and a contract-cluster bootstrap; the wider interval and the larger p are used"""
    x = np.asarray(x, float)
    if len(x) < 8: return (np.nan, np.nan, 1.0)
    rng = np.random.default_rng(seed); los, his, ps = [], [], []
    for lab in (week, sym):
        codes, uniq = pd.factorize(pd.Series(np.asarray(lab)))
        s = np.bincount(codes, weights=x); n = np.bincount(codes).astype(float)
        idx = rng.integers(0, len(uniq), size=(B, len(uniq))); m = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        lo, hi = np.percentile(m, [2.5, 97.5]); los.append(lo); his.append(hi); ps.append(float(np.mean(m <= 0)))
    return (min(los), max(his), max(ps))


def pf(x):
    w, l = x[x > 0].sum(), -x[x <= 0].sum(); return float(w / l) if l > 0 else (np.inf if w > 0 else np.nan)


def mdd(x_sorted):
    c = np.cumsum(x_sorted); return float((np.maximum.accumulate(c) - c).max()) if len(c) else 0.0


def cell_stats(d, s=PRIMARY, boot=True):
    """d = DataFrame of trades (status ok) of one cell/window with R_{s} and Rc_{s} computed"""
    n = len(d)
    if n == 0: return dict(n=0)
    R = d[f"R_{s}"].values; d = d.sort_values("exit_time"); Rs = d[f"R_{s}"].values; ctrl = d[f"Rc_{s}"].values; diff = R - d[f"Rc_{s}"].values
    lo, hi, p = cluster_boot(R, d.week.values, d.sym.values) if boot else (np.nan, np.nan, np.nan)
    dl, dh, dp = cluster_boot(diff[~np.isnan(diff)], d.week.values[~np.isnan(diff)], d.sym.values[~np.isnan(diff)]) if boot else (np.nan, np.nan, np.nan)
    gross_r = (d.gross / d.rf).values
    return dict(n=n, contracts=d.sym.nunique(), win=float((R > 0).mean() * 100), avg_win_R=float(R[R > 0].mean()) if (R > 0).any() else 0.0, avg_loss_R=float(R[R <= 0].mean()) if (R <= 0).any() else 0.0,
                exp_R=float(R.mean()), ci_lo=lo, ci_hi=hi, p_le0=p, pf=pf(R), mdd_R=mdd(Rs), hold_h=float(d.hold_h.mean()), reach1=float((d.mfe_r >= 1).mean() * 100), reach2=float((d.mfe_r >= 2).mean() * 100),
                gross_exp_R=float(np.nanmean(gross_r)), ctrl_exp_R=float(np.nanmean(ctrl)), diff_R=float(np.nanmean(diff)), diff_lo=dl, diff_hi=dh, liq=int((d.tags.astype(str).str.contains("liq")).sum()), longs=int((d.dir == 1).sum()), shorts=int((d.dir == -1).sum()))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(o): run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj
