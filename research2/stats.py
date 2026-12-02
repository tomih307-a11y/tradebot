"""Metrics + cluster bootstrap (resampling WEEKS captures cross-coin time clustering; resampling COINS captures coin clustering; the wider interval is used)."""
import numpy as np
import pandas as pd


def cluster_ci(R, week, coin, B=2000, seed=7):
    R = np.asarray(R, float)
    if len(R) < 5: return (np.nan, np.nan)
    rng = np.random.default_rng(seed); out = []
    for lab in (week, coin):
        codes, uniq = pd.factorize(pd.Series(lab))
        s = np.bincount(codes, weights=R); c = np.bincount(codes).astype(float)
        idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
        m = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
        out.append(np.percentile(m, [2.5, 97.5]))
    return (min(o[0] for o in out), max(o[1] for o in out))


def mdd(R_sorted):
    cum = np.cumsum(R_sorted); return float((np.maximum.accumulate(cum) - cum).max()) if len(cum) else 0.0


def metrics(tr, days, n_signals=None, rcol="R"):
    """tr: DataFrame of trades (one variant/exit/window)"""
    n = len(tr)
    if n == 0: return dict(n_trades=0)
    tr = tr.sort_values("t_exit"); R = tr[rcol].values; w, l = R[R > 0], R[R <= 0]
    lo, hi = cluster_ci(R, pd.to_datetime(tr["t_entry"], unit="s").dt.strftime("%G-%V"), tr["sym"].str.split("#").str[0])
    mo = pd.to_datetime(tr["t_exit"], unit="s").dt.strftime("%Y-%m"); ms = tr.groupby(mo)[rcol].sum()
    wk = pd.to_datetime(tr["t_exit"], unit="s").dt.strftime("%G-%V"); ws = tr.groupby(wk)[rcol].sum()
    return dict(n_signals=n_signals, n_trades=n, win=float((R > 0).mean() * 100), avg_win_R=float(w.mean()) if len(w) else 0.0, avg_loss_R=float(l.mean()) if len(l) else 0.0,
                exp_R=float(R.mean()), ci_lo=float(lo), ci_hi=float(hi), exp_pct=float(tr["net" if rcol == "R" else "net_" + rcol.split("_")[1]].mean()),
                pf=float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else float("inf"), mdd_R=mdd(R), total_R=float(R.sum()),
                sharpe_m=float(ms.mean() / ms.std() * np.sqrt(12)) if len(ms) >= 4 and ms.std() > 0 else np.nan,
                sharpe_w=float(ws.mean() / ws.std() * np.sqrt(52)) if len(ws) >= 6 and ws.std() > 0 else np.nan,
                reach1=float(tr["r1"].mean() * 100), reach2=float(tr["r2"].mean() * 100), reach3=float(tr["r3"].mean() * 100), dur_h=float(tr["bars"].mean() * 0.25),
                fee_pct=float(tr["fee"].mean()), slip_pct=float(tr["slip"].mean()), fund_pct=float(tr["fund"].mean()), gross_pct=float(tr["gross"].mean()),
                risk_pct=float(tr["risk_pct"].mean()), trades_per_day=n / days if days else np.nan, signals_per_day=(n_signals / days if (n_signals and days) else np.nan))
