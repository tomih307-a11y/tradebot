"""Aggregate PMO phase-2 events. python3 pmo_phase2_stats.py DATA_DIR OUT_DIR  (DATA_DIR has events/*.csv.gz). Implements PREREG_PMO_PHASE2.md criteria."""
import glob, json, os, sys
import numpy as np, pandas as pd
data, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
def _read(f):
    try: return pd.read_csv(f)
    except pd.errors.EmptyDataError: return None  # contracts with no events write an empty file
df = pd.concat([x for x in (_read(f) for f in glob.glob(f"{data}/events/*.csv.gz")) if x is not None and len(x)], ignore_index=True)
df["day"] = pd.to_datetime(df.tc, unit="s").dt.strftime("%Y-%m-%d")
CUT1, CUT2 = pd.Timestamp("2024-07-12", tz="UTC").timestamp(), pd.Timestamp("2025-09-23", tz="UTC").timestamp()
df["period"] = np.where(df.tc < CUT1, "dev", np.where(df.tc < CUT2, "val", "final"))
H = ["r15m", "r1", "r4", "r24", "r72"]
def boot(x, day, sym, B=2000, seed=1):
    x = np.asarray(x, float); ok = ~np.isnan(x); x, day, sym = x[ok], np.asarray(day)[ok], np.asarray(sym)[ok]
    if len(x) < 8: return (np.nan, np.nan)
    rng = np.random.default_rng(seed); los, his = [], []
    for lab in (day, sym):
        codes, u = pd.factorize(pd.Series(lab)); s = np.bincount(codes, weights=x); n = np.bincount(codes).astype(float)
        idx = rng.integers(0, len(u), size=(B, len(u))); m = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1); lo, hi = np.percentile(m, [2.5, 97.5]); los.append(lo); his.append(hi)
    return (float(min(los)), float(max(his)))
def stat(g, h):
    r = g[h].values; b = g["b_" + h].values; ok = ~np.isnan(r) & ~np.isnan(b); g2 = g[ok]; r, b = r[ok], b[ok]
    if len(r) < 8: return dict(n=len(r))
    diff = r - b; lo, hi = boot(diff, g2.day.values, g2.sym.values); l2, h2 = boot(r, g2.day.values, g2.sym.values)
    top = g2.assign(d=diff).groupby("day").d.sum().sort_values(ascending=False).index[:3]; rest = g2.assign(d=diff)[~g2.day.isin(top)].d.mean()
    return dict(n=len(r), contracts=g2.sym.nunique(), days=g2.day.nunique(), max_events_per_day=int(g2.groupby("day").size().max()), hit=float((r > 0).mean() * 100), base_hit=float((b > 0).mean() * 100),
                mean_pct=float(r.mean() * 100), median_pct=float(np.median(r) * 100), base_mean_pct=float(b.mean() * 100), diff_pct=float(diff.mean() * 100), diff_lo=lo * 100, diff_hi=hi * 100, mean_ci_lo=l2 * 100, mean_ci_hi=h2 * 100,
                diff_ex_top3days_pct=float(rest * 100), atr_units=float(np.nanmean(r / g2.atrp.values)), mfe72=float(g2.mfe72.mean() * 100), mae72=float(g2.mae72.mean() * 100), t1pct_median_h=float(np.nanmedian(g2.t1pct)), reach1pct=float(g2.t1pct.notna().mean() * 100))
rows = []
for tp in sorted(df.type.unique()):
    for per in ("all", "dev", "val", "final"):
        g = df[(df.type == tp) & ((df.period == per) | (per == "all"))]
        for h in H:
            s = stat(g, h); s.update(type=tp, period=per, horizon=h); rows.append(s)
res = pd.DataFrame(rows); res.to_csv(f"{out}/phase2_by_type_period_horizon.csv", index=False)
# splits by 4H state (aligned = 4H PMO slope sign equals expected direction), all periods, 24h
sp = []
for tp in sorted(df.type.unique()):
    for al in (True, False):
        g = df[(df.type == tp) & (df.p4up.notna()) & (((df.p4up) == (df.dir == 1)) == al)]
        for h in ("r24", "r72"): s = stat(g, h); s.update(type=tp, aligned_4h_slope=al, horizon=h); sp.append(s)
pd.DataFrame(sp).to_csv(f"{out}/phase2_4h_alignment.csv", index=False)
# criterion A (touch events, 24h)
crit = {}
for tp in ("touch_up", "touch_down"):
    a = res[(res.type == tp) & (res.horizon == "r24")].set_index("period")
    try: ok = a.loc["all", "diff_pct"] > 0 and a.loc["all", "diff_lo"] > 0 and all(a.loc[p, "diff_pct"] > 0 for p in ("dev", "val", "final")) and a.loc["all", "diff_ex_top3days_pct"] > 0
    except Exception: ok = False
    crit[tp] = dict(present=bool(ok), pooled=a.loc["all"].to_dict() if "all" in a.index else None, by_period={p: float(a.loc[p, "diff_pct"]) if p in a.index and "diff_pct" in a.columns else None for p in ("dev", "val", "final")})
verdict = "A: PRESENT" if all(v["present"] for v in crit.values()) else ("A: PARTIAL (one direction only)" if any(v["present"] for v in crit.values()) else "A: NOT ESTABLISHED")
json.dump(dict(verdict=verdict, criteria=crit, events=int(len(df)), contracts=int(df.sym.nunique())), open(f"{out}/phase2_verdict.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(verdict, "| events", len(df), "contracts", df.sym.nunique())
print(res[(res.horizon == "r24") & (res.period == "all")][["type", "n", "contracts", "hit", "base_hit", "mean_pct", "base_mean_pct", "diff_pct", "diff_lo", "diff_hi", "diff_ex_top3days_pct", "max_events_per_day"]].round(3).to_string(index=False))
