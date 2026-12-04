"""Independent validation of the DOWN compression finding (rules: PREREG_DOWN_VALIDATION.md, frozen before any new data was fetched).
DESCRIPTIVE: no trades, no costs. Usage: down_validation.py fetch DIR | run DIR OUT | selftest"""
import json, os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2"))
import momentum_comparison as M, momentum_discovery as D, momentum_origin as O
U = lambda *a: int(pd.Timestamp(*a, tz="UTC").timestamp())
NEW_START = U(2026, 9, 23); FETCH_END = U(2026, 12, 1); T_END = U(2026, 11, 29)
A_CUT = 0.651; B_MIN = 4; OFFS = [0, -16, -32]; B_BOOT = 2000
def patch():
    M.S_START = NEW_START; M.CUT1 = NEW_START; M.T_DEV_END = NEW_START; M.CUT2 = FETCH_END; M.T_HI = T_END; M.WARM = 20 * 86400
    O.M = M

def fetch(outdir): patch(); M.fetch(outdir)

def load_new(datadir):
    data = {}
    for p in sorted(glob.glob(f"{datadir}/*.npz")):
        sym = os.path.basename(p)[:-4]; r = M.load(p)
        if r is None: continue
        k, f = r
        if ((k[:, 0] >= M.S_START) & (k[:, 0] < M.CUT2)).sum() < 30 * 96 or len(f) < 20: continue
        data[sym] = (k, f)
    return data

def sigs(df, off):
    a = df[f"bbw_ratio@{off}"] < A_CUT; b = df[f"sq6@{off}"] >= B_MIN
    return {"A": a.values, "B": b.values, "C": (a | b).values}

def week_tables(y, s, wk):
    """per-week counts [sig&launch, sig&fail, nosig&launch, nosig&fail] and week codes"""
    w = pd.factorize(wk)[0]; nw = w.max() + 1; T = np.zeros((nw, 4))
    for col, m in enumerate([(s & (y == 1)), (s & (y == 0)), (~s & (y == 1)), (~s & (y == 0))]): T[:, col] = np.bincount(w[m], minlength=nw)
    return T
def stat_from(T):
    sl, sf, nl, nf = T.sum(0); n_s = sl + sf; n_n = nl + nf; L = sl + nl; F = sf + nf; N = L + F
    prec = sl / n_s if n_s else np.nan; r0 = nl / n_n if n_n else np.nan; base = L / N if N else np.nan
    tpr = sl / L if L else np.nan; fpr = sf / F if F else np.nan
    return dict(n=N, launches=L, fails=F, base=base, n_sig=n_s, prec=prec, rate_nosig=r0, recall=tpr, diff=prec - r0, lift=prec / base if base else np.nan, auc=0.5 + (tpr - fpr) / 2)
def boot_rule(y, s, wk, B=B_BOOT, seed=21):
    T = week_tables(y, s, wk); pt = stat_from(T); rng = np.random.default_rng(seed); nw = len(T); res = {k: [] for k in ("diff", "lift", "auc", "prec", "recall")}
    for _ in range(B):
        st = stat_from(T[rng.integers(0, nw, nw)])
        for k in res: res[k].append(st[k])
    out = dict(pt)
    for k, v in res.items():
        v = np.array(v, float); v = v[np.isfinite(v)]; out[k + "_lo"] = float(np.percentile(v, 2.5)) if len(v) else np.nan; out[k + "_hi"] = float(np.percentile(v, 97.5)) if len(v) else np.nan
        if k == "diff": out["p"] = float(min(1.0, 2 * min((np.sum(v <= 0) + 1) / (B + 1), (np.sum(v >= 0) + 1) / (B + 1)))) if len(v) else np.nan
    return out

def lead_times(data, ep):
    """bars the condition has been continuously true up to the origin (inclusive), per episode, for A and B"""
    la = np.full(len(ep), np.nan); lb = np.full(len(ep), np.nan); idx = {}
    for sym, g in ep.groupby("sym"):
        k, f = data[sym]; F = D.base_feats(*(k[:, i] for i in range(6))); t = k[:, 0].astype(np.int64)
        ra = O.run_len(np.where(np.isnan(F["bbw_ratio"]), False, F["bbw_ratio"] < A_CUT)); rb = O.run_len(np.where(np.isnan(F["sq6"]), False, F["sq6"] >= B_MIN)); pos = np.searchsorted(t, g.t_o.values.astype(np.int64))
        la[g.index.values] = ra[pos]; lb[g.index.values] = rb[pos]
    return la, lb

def wide_flags(ep):
    """>=16 OTHER down-episode origins within +-8 bars (7200s) of this origin"""
    to = np.sort(ep.t_o.values.astype(np.int64)); lo = np.searchsorted(to, ep.t_o.values - 7200, "left"); hi = np.searchsorted(to, ep.t_o.values + 7200, "right"); return (hi - lo - 1) >= 16

def analyse(ep, data, outdir):
    os.makedirs(outdir, exist_ok=True); ep = ep.reset_index(drop=True); need = [f"{c}@{o}" for c in ("bbw_ratio", "sq6") for o in OFFS]; n0 = len(ep); ep = ep.dropna(subset=need).reset_index(drop=True)
    y = ep.launch.values.astype(int); wk = ep.wk.values; meta = dict(episodes_before_dropna=n0, episodes=len(ep), dropped_missing_feature=n0 - len(ep), launches=int(y.sum()), weeks=int(ep.wk.nunique()), symbols=int(ep.sym.nunique()), base_rate=float(y.mean()), first_j=int(ep.t_j.min()), last_j=int(ep.t_j.max()))
    meta["sufficient"] = bool(meta["weeks"] >= 6 and meta["symbols"] >= 100 and meta["episodes"] >= 800 and meta["launches"] >= 60); rows = []
    for off in OFFS:
        S = sigs(ep, off)
        for r in "ABC": d = boot_rule(y, S[r], wk); d.update(rule=r, offset=off); rows.append(d)
    R = pd.DataFrame(rows); p0 = R[R.offset == 0].set_index("rule").p; hp = dict(zip(p0.index, O.holm(list(p0.values)))); R["p_holm_offset0"] = np.where(R.offset == 0, R.rule.map(hp), np.nan)
    def passes(r):
        ok = True
        for off in (0, -16):
            x = R[(R.rule == r) & (R.offset == off)].iloc[0]; ok &= bool(x.diff_lo > 0 and x.auc_lo > 0.5 and x.lift >= 1.3)
        return bool(ok and hp[r] < 0.05)
    meta["pass"] = {r: passes(r) for r in "ABC"}; meta["hypothesis_passes"] = bool(any(meta["pass"].values())) if meta["sufficient"] else None
    R.to_csv(f"{outdir}/down_rules.csv", index=False)
    # continuous reference AUC (bbw_ratio negated, sq6) with week bootstrap
    cont = []
    for off in OFFS:
        for ft, sgn in (("bbw_ratio", -1), ("sq6", 1)):
            a, lo, hi, p = O.boot_auc(sgn * ep[f"{ft}@{off}"].values, y, wk, 300); cont.append(dict(feature=ft, offset=off, auc_oriented=a, lo=lo, hi=hi, p=p))
    pd.DataFrame(cont).to_csv(f"{outdir}/down_continuous_auc.csv", index=False)
    # overlap at offset 0
    S0 = sigs(ep, 0); a, b = S0["A"], S0["B"]; ov = dict(n=len(ep), A=int(a.sum()), B=int(b.sum()), A_and_B=int((a & b).sum()), A_only=int((a & ~b).sum()), B_only=int((~a & b).sum()), neither=int((~a & ~b).sum()), phi=float(np.corrcoef(a, b)[0, 1]), P_B_given_A=float(b[a].mean()), P_A_given_B=float(a[b].mean()))
    for nm, m in (("A_and_B", a & b), ("A_only", a & ~b), ("B_only", ~a & b), ("neither", ~a & ~b)): ov[f"rate_{nm}"] = float(y[m].mean()) if m.sum() else np.nan
    for nm, mask in (("B_within_A", a), ("B_within_notA", ~a)):
        bs = boot_rule(y[mask], b[mask], wk[mask], 1000, seed=33); ov[nm] = dict(diff=bs["diff"], lo=bs["diff_lo"], hi=bs["diff_hi"], n=int(mask.sum()))
    ov["sq6_adds_information"] = bool(ov["B_within_A"]["lo"] > 0 or ov["B_within_notA"]["lo"] > 0); json.dump(ov, open(f"{outdir}/down_overlap.json", "w"), indent=1)
    # lead time (hours) from signal onset to origin and to bounce j, for episodes with the signal at the origin
    la, lb = lead_times(data, ep); ep["lead_A_bars"] = la; ep["lead_B_bars"] = lb; lead = []
    for nm, col, m in (("A", "lead_A_bars", a), ("B", "lead_B_bars", b)):
        for lab, mm in (("all", m), ("launch", m & (y == 1)), ("fail", m & (y == 0))):
            x = ep[mm]; lo_ = x[col].values * 0.25; lj = (x[col].values + x.gap_oj.values) * 0.25
            lead.append(dict(rule=nm, group=lab, n=int(mm.sum()), median_h_to_origin=float(np.median(lo_)) if len(x) else np.nan, mean_h_to_origin=float(np.mean(lo_)) if len(x) else np.nan, median_h_to_bounce=float(np.median(lj)) if len(x) else np.nan, share_onset_within_4h_of_origin=float((lo_ <= 4).mean()) if len(x) else np.nan))
    pd.DataFrame(lead).to_csv(f"{outdir}/down_lead.csv", index=False)
    # robustness: weeks, symbols, drop top-10 symbols, market-wide split (rules A, B, C at offset 0)
    wide = wide_flags(ep); rob = {}
    for r in "ABC":
        s = S0[r]; d = {}
        g = pd.DataFrame(dict(wk=wk, s=s, y=y, sym=ep.sym.values)); w = g.groupby("wk").apply(lambda x: pd.Series(dict(ns=x.s.sum(), nn=(~x.s).sum(), diff=(x.y[x.s].mean() - x.y[~x.s].mean()) if x.s.sum() >= 5 and (~x.s).sum() >= 5 else np.nan)), include_groups=False); w = w.dropna()
        d["weeks_eval"] = int(len(w)); d["weeks_diff_positive"] = int((w["diff"] > 0).sum())
        sy = g.groupby("sym").apply(lambda x: pd.Series(dict(ns=x.s.sum(), nn=(~x.s).sum(), diff=(x.y[x.s].mean() - x.y[~x.s].mean()) if x.s.sum() >= 3 and (~x.s).sum() >= 3 else np.nan)), include_groups=False).dropna(); d["symbols_eval"] = int(len(sy)); d["symbols_diff_positive"] = int((sy["diff"] > 0).sum())
        top = g[g.s].groupby("sym").size().sort_values(ascending=False).head(10).index; keep = ~g.sym.isin(top).values; st = stat_from(week_tables(y[keep], s[keep], wk[keep])); d["drop_top10_symbols"] = dict(n=int(keep.sum()), prec=st["prec"], rate_nosig=st["rate_nosig"], diff=st["diff"], lift=st["lift"])
        for nm, mk in (("wide", wide), ("nonwide", ~wide)):
            st = stat_from(week_tables(y[mk], s[mk], wk[mk])) if mk.sum() else {}; d[nm] = dict(n=int(mk.sum()), launches=int(y[mk].sum()), prec=st.get("prec"), rate_nosig=st.get("rate_nosig"), diff=st.get("diff"))
        rob[r] = d
    json.dump(rob, open(f"{outdir}/down_robust.json", "w"), indent=1, default=float); json.dump(meta, open(f"{outdir}/down_meta.json", "w"), indent=1, default=float)
    ep[["sym", "t_o", "t_j", "gap_oj", "launch", "wk", "lead_A_bars", "lead_B_bars"] + need].to_csv(f"{outdir}/down_episodes.csv.gz", index=False); return meta, R

def run(datadir, outdir):
    patch(); os.makedirs(outdir, exist_ok=True); data = load_new(datadir); assert "BTC_USDT" in data, "BTC_USDT missing"
    grid = np.arange(M.S_START - M.WARM, M.CUT2, 900); panels = O.market_panels(data, grid); E = O.episodes(data, grid, panels)
    ep = E[(E.kind == "ep") & (E["dir"] == -1)].copy(); assert (ep.t_j >= NEW_START).all() and (ep.t_j < T_END).all()
    meta, R = analyse(ep, data, outdir); print(json.dumps(meta, indent=1, default=float)); print(R.round(3).to_string())

def selftest():
    rng = np.random.default_rng(3); n = 6000; wk = rng.choice([f"2026-{w:02d}" for w in range(40, 50)], n); s = rng.random(n) < 0.3; y = (rng.random(n) < np.where(s, 0.2, 0.08)).astype(int)
    b = boot_rule(y, s, wk, 500); tpr = b["recall"]; assert abs(b["prec"] - 0.2) < 0.03 and abs(b["rate_nosig"] - 0.08) < 0.02 and b["diff_lo"] > 0 and b["auc_lo"] > 0.5, b
    assert abs(b["auc"] - (0.5 + (b["recall"] - ((s & (y == 0)).sum() / (y == 0).sum())) / 2)) < 1e-9
    y0 = (rng.random(n) < 0.1).astype(int); b0 = boot_rule(y0, s, wk, 500); assert b0["diff_lo"] < 0 < b0["diff_hi"] and 0.45 < b0["auc"] < 0.55, b0   # null: CI covers 0
    assert list(run_len_t()) == [0, 1, 2, 0, 1]
    ep = pd.DataFrame(dict(t_o=np.arange(40) * 900 + 0)); w = wide_flags(ep); assert w[20] and not w[0] and not w[39]  # middle origin has 16 others within +-8 bars, edges do not
    print("down_validation selftest ok")
def run_len_t(): return O.run_len(np.array([False, True, True, False, True]))

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fetch": fetch(sys.argv[2])
    elif c == "run": run(sys.argv[2], sys.argv[3])
    elif c == "selftest": selftest()
