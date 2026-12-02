"""Research analysis on DEVELOPMENT + VALIDATION data only (never touches the final block): feature value, entry timing, breakout-launch analysis (section 7), walk-forward, plus re-costing of the earlier rounds.
Outputs results/analysis_*.csv and results/ANALYSIS.md"""
import json, os, sys
import numpy as np
import pandas as pd
import hcommon as C
import run_hunter as R
from stats import cluster_ci

RES = "results"; rng = np.random.default_rng(5); out = []
pd.set_option("display.width", 250)


def md(df, d=3):
    if df is None or len(df) == 0: return "(لا بيانات)"
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f": df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{d}f}")
    return "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join(["---"] * len(df.columns)) + "|\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values)


def wk(df): return pd.to_datetime(df["t_entry"], unit="s").dt.strftime("%G-%V")


def diff_ci(a, b, col="R", B=2000):
    if len(a) < 15 or len(b) < 15: return (np.nan, np.nan, np.nan)
    wa, wb = wk(a), wk(b); ws = sorted(set(wa) | set(wb)); sa = a.groupby(wa)[col].agg(["sum", "count"]).reindex(ws).fillna(0); sb = b.groupby(wb)[col].agg(["sum", "count"]).reindex(ws).fillna(0)
    idx = np.random.default_rng(3).integers(0, len(ws), size=(B, len(ws)))
    d = sa["sum"].values[idx].sum(1) / np.maximum(sa["count"].values[idx].sum(1), 1) - sb["sum"].values[idx].sum(1) / np.maximum(sb["count"].values[idx].sum(1), 1)
    return (a[col].mean() - b[col].mean(), *np.percentile(d, [2.5, 97.5]))


tr = pd.read_csv(f"{RES}/trades_devval.csv.gz", low_memory=False); sg = pd.read_csv(f"{RES}/signals_devval.csv.gz", low_memory=False)
for c in [c for c in tr.columns if c.startswith("f_")]: tr[c] = tr[c].astype(str).eq("True")
tr["coin"] = tr.sym.str.split("#").str[0]

# ------------------------------------------------------------------ 1. value of each condition (A and B), on the unfiltered T0 event set
rows = []
for m, base_v, feats in (("A", "A48_all_T0", ["tight", "atr", "bb", "ma", "vdry", "rv", "clv", "rs", "room"]), ("B", "B_none_T0", ["vs", "vr", "wick", "fast", "clv", "shallow", "rs"])):
    for x in ("T2", "TR", "ATR2"):
        b = tr[(tr.variant == base_v) & (tr.exit == x)]
        rows.append(dict(model=m, condition="(كل الأحداث)", exit=x, n_true=len(b), R_true=b.R.mean(), n_false=0, R_false=np.nan, diff=np.nan, ci="", dev_diff=np.nan, val_diff=np.nan))
        for f in feats:
            if "f_" + f not in b.columns: continue
            t, fa_ = b[b["f_" + f]], b[~b["f_" + f]]
            d, lo, hi = diff_ci(t, fa_)
            dd = {w: (t[t.window == w].R.mean() - fa_[fa_.window == w].R.mean()) for w in ("dev", "val")}
            rows.append(dict(model=m, condition=f, exit=x, n_true=len(t), R_true=t.R.mean(), n_false=len(fa_), R_false=fa_.R.mean(), diff=d, ci=f"{lo:+.2f}..{hi:+.2f}", dev_diff=dd["dev"], val_diff=dd["val"]))
feat_tbl = pd.DataFrame(rows); feat_tbl.to_csv(f"{RES}/analysis_feature_value.csv", index=False)

# ------------------------------------------------------------------ 2. entry timing
tim = []
for m, combo in (("A", "A48_all"), ("A", "A48_C1"), ("B", "B_none")):
    for e in ("T0", "T2", "T15"):
        v = f"{combo}_{e}"; s = sg[sg.variant == v]; t = tr[tr.variant == v]
        for x in ("ATR2", "TR", "T2"):
            d = t[t.exit == x]
            if len(d) < 5: continue
            tim.append(dict(variant=v, exit=x, signals=len(s), executed_rate=(s.status == "filled").mean() * 100, trades=len(d), win=(d.R > 0).mean() * 100, exp_R=d.R.mean(), legacy_R=d.R_legacy.mean(), lag_h=d.lag_h.mean(), runup6_pct=d.runup_6.mean(), mae_R=d.mae_R.mean(), mfe_R=d.mfe_R.mean(), reach1=d.r1.mean() * 100, reach2=d.r2.mean() * 100, reach3=d.r3.mean() * 100, risk_pct=d.risk_pct.mean()))
tim = pd.DataFrame(tim); tim.to_csv(f"{RES}/analysis_entry_timing.csv", index=False)
pair = []
for combo in ("A48_all", "A48_C1", "B_none"):
    for x in ("ATR2", "TR"):
        a = tr[(tr.variant == f"{combo}_T0") & (tr.exit == x)]
        for e in ("T2", "T15"):
            b = tr[(tr.variant == f"{combo}_{e}") & (tr.exit == x)]; j = a.merge(b, on="ev", suffixes=("_0", "_e"))
            if len(j) < 20: continue
            A_ = j[["R_0", "t_entry_0", "coin_0"]].rename(columns={"R_0": "R", "t_entry_0": "t_entry", "coin_0": "coin"}); A_["R"] = (j.R_e - j.R_0).values
            lo, hi = cluster_ci(A_.R.values, wk(A_), A_.coin)
            pair.append(dict(combo=combo, exit=x, entry=f"{e} vs T0", n_common=len(j), R_T0=j.R_0.mean(), R_other=j.R_e.mean(), diff=A_.R.mean(), ci=f"{lo:+.2f}..{hi:+.2f}"))
pair = pd.DataFrame(pair); pair.to_csv(f"{RES}/analysis_entry_pairs.csv", index=False)

# ------------------------------------------------------------------ 3. breakout launch analysis (section 7) on dev+val data (truncated at the start of the final block)
ser = {}
for s in R.SYMS:
    for name, a in C.segments(s):
        if (a[:, 0] < R.CUT2).sum() >= 300: ser[name] = C.HSeries(name, a, R.BTC if R.BTC is not None else C.load_btc(), n_max_time=R.CUT2)
TG, WD = (5, 10, 20, 30), (6, 12, 24, 48)


def outcome(S, i0, e0, stop):
    """for each target X: first bar index (relative) the target is reached BEFORE the stop (stop first inside a bar); and the bar of the stop"""
    hit = {x: None for x in TG}; ks = None; end = min(S.n - 1, i0 + 48 - 1); mn = e0
    for k in range(i0, end + 1):
        if (k > i0 and S.O[k] <= stop) or S.L[k] <= stop: ks = k - i0; break
        mn = min(mn, S.L[k])
        for x in TG:
            if hit[x] is None and S.H[k] >= e0 * (1 + x / 100): hit[x] = (k - i0, (e0 - mn) / e0 * 100)
    return hit, ks


lrows = []
for lab, v in (("A (اختراق قاعدة، كل الأحداث)", "A48_all_T0"), ("A (C1: ضيق + جفاف حجم)", "A48_C1_T0"), ("B (سحب + استعادة، كل الأحداث)", "B_none_T0")):
    t = tr[(tr.variant == v) & (tr.exit == "T2")]
    res_, ctl = [], []
    for _, r in t.iterrows():
        S = ser.get(r.sym)
        if S is None: continue
        i0 = int(np.searchsorted(S.T, r.t_entry)); e0 = r.e0; stop = e0 * (1 - r.risk_pct / 100)
        if i0 >= S.n - 2: continue
        res_.append((outcome(S, i0, e0, stop), r.runup_6, r.mfe_R))
        mo = pd.Timestamp(r.t_entry, unit="s"); m0 = mo.replace(day=1, hour=0, minute=0).timestamp(); m1 = (mo.replace(day=1, hour=0, minute=0) + pd.offsets.MonthBegin(1)).timestamp()
        lo, hi = int(np.searchsorted(S.T, m0)), int(np.searchsorted(S.T, min(m1, R.CUT2))) - 50
        if hi - lo > 20:
            for _ in range(5):
                j = int(rng.integers(lo, hi)); ctl.append(outcome(S, j + 1, S.O[j + 1], S.O[j + 1] * (1 - r.risk_pct / 100)))
    n = len(res_)
    for x in TG:
        for w in WD:
            ok = [h[x] is not None and h[x][0] < w for (h, ks), _, _ in res_]
            okc = [h[x] is not None and h[x][0] < w for h, ks in ctl]
            tt = [h[x][0] + 1 for (h, ks), _, _ in res_ if h[x] is not None and h[x][0] < w]; mae = [h[x][1] for (h, ks), _, _ in res_ if h[x] is not None and h[x][0] < w]
            lrows.append(dict(set=lab, target_pct=x, window_h=w, signals=n, success_pct=np.mean(ok) * 100, random_pct=np.mean(okc) * 100 if okc else np.nan, lift=(np.mean(ok) / np.mean(okc)) if okc and np.mean(okc) > 0 else np.nan,
                              false_pct=100 - np.mean(ok) * 100, median_h_to_target=np.median(tt) if tt else np.nan, mae_before_target_pct=np.mean(mae) if mae else np.nan))
    runup = np.array([r_[1] for r_ in res_]); lrows.append(dict(set=lab, target_pct=0, window_h=0, signals=n, success_pct=np.nan, random_pct=np.nan, lift=np.nan, false_pct=np.nan, median_h_to_target=np.nan, mae_before_target_pct=np.nanmedian(runup)))   # row target 0 = median run-up in the 6h BEFORE entry (%)
launch = pd.DataFrame(lrows); launch.to_csv(f"{RES}/analysis_launch.csv", index=False)

# recall: launches (X%, within 24h of a bar's close) and whether a signal appeared in the previous 48 bars
sig_t = {}
for v in ("A48_all_T0", "B_none_T0"):
    for _, r in sg[(sg.variant == v) & (sg.status == "filled")][["sym", "t_dec"]].iterrows(): sig_t.setdefault((v, r.sym), []).append(r.t_dec)
rec = []
for v, lab in (("A48_all_T0", "A"), ("B_none_T0", "B")):
    for X in (10, 20):
        nl = nhit = 0; leads = []; base_hits = []
        for name, S in ser.items():
            if S.n < 400: continue
            mx = np.full(S.n, np.nan); w = 24
            from numpy.lib.stride_tricks import sliding_window_view as swv
            mx[:S.n - w] = swv(S.H[1:], w).max(1)[:S.n - w] if S.n > w + 1 else np.nan
            L_ = np.where((mx >= S.C * (1 + X / 100)))[0]; ded, last = [], -99
            for t in L_:
                if t - last >= 48 and t >= 100: ded.append(int(t)); last = t
            st = np.array(sorted(sig_t.get((v, name), []))); nl += len(ded)
            for t in ded:
                tt = S.T[t]; k = st[(st <= tt) & (st >= tt - 48 * 3600)] if len(st) else []
                if len(k): nhit += 1; leads.append((tt - k.min()) / 3600)
            if len(st):
                ns = len(st)
                for _ in range(10):
                    rnd = rng.integers(100, S.n - 50, size=ns); rt = np.sort(S.T[rnd]); hh = 0
                    for t in ded: hh += int(((rt <= S.T[t]) & (rt >= S.T[t] - 48 * 3600)).any())
                    base_hits.append(hh / max(1, len(ded)))
        rec.append(dict(model=lab, launch=f"+{X}% خلال 24س", launches=nl, recall_pct=nhit / max(1, nl) * 100, random_recall_pct=np.mean(base_hits) * 100 if base_hits else np.nan, median_lead_h=np.median(leads) if leads else np.nan))
recall = pd.DataFrame(rec); recall.to_csv(f"{RES}/analysis_recall.csv", index=False)

# ------------------------------------------------------------------ 4. walk-forward (expanding window, monthly re-selection among the selectable variants x exits, dev+val only)
sel = tr[tr.variant.isin(R.SELECTABLE["A"] + R.SELECTABLE["B"]) & tr.window.isin(["dev", "val"])].copy()
sel["month"] = pd.to_datetime(sel.t_entry, unit="s").dt.strftime("%Y-%m"); sel["key"] = sel.variant + "|" + sel.exit
months = sorted(sel.month.unique()); wf_rows, picks = [], []
for m_ in ("A", "B"):
    s_ = sel[sel.model == m_]
    for i, mo in enumerate(months):
        if i < 6: continue
        prior = s_[s_.month.isin(months[:i])]; g = prior.groupby("key").R.agg(["count", "mean"]); g = g[g["count"] >= 30]
        if g.empty: continue
        best = g["mean"].idxmax(); cur = s_[(s_.month == mo) & (s_.key == best)]; picks.append((m_, mo, best, len(cur)))
        if len(cur): wf_rows.append(cur.assign(wf_pick=best))
wf = pd.concat(wf_rows) if wf_rows else pd.DataFrame()
wf_summary = []
for m_ in ("A", "B"):
    d = wf[wf.model == m_] if len(wf) else pd.DataFrame()
    if len(d) >= 20:
        lo, hi = cluster_ci(d.R.values, wk(d), d.coin); allc = sel[(sel.model == m_) & (sel.month.isin(months[6:]))].R.mean()
        wf_summary.append(dict(model=m_, months_tested=d.month.nunique(), trades=len(d), exp_R=d.R.mean(), ci=f"{lo:+.2f}..{hi:+.2f}", avg_of_all_candidates=allc, win=(d.R > 0).mean() * 100))
wf_summary = pd.DataFrame(wf_summary); wf_summary.to_csv(f"{RES}/analysis_walkforward.csv", index=False)

# ------------------------------------------------------------------ 5. re-costing of earlier frozen configs under the API fee schedule
def recost(path, cfg_path, is15):
    fa = pd.read_csv(path, low_memory=False); cfg = json.load(open(cfg_path)); rows = []
    mk = fa.entry_kind == "market" if "entry_kind" in fa.columns else pd.Series(True, index=fa.index)
    fee = np.where(mk, 0.04, 0.02); slip = np.where(mk, 0.10, 0.05)
    fa["R_api"] = (fa.gross - fee - slip - fa.fund) / fa.risk_pct
    for m, c in cfg["models"].items():
        if not c: continue
        t = fa[(fa.model == m) & (fa.variant == c["variant"]) & (fa.exit == c["exit"]) & (fa.window == "final")]
        if len(t): rows.append(dict(model=m, variant=c["variant"], exit=c["exit"], n_final=len(t), R_old_costs=t.R.mean(), R_api_costs=t.R_api.mean(), gross_pct=t.gross.mean()))
    return pd.DataFrame(rows)


rc = []
for lab, p, c in (("15m (الجولة 2)", "../../research2/results/trades_frozen_all.csv.gz", "../../research2/config_frozen.json"), ("1h", "../../research_tf/results_1h/trades_frozen_all.csv.gz", "../../research_tf/config_frozen_1h.json"), ("2h", "../../research_tf/results_2h/trades_frozen_all.csv.gz", "../../research_tf/config_frozen_2h.json")):
    if os.path.exists(p):
        d = recost(p, c, lab.startswith("15")); d.insert(0, "frame", lab); rc.append(d)
recost_tbl = pd.concat(rc) if rc else pd.DataFrame(); recost_tbl.to_csv(f"{RES}/analysis_recost_prior_rounds.csv", index=False)

L = ["# تحليل التطوير والتحقق (بلا الجزء النهائي)\n", "## 1. قيمة كل شرط على مجموعة الأحداث غير المفلترة (T0)\n", md(feat_tbl), "\n## 2. توقيت الدخول\n", md(tim), "\n### مقارنة مقترنة على نفس الحدث\n", md(pair),
     "\n## 3. تحليل الانطلاقة (الهدف خلال النافذة قبل الوقف) — الصف target=0 يعرض وسيط الصعود في 6 ساعات قبل الدخول (%)\n", md(launch[launch.target_pct.isin([0, 10, 20])]), "\n### استرجاع الانطلاقات (هل سبقتها إشارة خلال 48 شمعة؟)\n", md(recall),
     "\n## 4. Walk-forward (انتقاء شهري موسّع، تطوير+تحقق)\n", md(wf_summary), "\n## 5. إعادة تقييم نماذج الجولات السابقة (الجزء النهائي) برسوم الـAPI\n", md(recost_tbl)]
open(f"{RES}/ANALYSIS.md", "w").write("\n".join(L)); print("\n".join(L)[:6000])
