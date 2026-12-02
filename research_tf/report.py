"""Builds results/REPORT.md, comparison.csv and the detail CSVs from the frozen run. Read-only: never changes any rule."""
import json, os
import numpy as np
import pandas as pd
import common as C
import run_all as R
from stats import metrics, cluster_ci, mdd

RES = R.RES; pd.set_option("display.width", 250)
def rd(n):
    import os
    return pd.read_csv(f"{RES}/{n}.csv" if os.path.exists(f"{RES}/{n}.csv") else f"{RES}/{n}.csv.gz")
fz = json.load(open(R.FROZEN))
dv = rd("trades_devval"); sg_dv = rd("signals_devval")
fa = rd("trades_frozen_all"); sg_fa = rd("signals_frozen_all"); ct = pd.read_csv(f"{RES}/controls.csv")
for d in (dv, fa): d["coin"] = d["sym"].str.split("#").str[0]
DAYS = dict(dev=(R.CUT1 - R.MARGIN * R.STEP - R.T0) / 86400, val=(R.CUT2 - R.CUT1 - R.MARGIN * R.STEP) / 86400, final=(R.T1 - R.CUT2) / 86400)
dt = lambda t: pd.to_datetime(t, unit="s").strftime("%Y-%m-%d")
out = []


def md(df, floatfmt=3):
    if df is None or len(df) == 0: return "(لا بيانات)"
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f": df[c] = df[c].map(lambda v: "" if pd.isna(v) else (f"{v:.{floatfmt}f}"))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join(["---"] * len(df.columns)) + "|\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values)


def sel_sig(sg, m, v, w):
    s = sg[(sg.model == m) & (sg.variant == v) & (sg.window == w)]; return len(s)


def week(df): return pd.to_datetime(df["t_entry"], unit="s").dt.strftime("%G-%V")


def diff_ci(a, b, B=2000, seed=3):
    """difference of mean R (a-b) with a week-cluster bootstrap over the union of weeks"""
    if len(a) < 10 or len(b) < 10: return (np.nan, np.nan, np.nan)
    wa, wb = week(a), week(b); wk = sorted(set(wa) | set(wb)); rng = np.random.default_rng(seed)
    sa = a.groupby(wa).R.agg(["sum", "count"]).reindex(wk).fillna(0); sb = b.groupby(wb).R.agg(["sum", "count"]).reindex(wk).fillna(0)
    idx = rng.integers(0, len(wk), size=(B, len(wk)))
    d = sa["sum"].values[idx].sum(1) / np.maximum(sa["count"].values[idx].sum(1), 1) - sb["sum"].values[idx].sum(1) / np.maximum(sb["count"].values[idx].sum(1), 1)
    return (a.R.mean() - b.R.mean(), *np.percentile(d, [2.5, 97.5]))


# ------------------------------------------------------------------ 1. frozen configs: dev / val / final
rows, crit_rows, cost_rows = [], [], []
for m, cfg in fz["models"].items():
    if not cfg: continue
    v, x = cfg["variant"], cfg["exit"]
    for w in ("dev", "val", "final"):
        t = fa[(fa.model == m) & (fa.variant == v) & (fa.exit == x) & (fa.window == w)]
        met = metrics(t, DAYS[w], sel_sig(sg_fa, m, v, w)); met.update(model=m, variant=v, exit=x, window=w)
        c = ct[(ct.model == m) & (ct.variant == v) & (ct.exit == x) & (ct.window == w)]
        met["ctrl_R"] = c.R_ctrl.mean() if len(c) else np.nan; met["n_ctrl_pairs"] = len(c)
        rows.append(met)
comp = pd.DataFrame(rows)
cols = ["model", "variant", "exit", "window", "n_signals", "n_trades", "win", "avg_win_R", "avg_loss_R", "exp_R", "ci_lo", "ci_hi", "exp_pct", "pf", "mdd_R", "sharpe_m", "sharpe_w", "reach1", "reach2", "reach3", "dur_h",
        "fee_pct", "slip_pct", "fund_pct", "gross_pct", "risk_pct", "signals_per_day", "trades_per_day", "ctrl_R", "n_ctrl_pairs"]
comp = comp[[c for c in cols if c in comp.columns]]; comp.to_csv(f"{RES}/comparison.csv", index=False)


def accept(m, v, x):
    t = fa[(fa.model == m) & (fa.variant == v) & (fa.exit == x) & (fa.window == "final")].sort_values("t_exit")
    if len(t) == 0: return dict(model=m, verdict="لا صفقات")
    met = metrics(t, DAYS["final"]); half = len(t) // 2
    h1, h2 = t.iloc[:half].R.mean(), t.iloc[half:].R.mean()
    no5 = np.sort(t.R.values)[:-5].mean() if len(t) > 5 else np.nan
    top5c = t.groupby("coin").R.sum().sort_values(ascending=False).index[:5]; noc = t[~t.coin.isin(top5c)].R.mean() if t.coin.nunique() > 5 else np.nan
    cost15 = t["R_1.5"].mean(); cost20 = t["R_2.0"].mean()
    ratio = met["total_R"] / met["mdd_R"] if met["mdd_R"] > 0 else np.nan
    checks = {"توقع>0 وCI>0": met["exp_R"] > 0 and met["ci_lo"] > 0, "PF>1.2": met["pf"] > 1.2, "n≥100": len(t) >= 100, "نصفا الفترة موجبان": h1 > 0 and h2 > 0,
              "بدون أفضل 5 صفقات>0": bool(no5 > 0), "بدون أفضل 5 عملات>0": bool(noc > 0), "إجمالي R/أقصى تراجع≥1.5": bool(ratio >= 1.5), "موجب عند تكلفة 1.5×": cost15 > 0}
    return dict(model=m, variant=v, exit=x, n=len(t), exp_R=met["exp_R"], ci=f"{met['ci_lo']:+.2f}..{met['ci_hi']:+.2f}", pf=met["pf"], h1=h1, h2=h2, no_top5=no5, no_top5_coins=noc, R_cost15=cost15, R_cost20=cost20, total_over_mdd=ratio,
                passed=sum(checks.values()), of=len(checks), verdict="✅ مقبول" if all(checks.values()) else "❌ مرفوض", **{k: ("✅" if vv else "❌") for k, vv in checks.items()})


acc = pd.DataFrame([accept(m, c["variant"], c["exit"]) for m, c in fz["models"].items() if c]); acc.to_csv(f"{RES}/acceptance_final.csv", index=False)

# cost sensitivity (R expectancy) per frozen config and window
for m, cfg in fz["models"].items():
    if not cfg: continue
    for w in ("val", "final"):
        t = fa[(fa.model == m) & (fa.variant == cfg["variant"]) & (fa.exit == cfg["exit"]) & (fa.window == w)]
        if len(t): cost_rows.append(dict(model=m, variant=cfg["variant"], window=w, n=len(t), R_1x=t["R_1.0"].mean(), R_1_5x=t["R_1.5"].mean(), R_2x=t["R_2.0"].mean(), gross_pct=t.gross.mean()))
costs = pd.DataFrame(cost_rows)

# ------------------------------------------------------------------ 2. other exits of the frozen entry variant (informational)
ex_rows = []
for m, cfg in fz["models"].items():
    if not cfg: continue
    for x in C.EXITS:
        for w in ("val", "final"):
            t = fa[(fa.model == m) & (fa.variant == cfg["variant"]) & (fa.exit == x) & (fa.window == w)]
            if len(t) >= 5: ex_rows.append(dict(model=m, variant=cfg["variant"], exit=x, window=w, n=len(t), win=(t.R > 0).mean() * 100, exp_R=t.R.mean(), pf=t[t.R > 0].R.sum() / abs(t[t.R <= 0].R.sum()) if (t.R <= 0).any() else np.inf))
exits = pd.DataFrame(ex_rows)

# ------------------------------------------------------------------ 3. monthly / coin / regime (pooled dev+val+final, frozen configs)
btc = C.load_raw("BTC_USDT", "1d"); bt, bc = btc[:, 0], btc[:, 4]
def regime(t):
    k = np.searchsorted(bt, t) - 1
    if k < 31: return "?"
    r = bc[k] / bc[k - 30] - 1; return "صاعد" if r > 0.08 else "هابط" if r < -0.08 else "جانبي"
mo_rows, coin_rows, reg_rows = [], [], []
for m, cfg in fz["models"].items():
    if not cfg: continue
    t = fa[(fa.model == m) & (fa.variant == cfg["variant"]) & (fa.exit == cfg["exit"])].copy(); t["month"] = pd.to_datetime(t.t_entry, unit="s").dt.strftime("%Y-%m"); t["reg"] = t.t_entry.map(regime)
    for k, g in t.groupby("month"): mo_rows.append(dict(model=m, month=k, n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100, total_R=g.R.sum()))
    for k, g in t.groupby("reg"): reg_rows.append(dict(model=m, regime=k, n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100))
    cg = t.groupby("coin").R.agg(["count", "mean", "sum"]).sort_values("sum"); cg = cg[cg["count"] >= 5]
    coin_rows.append(dict(model=m, coins_ge5=len(cg), coins_positive=int((cg["sum"] > 0).sum()), worst3=", ".join(f"{i[:-5]}({r['sum']:+.1f}R)" for i, r in cg.head(3).iterrows()), best3=", ".join(f"{i[:-5]}({r['sum']:+.1f}R)" for i, r in cg.tail(3).iterrows())))
months, coins_t, regs = pd.DataFrame(mo_rows), pd.DataFrame(coin_rows), pd.DataFrame(reg_rows)
months.to_csv(f"{RES}/by_month.csv", index=False); regs.to_csv(f"{RES}/by_regime.csv", index=False)
fa.groupby(["model", "variant", "exit", "coin"]).R.agg(["count", "mean", "sum"]).reset_index().to_csv(f"{RES}/by_coin.csv", index=False)

# ------------------------------------------------------------------ 4. exclusions (frozen variants)
ex_sig = []
for m, cfg in fz["models"].items():
    if not cfg: continue
    for w in ("dev", "val", "final"):
        s = sg_fa[(sg_fa.model == m) & (sg_fa.variant == cfg["variant"]) & (sg_fa.window == w)]
        vc = s.status.value_counts().to_dict(); rs = {}
        for r in s[s.status == "filled"].reasons.fillna("").str.split(";").explode():
            if r and r.startswith(cfg["exit"] + ":"): k = r.split(":")[1]; rs[k] = rs.get(k, 0) + 1
        ex_sig.append(dict(model=m, variant=cfg["variant"], window=w, signals=len(s), **{k: vc.get(k, 0) for k in ("unfilled", "cancelled", "chase", "overlap")}, **{f"{k} ({cfg['exit']})": v for k, v in rs.items()}))
excl = pd.DataFrame(ex_sig).fillna(0)

# ------------------------------------------------------------------ 5. random-control comparison (paired per trade)
cc_rows = []
for m, cfg in fz["models"].items():
    if not cfg: continue
    for w in ("dev", "val", "final"):
        c = ct[(ct.model == m) & (ct.variant == cfg["variant"]) & (ct.exit == cfg["exit"]) & (ct.window == w)].copy()
        if len(c) < 15: continue
        c["R"] = c.R_signal - c.R_ctrl; c["coin"] = c.sym.str.split("#").str[0]
        lo, hi = cluster_ci(c.R.values, week(c), c.coin)
        cc_rows.append(dict(model=m, window=w, n=len(c), signal_R=c.R_signal.mean(), matched_random_R=c.R_ctrl.mean(), diff=c.R.mean(), ci=f"{lo:+.2f}..{hi:+.2f}"))
cc = pd.DataFrame(cc_rows)

# ------------------------------------------------------------------ 6. section 10: earliest entry (dev+val only, paired on the same sweep event)
def pair(vA, vB, x, label):
    a = dv[(dv.variant == vA) & (dv.exit == x)].drop_duplicates(["ev"] if "ev" in dv.columns else None); b = dv[(dv.variant == vB) & (dv.exit == x)]
    j = a.merge(b, on="ev", suffixes=("_a", "_b"))
    if len(j) < 20: return dict(comparison=label, exit=x, n_common=len(j))
    A = j[["R_a", "t_entry_a", "sym_a"]].rename(columns={"R_a": "R", "t_entry_a": "t_entry", "sym_a": "sym"}); B = j[["R_b", "t_entry_b", "sym_b"]].rename(columns={"R_b": "R", "t_entry_b": "t_entry", "sym_b": "sym"})
    dlt = (j.R_a - j.R_b); tmp = A.copy(); tmp["R"] = dlt.values
    lo, hi = cluster_ci(tmp.R.values, week(tmp), tmp.sym.str.split("#").str[0])
    return dict(comparison=label, exit=x, n_common=len(j), R_first=A.R.mean(), R_second=B.R.mean(), diff=dlt.mean(), ci=f"{lo:+.2f}..{hi:+.2f}")
tim = []
for x in ("X1", "X2"):
    for vB in ("TIM_T1", "TIM_T2", "F_edge", "F_mid", "E_R50", "E_R38"):
        tim.append(pair("TIM_T0", vB, x, f"T0 (بعد الاستعادة) ← {vB}"))
    tim.append(pair("TIM_T1", "TIM_T2", x, "T1 ← T2"))
    tim.append(pair("F_edge", "F_mid", x, "FVG حد أول ← 50%"))
tim = pd.DataFrame(tim)
fill = []
for v in ("TIM_T0", "TIM_T1", "TIM_T2", "F_edge", "F_mid", "E_R38", "E_R50", "E_R62"):
    s = sg_dv[sg_dv.variant == v]; tot = len(s); fl = (s.status == "filled").sum()
    t = dv[(dv.variant == v) & (dv.exit == "X1")]
    fill.append(dict(variant=v, orders=tot, filled=fl, fill_rate=fl / tot * 100 if tot else np.nan, trades_X1=len(t), exp_R_X1=t.R.mean() if len(t) else np.nan, win_X1=(t.R > 0).mean() * 100 if len(t) else np.nan, risk_pct=t.risk_pct.mean() if len(t) else np.nan))
fill = pd.DataFrame(fill)

# H: compression vs non (dev+val)
hc = []
for x in ("X1", "X2"):
    for tg in ("T0", "T1"):
        a = dv[(dv.variant == f"H_comp_{tg}") & (dv.exit == x)]; b = dv[(dv.variant == f"H_non_{tg}") & (dv.exit == x)]
        d, lo, hi = diff_ci(a, b); hc.append(dict(entry=tg, exit=x, n_comp=len(a), R_comp=a.R.mean(), n_non=len(b), R_non=b.R.mean(), diff=d, ci=f"{lo:+.2f}..{hi:+.2f}"))
hc = pd.DataFrame(hc)
# E: volume effect
ev_ = []
for x in ("X1", "X3"):
    t = dv[(dv.variant == "E_R50_v1") & (dv.exit == x)].copy()
    t["bucket"] = pd.cut(t["vr_disp"], [0, 2, 3, 100], labels=["1-2×", "2-3×", "≥3×"])
    for k, g in t.groupby("bucket", observed=True): ev_.append(dict(exit=x, vol_ratio_disp=str(k), n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100))
ev_ = pd.DataFrame(ev_)
# G: close strength
g_ = []
for x in ("X1", "X3"):
    t = dv[(dv.variant == "G_any") & (dv.exit == x)].copy(); t["bucket"] = pd.cut(t["clv"], [-0.01, 0.25, 0.5, 0.75, 1.01], labels=["0-.25", ".25-.5", ".5-.75", ".75-1"])
    for k, g in t.groupby("bucket", observed=True): g_.append(dict(exit=x, clv=str(k), n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100))
    for k, g in t.groupby("same_bar"): g_.append(dict(exit=x, clv=f"same_bar={k}", n=len(g), exp_R=g.R.mean(), win=(g.R > 0).mean() * 100))
g_ = pd.DataFrame(g_)
# all variants x exits (dev vs val)
allv = dv.groupby(["model", "variant", "exit", "window"]).R.agg(["count", "mean"]).unstack("window"); allv.columns = [f"{a}_{b}" for a, b in allv.columns]; allv = allv.reset_index(); allv.to_csv(f"{RES}/all_variants_devval.csv", index=False)

# ------------------------------------------------------------------ write REPORT.md
L = ["# التقرير — إطار "+C.FRAME+" (نفس منهجية الجولة الثانية)\n",
     f"- البيانات: {len(R.SYMS)} عملة (DCTY مستبعدة)، إطار {C.FRAME}، {dt(R.T0)} → {dt(R.T1)}. التقسيم: تطوير حتى {dt(R.CUT1)} · تحقق حتى {dt(R.CUT2)} · **نهائي {dt(R.CUT2)} → {dt(R.T1)}** (فُتح مرة واحدة بعد التثبيت). فاصل purge 24 ساعة قبل كل حد.",
     f"- القواعد مثبتة: `config_frozen.json` (sha256 {fz['rules_sha256'][:16]}…، {fz['frozen_utc']} UTC). لا بيانات مستقبلية: `test_lookahead.py` ناجح (121,901 أمر، 40 نقطة قطع، 0 إخفاق).",
     "- التكاليف: رسوم 0.16% + انزلاق خروج 0.10% + انزلاق دخول 0.10% (أوامر السوق فقط) + تمويل 0.01%/8س. حساسية 1.5× و2× على (الرسوم+الانزلاق).\n",
     "## 1. الإعدادات المثبتة (اختيار على التحقق فقط)\n", md(pd.DataFrame([dict(model=m, **{k: v for k, v in c.items() if k in ('variant', 'exit', 'sel_exp_R', 'n_sel', 'basis')}) for m, c in fz['models'].items() if c])),
     "\n## 2. النتائج: تطوير | تحقق | **نهائي** (المخرج المثبت)\n", md(comp[["model", "variant", "exit", "window", "n_signals", "n_trades", "win", "avg_win_R", "avg_loss_R", "exp_R", "ci_lo", "ci_hi", "pf", "mdd_R", "sharpe_m", "reach1", "reach2", "reach3", "dur_h", "signals_per_day", "ctrl_R"]]),
     "\n## 3. معايير القبول على الجزء النهائي المحجوز\n", md(acc[["model", "variant", "exit", "n", "exp_R", "ci", "pf", "h1", "h2", "no_top5", "no_top5_coins", "R_cost15", "R_cost20", "total_over_mdd", "passed", "of", "verdict"]]),
     "\n### تفصيل الشروط\n", md(acc[[c for c in acc.columns if c in ("model", "توقع>0 وCI>0", "PF>1.2", "n≥100", "نصفا الفترة موجبان", "بدون أفضل 5 صفقات>0", "بدون أفضل 5 عملات>0", "إجمالي R/أقصى تراجع≥1.5", "موجب عند تكلفة 1.5×")]]),
     "\n## 4. مقارنة بالدخول العشوائي المطابق (نفس العملة والشهر والمخاطرة والهدف والتكاليف، 20 سحبة لكل صفقة)\n", md(cc),
     "\n## 5. حساسية التكاليف (R لكل صفقة)\n", md(costs),
     "\n## 6. المخارج الأربعة للإعداد المثبت (للإعلام؛ لا يدخل في القبول)\n", md(exits),
     "\n## 7. النتائج الشهرية والأنظمة والعملات (مجمّعة تطوير+تحقق+نهائي)\n", md(months), "\n", md(regs), "\n", md(coins_t),
     "\n## 8. أسباب الاستبعاد وعدد الإشارات (الإعدادات المثبتة)\n", md(excl),
     "\n## 9. أبكر دخول بعد سحب السيولة (تطوير+تحقق فقط، مقارنة مقترنة على نفس حدث السحب)\n", md(fill), "\n", md(tim),
     "\n### H: هل يحسّن الانضغاط السابق جودة الدخول؟ (تطوير+تحقق)\n", md(hc),
     "\n### E: أثر حجم الاندفاع (تطوير+تحقق، E_R50 بلا شرط حجم مقسّمة حسب نسبة الحجم)\n", md(ev_),
     "\n### G: قوة الإغلاق (تطوير+تحقق)\n", md(g_)]
open(f"{RES}/REPORT_body.md", "w").write("\n".join(L))
print("\n".join(L))
