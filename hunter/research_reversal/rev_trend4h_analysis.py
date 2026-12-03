"""PREREG_REVERSAL_TREND4H analysis. Run ONCE when the window has >= 90 days and >= 300 closed T4 trades (the script refuses otherwise unless --force-peek, which prints nothing but counts).
python3 rev_trend4h_analysis.py DATA_ROOT OUTDIR   (DATA_ROOT contains fwd/Min15/*.csv.gz and universe.json)"""
import json, sys, os
import numpy as np, pandas as pd
import rev_stats as S
root, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
U = set(json.load(open(f"{root}/universe.json"))["primary"])
raw = S.load(root, "fwd", "Min15", U)
if raw.empty: sys.exit("no data")
raw["t4"] = raw["t4"].eq(True) if "t4" in raw else False
df, ok = S.prep(raw); [S.add_r(df, s) for s in S.SLIPS]
df = df[ok]; days = (df.sig_time.max() - S.E_END) / 86400; t4 = df[df.t4]; n4 = len(t4)
print(f"window {days:.0f} days, T4 trades {n4}, T0 trades {len(df)}")
if "--force-peek" not in sys.argv and (days < 90 or n4 < 300): sys.exit("NOT READY: need >=90 days and >=300 T4 trades (PREREG). No results printed.")
rows = {}
for name, sub in (("T4", t4), ("T0", df)):
    for s in S.SLIPS:
        st = S.cell_stats(sub, s); st.update(cell=name, slip=s); rows[(name, s)] = st
pd.DataFrame(rows.values()).to_csv(f"{out}/trend4h_cells.csv", index=False)
p, w = S.PRIMARY, S.SLIPS[2]; st, st2, t0 = rows[("T4", p)], rows[("T4", w)], rows[("T0", p)]
day = pd.to_datetime(t4.sig_time, unit="s").dt.strftime("%Y-%m-%d")
# day+contract clustered CI (wider)
lo, hi, _ = S.cluster_boot(t4[f"R_{p}"].values, day.values, t4.sym.values)
top3 = day.groupby(day).size().index  # placeholder to keep index; real top3 by R sum below
bd = t4[f"R_{p}"].groupby(day).sum().sort_values(ascending=False).index[:3]; no_top3 = t4[~day.isin(bd)][f"R_{p}"].mean()
bm = t4.groupby("month")[f"R_{p}"].sum().idxmax(); months = t4.month.nunique(); half = t4.sig_time.median()
side = {d: t4[t4.dir == d][f"R_{p}"].mean() for d in (1, -1)}
srt = t4.sort_values("exit_time"); rr = srt[f"R_{p}"].values
# 2% risk account sim with <=5 concurrent trades
eq = 100.0; peak = 100.0; mdd_ = 0.0; open_ = []
for _, r in srt.sort_values("entry_time").iterrows():
    open_ = [x for x in open_ if x > r.entry_time]
    if len(open_) >= 5: continue
    open_.append(r.exit_time); eq *= 1 + 0.02 * r[f"R_{p}"]; peak = max(peak, eq); mdd_ = max(mdd_, 1 - eq / peak)
crit = {"1 exp>0 & day/contract CI lo>0 @0.10%": st["exp_R"] > 0 and lo > 0, "2 exp>0 @0.20%": st2["exp_R"] > 0,
        "3 beats random (diff CI lo>0)": st["diff_R"] > 0 and st["diff_lo"] > 0, "4 beats T0 (exp diff>0)": st["exp_R"] > t0["exp_R"],
        "5 no best 3 days >0": no_top3 > 0, "6 no best month >0 (if >=3 months) and both halves >0": (months < 3 or t4[t4.month != bm][f"R_{p}"].mean() > 0) and t4[t4.sig_time <= half][f"R_{p}"].mean() > 0 and t4[t4.sig_time > half][f"R_{p}"].mean() > 0,
        "7 LONG and SHORT each >= -0.05R": min(side.values()) >= -0.05, "8 PF>1.2 and sim DD<35%": st["pf"] > 1.2 and mdd_ < 0.35}
res = dict(days=float(days), n_T4=int(n4), exp_R_010=st["exp_R"], ci_day_contract=[float(lo), float(hi)], exp_R_020=st2["exp_R"], T0_exp=t0["exp_R"], no_top3_days=float(no_top3), sides={str(k): float(v) for k, v in side.items()}, sim_final_equity=eq, sim_mdd=mdd_)
print(json.dumps(res, indent=1)); print({k: bool(v) for k, v in crit.items()}, "=>", "ACCEPTED" if all(crit.values()) else "REJECTED")
json.dump(dict(result=res, criteria={k: bool(v) for k, v in crit.items()}, verdict="ACCEPTED" if all(crit.values()) else "REJECTED"), open(f"{out}/trend4h_verdict.json", "w"), indent=1)
