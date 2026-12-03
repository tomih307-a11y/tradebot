"""Pre-declared exploratory hypothesis H_long (PREREG §11): 15m baseline cell T0_R0_N0, LONG only, tested on the SECONDARY universe (final period). python3 rev_hlong.py DATA_ROOT OUTDIR"""
import json, sys
import numpy as np, pandas as pd
import rev_stats as S
root, out = sys.argv[1:3]; U = set(json.load(open(f"{root}/universe.json"))["secondary"])
raw = S.load(root, "final", "Min15", U); df, ok = S.prep(raw); [S.add_r(df, s) for s in S.SLIPS]
sub = df[ok & (df.window == "final") & (df.dir == 1)].copy(); rows = []
for s in S.SLIPS: st = S.cell_stats(sub, s); st.update(slip=s); rows.append(st)
p = pd.DataFrame(rows); p.to_csv(f"{out}/h_long_secondary.csv", index=False); print(p[["slip", "n", "contracts", "win", "exp_R", "ci_lo", "ci_hi", "pf", "gross_exp_R", "ctrl_exp_R", "diff_R", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
s = S.SLIPS[2]; R = sub[f"R_{s}"]; half = sub.sig_time.median(); top5 = sub.groupby("sym")[f"R_{s}"].sum().sort_values(ascending=False).index[:5]; bm = sub.groupby("month")[f"R_{s}"].sum().idxmax(); st = [x for x in rows if x["slip"] == s][0]
crit = {"exp>0 & CI lo>0 @0.20%": st["exp_R"] > 0 and st["ci_lo"] > 0, "n>=200": len(sub) >= 200, "beats random (paired CI lo>0)": st["diff_R"] > 0 and st["diff_lo"] > 0, "no top5 contracts >0": sub[~sub.sym.isin(top5)][f"R_{s}"].mean() > 0, "no best month >0": sub[sub.month != bm][f"R_{s}"].mean() > 0,
        "both halves >0": sub[sub.sig_time <= half][f"R_{s}"].mean() > 0 and sub[sub.sig_time > half][f"R_{s}"].mean() > 0}
print(crit, "=>", "ACCEPTED" if all(crit.values()) else "REJECTED"); json.dump({k: bool(v) for k, v in crit.items()}, open(f"{out}/h_long_criteria.json", "w"))
