import sys, glob, json, os
sys.argv=sys.argv[:1]; sys.path.insert(0,"/home/user/tradebot/hunter/research_pmo_touch_v2"); sys.path.insert(0,"/home/user/tradebot/hunter/research_reversal")
import numpy as np, pandas as pd, pmo_new as N
SC="/tmp/claude-0/-home-user-tradebot/404aae1c-f280-5fc4-8ca3-d8dcc4a52009/scratchpad/r0x/phase_new_4_20_10/raw"
meta=[json.load(open(f)) for f in sorted(glob.glob(SC+"/meta/*.json"))]; okm={m["sym"] for m in meta if m.get("ok")}; print("meta files",len(meta),"ok",len(okm))
d1ok={m["sym"] for m in meta if m.get("ok") and m.get("d1",0)>=400}; print("ok & d1>=400:",len(d1ok))
print("keys in meta[0]:", sorted(meta[0].keys())[:12])
fs=sorted(glob.glob(SC+"/trades/*.csv.gz")); L=[]
for f in fs:
    try: L.append(pd.read_csv(f).assign(sym=os.path.basename(f)[:-7]))
    except pd.errors.EmptyDataError: pass
r=pd.concat(L,ignore_index=True); print("empty files skipped:",len(fs)-len(L)); print("R0 rows total",len(r))
r=r[(r.fam=="AT")&r.scen.isin(["A","B"])]; print("AT & A/B rows",len(r), "syms",r.sym.nunique())
T=r.sig_time; CUT1,CUT2=N.CUT1,N.CUT2
win=np.where(T<CUT1-86400,"dev",np.where((T>=CUT1)&(T<CUT2-86400),"val","x"))
r["window"]=win; print("rows by window (decision time):",dict(pd.Series(win).value_counts()))
print("rows with sig_time >= CUT2 (Final-era signals; count only, dropped before use):",int((T>=CUT2).sum()), " in gap/other 'x':",int((win=="x").sum()))
print("rows with entry_time >= CUT2 among dev/val rows:",int(((r.window!="x")&(r.entry_time>=CUT2)).sum()))
v=r[r.window=="val"]; mon=pd.to_datetime(v.sig_time,unit="s").dt.strftime("%Y-%m")
print("VAL rows whose signal month is 2026-09 (their ctrl pool, built from the whole month, can include bars >= CUT2):",int((mon=="2026-09").sum()),"of",len(v), " ok trades:",int(((mon=="2026-09")&(v.status=="ok")).sum()))
last48=v[v.sig_time>=CUT2-86400-48*3600]; print("VAL rows in the last 48h before CUT2-1d:",len(last48)," ok:",int((last48.status=="ok").sum())," skipped_overlap:",int((last48.status=="skipped_overlap").sum()))
print("alerts (ta) near end: R0 t_alert >= CUT2-1d among val rows:",int((v.t_alert>=CUT2-86400).sum()))
dup=r.duplicated(["sym","setting","scen","t_alert","sig_time"]).sum(); print("R0 duplicate keys:",int(dup))
ok=r[(r.status=="ok")&(r.window!="x")].drop_duplicates(["sym","setting","scen","t_alert","sig_time"]); ok["R"]=(ok.gross-2*ok.taker-2*0.001-ok.fund)/ok.rf
ok2=ok[~((ok.window=="val")&(ok.sig_time>=CUT2-86400-48*3600))]
t=pd.DataFrame(dict(n=ok.groupby(["setting","scen"]).R.size(), meanR=ok.groupby(["setting","scen"]).R.mean().round(3), n_excl48=ok2.groupby(["setting","scen"]).R.size(), meanR_excl48=ok2.groupby(["setting","scen"]).R.mean().round(3))); print(t.to_string())
