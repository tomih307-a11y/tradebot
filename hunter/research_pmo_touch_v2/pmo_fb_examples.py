"""Visual check of the failed_bounce definition on the user's confirmed BTC 1D examples (setting s35 and s4). No performance measured."""
import json, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import pmo_lib as L, pmo_fetch as F, pmo_events2 as E2
U = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())
now = int(time.time()) // 86400 * 86400
d = F.klines("BTC_USDT", "Day1", now - 8 * 365 * 86400, now).reset_index(drop=True)
out = dict(first=int(d.time.iloc[0]), first_utc=time.strftime("%Y-%m-%d", time.gmtime(int(d.time.iloc[0]))), bars=len(d), results={})
EX = [("2025-10-28", "below"), ("2025-11-11", "below"), ("2022-06-09", "below"), ("2022-01-15", "below"), ("2025-01-16", "above"), ("2020-12-16", "above")]
fig, axs = plt.subplots(len(EX), 2, figsize=(16, 3.2 * len(EX)))
for c, (name, (l1)) in enumerate((("s35", 35), ("s4", 4))):
    p, s = L.pmo(d.close.values, len1=l1); sig = L.rolling_sigma(p); fb = E2.detect_failed_bounce(p, s, sig, r=0.25); allfb = {}
    sweep = {}
    for rr in (0.0, 0.1, 0.25, 0.5):
        f2 = E2.detect_failed_bounce(p, s, sig, r=rr); res = {"n": len(f2), "per_year": round(len(f2) / (len(d) / 365), 1), "hits": {}}
        for ds, kind in EX:
            t0 = U(ds); res["hits"][ds] = [(int(d.time.iloc[j] - t0) // 86400, t) for j, t, dr in f2 if 0 <= int(d.time.iloc[j] - t0) <= 12 * 86400 and (dr < 0) == (kind == "below")]
        sweep[str(rr)] = res
    out.setdefault("sweep", {})[name] = sweep
    out["results"][name] = dict(n_failed=len(fb), n_below=sum(1 for e in fb if e[2] < 0), n_above=sum(1 for e in fb if e[2] > 0), bars=len(d), examples={})
    for k, (ds, kind) in enumerate(EX):
        t0 = U(ds); i0 = int(np.searchsorted(d.time.values, t0))
        if i0 >= len(d) or d.time.iloc[i0] != t0: out["results"][name]["examples"][ds] = "date_not_in_data"; continue
        near = [(int(d.time.iloc[j] - t0) // 86400, t) for j, t, dr in fb if abs(int(d.time.iloc[j] - t0)) <= 6 * 86400]
        out["results"][name]["examples"][ds] = dict(P=round(float(p[i0]), 2), S=round(float(s[i0]), 2), z=round(float(abs(p[i0]) / sig[i0]), 2) if sig[i0] > 0 else None, failed_within_6d=near)
        lo, hi = max(0, i0 - 60), min(len(d), i0 + 25); ax = axs[k, c]; ax.plot(d.time.iloc[lo:hi], p[lo:hi], label="PMO"); ax.plot(d.time.iloc[lo:hi], s[lo:hi], label="Signal"); ax.axhline(0, color="k", lw=.6)
        ax.axvline(t0, color="gray", ls="--"); ax2 = ax.twinx(); ax2.plot(d.time.iloc[lo:hi], d.close.values[lo:hi], color="#bbb", lw=1)
        for j, t, dr in fb:
            if lo <= j < hi: ax.scatter([d.time.iloc[j]], [p[j]], color="red" if dr < 0 else "green", s=60, zorder=5)
        ax.set_title(f"{name} {ds} ({kind}) user-confirmed; dots = detected failed_bounce"); ax.set_xticks([])
plt.tight_layout(); plt.savefig("fb_examples.png", dpi=80)
json.dump(out, open("fb_examples.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
