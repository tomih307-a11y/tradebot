"""PMO events v2: failed_bounce_below/above (pre-registered definition, see PREREG_PMO_4_20_10.md section 3). Applied identically to every PMO setting.
failed_bounce_below (expected dir -1): PMO<0 throughout the last WZ bars (no sign change), PMO is not within touch distance of zero (|P|/sigma > b at its max over WZ bars),
  a measurable bounce happened (max(P[j-PK+1..j]) - min(P[j-TR+1..j]) >= R*sigma[j]) and PMO crosses below its Signal at bar j (known at close of j).
failed_bounce_above (+1) is the mirror image. One event per Signal crossover (a crossover needs a preceding opposite state, so episodes cannot repeat)."""
import numpy as np
import pmo_lib as L
R_, TR_, PK_, WZ_, B_ = 0.5, 15, 5, 10, 0.08

def detect_failed_bounce(p, sg, sigma=None, r=R_, tr=TR_, pk=PK_, wz=WZ_, b=B_):
    p = np.asarray(p, float); sg = np.asarray(sg, float); sigma = L.rolling_sigma(p) if sigma is None else sigma; ev = []
    for j in range(max(tr, wz) + 1, len(p)):
        if np.isnan(p[j]) or np.isnan(sg[j]) or np.isnan(sigma[j]) or sigma[j] <= 0 or np.isnan(sg[j - 1]) or np.isnan(p[j - 1]): continue
        w = p[j - wz + 1:j + 1]
        if np.isnan(w).any(): continue
        if p[j] < sg[j] and p[j - 1] >= sg[j - 1] and (w < 0).all():              # bearish crossover under zero
            if np.abs(w.max()) / sigma[j] <= b: continue                             # that would be a touch, not a failed bounce
            if p[j - pk + 1:j + 1].max() - p[j - tr + 1:j + 1].min() >= r * sigma[j]: ev.append((j, "failed_bounce_below", -1))
        elif p[j] > sg[j] and p[j - 1] <= sg[j - 1] and (w > 0).all():            # bullish crossover above zero
            if np.abs(w.min()) / sigma[j] <= b: continue
            if p[j - tr + 1:j + 1].max() - p[j - pk + 1:j + 1].min() >= r * sigma[j]: ev.append((j, "failed_bounce_above", 1))
    return ev
