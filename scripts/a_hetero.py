"""Table S8: heterogeneity tests from fully stratified models (all covariates x subgroup, separate baseline hazards),
which reproduce the subgroup-specific estimates; compared with simple product-term models."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from lib import CORE
from lifelines import CoxPHFitter
d = pd.read_pickle("work/cohort.pkl")
d["old"] = (d.age >= 65).astype(int); d["rob"] = (d.FI0 <= 0.10).astype(int); d["den"] = d.denture0.fillna(0).astype(int)
out = {}
for lab, g in [("age>=65", "old"), ("female", "female"), ("FI<=0.10", "rob"), ("denture", "den")]:
    x = d.copy(); covs = [c for c in CORE if c != g]
    x["chew_g"] = x.poor_chew * x[g]
    cols = ["poor_chew", "chew_g"]
    for c in covs:
        x[c + "_g"] = x[c] * x[g]; cols += [c, c + "_g"]
    c = CoxPHFitter().fit(x[["time", "ev", g] + cols], "time", "ev", strata=[g])
    s = c.summary.loc["chew_g"]
    out[lab] = dict(ratio=f"{np.exp(s.coef):.2f} ({np.exp(s['coef lower 95%']):.2f}-{np.exp(s['coef upper 95%']):.2f})", p=float(s.p),
                    hr_g0=f"{np.exp(c.params_['poor_chew']):.2f}", hr_g1=f"{np.exp(c.params_['poor_chew'] + c.params_['chew_g']):.2f}")
json.dump(out, open("work/a_hetero.json", "w"), indent=1); print(json.dumps(out, indent=1))
