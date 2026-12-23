"""Design-weighted analysis: weight summary, sandwich variance, and a person-level bootstrap kept as a check.
The reported survey-weighted estimates (Table 2) come from a_weighted2.py, which uses the full weight in every replicate.
Weight = baseline (wave 1) cross-sectional weight x stabilized IPCW for non-death dropout (from a1_attrition.py, counting-process data).
Variance: (i) robust sandwich clustered by enumeration district (PSU); (ii) Rao-Wu rescaling bootstrap
(PSUs resampled with replacement within strata = province x urban/rural x housing type), 200 replicates."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE, hr_row, fmt
from lifelines import CoxPHFitter
d = pd.read_pickle(sys.argv[2]); cp = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
rng = np.random.default_rng(11)
out = {}
# PSU nesting check
st_per_ed = d.groupby("ed").stratum.nunique()
out["eds"] = int(d.ed.nunique()); out["strata"] = int(d.stratum.nunique())
out["eds_spanning_>1_stratum"] = int((st_per_ed > 1).sum())
d["stratum_ed"] = d.ed.map(d.groupby("ed").stratum.agg(lambda s: s.value_counts().index[0]))   # majority stratum
cp = cp.merge(d[["pid", "wt0", "ed", "stratum_ed", "evd"]], on="pid")
cp["W"] = cp.wt0 * cp.sw_t
d["W"] = d.wt0


def fit_cp(df, covs, wcol="W", cluster="ed"):
    cols = ["start", "stop", "ev_int", "poor_chew", wcol, cluster] + covs
    c = CoxPHFitter().fit(df[list(dict.fromkeys(cols))], "stop", "ev_int", entry_col="start", weights_col=wcol,
                          cluster_col=cluster, robust=True)
    return c


specs = {"M1": [], "M2": ["age10", "female"], "M3": CORE}
pt = {}
for k, cv in specs.items():
    c = fit_cp(cp, cv); pt[k] = c
    out[f"{k}_weighted_clusterrobust"] = fmt(hr_row(c))
# death (cause-specific), person-level with baseline weight (IPCW for death not modelled)
cd = CoxPHFitter().fit(d[["time", "evd", "poor_chew", "W", "ed"] + CORE], "time", "evd", weights_col="W", cluster_col="ed", robust=True)
out["death_M3_weighted_clusterrobust"] = fmt(hr_row(cd))
# Rao-Wu bootstrap
eds = d[["ed", "stratum_ed"]].drop_duplicates("ed")
boot = {k: [] for k in specs}; boot["death"] = []
for b in range(200):
    mult = {}
    for s, g in eds.groupby("stratum_ed"):
        nh = len(g)
        if nh < 2:
            for e in g.ed: mult[e] = 1.0
            continue
        draw = rng.choice(g.ed.values, nh - 1, replace=True)
        cnt = pd.Series(draw).value_counts()
        for e in g.ed: mult[e] = cnt.get(e, 0) * nh / (nh - 1)
    # stabilized IPCW were close to 1, so replicate fits use person-level data with baseline weight x PSU multiplier
    md = d.ed.map(mult); y = d[md > 0].copy(); y["Wb"] = y.W * md[md > 0]
    for k, cv in specs.items():
        c = CoxPHFitter().fit(y[["time", "ev", "poor_chew", "Wb"] + cv], "time", "ev", weights_col="Wb", robust=False)
        boot[k].append(c.params_["poor_chew"])
    c = CoxPHFitter().fit(y[["time", "evd", "poor_chew", "Wb"] + CORE], "time", "evd", weights_col="Wb", robust=False)
    boot["death"].append(c.params_["poor_chew"])
for k in specs:
    bhat = pt[k].params_["poor_chew"]; se = np.std(boot[k], ddof=1)
    out[f"{k}_weighted_raowu"] = f"{np.exp(bhat):.2f} ({np.exp(bhat-1.96*se):.2f}-{np.exp(bhat+1.96*se):.2f})"
bd = cd.params_["poor_chew"]; se = np.std(boot["death"], ddof=1)
out["death_M3_weighted_raowu"] = f"{np.exp(bd):.2f} ({np.exp(bd-1.96*se):.2f}-{np.exp(bd+1.96*se):.2f})"
out["weight_summary"] = dict(wt0_min=round(d.wt0.min(), 1), wt0_max=round(d.wt0.max(), 1),
                             combined_min=round(cp.W.min(), 1), combined_max=round(cp.W.max(), 1))
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
