"""Standardized cumulative incidence (g-computation) under competing risks.
Cause-specific Cox models for frailty and for death (Model 3 covariates + chewing); for each participant,
predict CIF_frailty(t) with chewing set to 1 and to 0 (Aalen-Johansen-type product of cause-specific hazards),
average over the cohort; risk difference/ratio at 10 and 16 years; nonparametric bootstrap with 200 replicates
(band of Figure 2C; the intervals in Table 3 use 1,000 replicates, a_boot1000.py)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE
from lifelines import CoxPHFitter
d = pd.read_pickle(sys.argv[2]); OUT = sys.argv[3]
rng = np.random.default_rng(7)
COV = ["poor_chew"] + CORE
HOR = [5, 10, 16]


def fit_bh(df, ev):
    c = CoxPHFitter().fit(df[["time", ev] + COV], "time", ev)
    bh = c.baseline_cumulative_hazard_.iloc[:, 0]
    mu = c._norm_mean[COV].values           # lifelines baseline hazard is at the covariate means
    return c.params_[COV].values, bh.index.values, np.diff(np.concatenate([[0.0], bh.values])), mu


def std_cif(df):
    b1, t1, h1, m1 = fit_bh(df, "ev"); b2, t2, h2, m2 = fit_bh(df, "evd")
    grid = np.union1d(t1, t2)
    H1 = np.zeros(len(grid)); H1[np.searchsorted(grid, t1)] = h1
    H2 = np.zeros(len(grid)); H2[np.searchsorted(grid, t2)] = h2
    X = df[CORE].astype(float).values
    xb1 = (X - m1[1:]) @ b1[1:]; xb2 = (X - m2[1:]) @ b2[1:]
    res = {}
    for a in (0, 1):
        r1 = np.exp(xb1 + b1[0] * (a - m1[0]))[:, None]; r2 = np.exp(xb2 + b2[0] * (a - m2[0]))[:, None]
        cum = np.cumsum(H1)[None, :] * r1 + np.cumsum(H2)[None, :] * r2
        S_left = np.exp(-np.concatenate([np.zeros((len(df), 1)), cum[:, :-1]], axis=1))
        cif = np.cumsum(S_left * H1[None, :] * r1, axis=1).mean(0)
        res[a] = {h: float(cif[grid <= h][-1]) for h in HOR}
        res[f"curve{a}"] = (grid, cif)
    return res


est = std_cif(d)
boot = {h: [] for h in HOR}
bootr = {h: [] for h in HOR}
for i in range(200):
    s = d.iloc[rng.integers(0, len(d), len(d))]
    r = std_cif(s)
    for h in HOR:
        boot[h].append(r[1][h] - r[0][h]); bootr[h].append(r[1][h] / r[0][h])
out = {}
for h in HOR:
    rd = est[1][h] - est[0][h]; rr = est[1][h] / est[0][h]
    lo, hi = np.percentile(boot[h], [2.5, 97.5]); rlo, rhi = np.percentile(bootr[h], [2.5, 97.5])
    out[f"{h}y"] = dict(cif_chewing_difficulty=round(est[1][h] * 100, 1), cif_good_fair=round(est[0][h] * 100, 1),
                        risk_difference_pp=f"{rd*100:.1f} ({lo*100:.1f} to {hi*100:.1f})",
                        risk_ratio=f"{rr:.2f} ({rlo:.2f}-{rhi:.2f})")
out["method"] = "cause-specific Cox (Model 3 covariates) for frailty and death; standardized to the analytic cohort; 200 bootstrap replicates (percentile CI)"
g, c0 = est["curve0"]; _, c1 = est["curve1"]
pd.DataFrame({"t": g, "cif_good_fair": c0, "cif_difficulty": c1}).to_csv(OUT.replace(".json", "_curve.csv"), index=False)
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
