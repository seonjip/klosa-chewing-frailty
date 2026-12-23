"""Check of FG time-varying effect: period-specific SHRs from the expanded data (lifelines), plus full impl-2 tv coefficients."""
import sys, json, numpy as np, pandas as pd
src = open(sys.argv[1] + "/a_fg.py").read().split("ex = expand(d)")[0]
sys.argv = [None, sys.argv[1], sys.argv[2], "/dev/null"]
exec(src)
full = open(sys.argv[1] + "/a_fg.py").read()
exec("def fg_newton" + full.split("def fg_newton")[1].split("\n\n\nT = ")[0])
ex = expand(d); ex = ex[ex.stop > ex.start]
res = {}
cuts = [0, 6, 12, 99]
for a, b in zip(cuts[:-1], cuts[1:]):
    s = ex.copy(); s["start"] = s.start.clip(lower=a); s["stop"] = s.stop.clip(upper=b)
    s = s[s.stop > s.start].copy(); s["fg_ev"] = s.fg_ev * (ex.loc[s.index, "stop"] <= b)
    c = CoxPHFitter().fit(s[["start", "stop", "w", "fg_ev"] + COV], "stop", "fg_ev", entry_col="start", weights_col="w")
    res[f"{a}-{b}y"] = dict(events=int(s.fg_ev.sum()), shr=fmt(hr_row(c)))
# piecewise interaction model in one fit
s_all = []
for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
    s = ex.copy(); s["start"] = s.start.clip(lower=a); s["stop"] = s.stop.clip(upper=b)
    s = s[s.stop > s.start].copy(); s["fg_ev"] = s.fg_ev * (ex.loc[s.index, "stop"] <= b)
    for j in (1, 2): s[f"chew_p{j}"] = s.poor_chew * (k == j)
    s_all.append(s)
s_all = pd.concat(s_all)
c = CoxPHFitter().fit(s_all[["start", "stop", "w", "fg_ev", "chew_p1", "chew_p2"] + COV], "stop", "fg_ev", entry_col="start", weights_col="w")
res["piecewise_interaction_p"] = {k: round(float(c.summary.loc[k, "p"]), 4) for k in ("chew_p1", "chew_p2")}
from scipy import stats
L = c.variance_matrix_.loc[["chew_p1", "chew_p2"], ["chew_p1", "chew_p2"]].values; bb = c.params_[["chew_p1", "chew_p2"]].values
res["piecewise_joint_wald_p"] = round(float(stats.chi2.sf(bb @ np.linalg.solve(L, bb), 2)), 4)
T = d.time.values; E = d.event.values; Z = d[COV].astype(float).values
b2, _ = fg_newton(T, E, Z)
bt, Vt = fg_newton(T, E, Z, tv_logt=True, beta0=np.append(b2, 0.0))
res["tv_model"] = dict(b_main=round(float(bt[0]), 4), b_logt=round(float(bt[-1]), 4), se_logt=round(float(np.sqrt(Vt[-1, -1])), 4),
                       shr_at={t: round(float(np.exp(bt[0] + bt[-1] * np.log(t))), 2) for t in (2, 5, 10, 16)})
print(json.dumps(res, indent=1)); json.dump(res, open("work/a_fg_check.json", "w"), indent=1)
