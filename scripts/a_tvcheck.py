"""Table S7, panel C: time-varying chewing effect, allowing age and FI (which violate PH) to vary with log(t) as well.
Cause-specific: episode split at event-time deciles (interval-midpoint log t). Fine-Gray: Newton-Raphson with exact log t."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE, hr_row, fmt
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import stats
d = pd.read_pickle(sys.argv[2]); OUT = sys.argv[3]
COV = ["poor_chew"] + CORE
res = {}
# ---- cause-specific
qs = np.unique(np.quantile(d.loc[d.ev == 1, "time"], np.linspace(0, 1, 11)[1:-1])); cuts = np.concatenate([[0], qs, [d.time.max() + 0.01]])
mids = (cuts[:-1] + cuts[1:]) / 2
ep = []
for rr in d[["time", "ev"] + COV].itertuples(index=False):
    for j in range(len(cuts) - 1):
        lo, hi = cuts[j], cuts[j + 1]
        if rr.time <= lo: break
        ep.append((lo, min(rr.time, hi), int(rr.ev and rr.time <= hi), np.log(mids[j])) + tuple(getattr(rr, c) for c in COV))
ep = pd.DataFrame(ep, columns=["start", "stop", "ev", "logt"] + COV)
for spec, tvc in {"chew_only": ["poor_chew"], "chew_age_fi": ["poor_chew", "age10", "fi01"], "all_covariates": COV}.items():
    x = ep.copy(); names = []
    for v in tvc: x[v + "_logt"] = x[v] * x.logt; names.append(v + "_logt")
    c = CoxPHFitter().fit(x[["start", "stop", "ev"] + COV + names], "stop", "ev", entry_col="start")
    b0, b1 = c.params_["poor_chew"], c.params_["poor_chew_logt"]
    res[f"cs_{spec}"] = dict(coef_logt=round(float(b1), 3), p=round(float(c.summary.loc["poor_chew_logt", "p"]), 5),
                             hr_at={t: round(float(np.exp(b0 + b1 * np.log(t))), 2) for t in (2, 5, 10, 16)})
# ---- Fine-Gray
def G_left_fun(time, event):
    km = KaplanMeierFitter().fit(time, (event == 0).astype(int)); sf = km.survival_function_.iloc[:, 0]
    tt, ss = sf.index.values, sf.values
    return lambda t: np.where(np.searchsorted(tt, t, side="left") - 1 >= 0, ss[np.clip(np.searchsorted(tt, t, side="left") - 1, 0, None)], 1.0)
def fg(time, event, Z, tv_idx=(), iters=40):
    n, p = Z.shape; G = G_left_fun(time, event)
    et = np.sort(np.unique(time[event == 1])); Gt = G(et); Gi = G(time)
    W = (time[None, :] >= et[:, None]).astype(float)
    comp = (event[None, :] == 2) & (time[None, :] < et[:, None]); W = np.where(comp, Gt[:, None] / Gi[None, :], W)
    D = np.array([(time == t) & (event == 1) for t in et]); dj = D.sum(1); logt = np.log(et)
    pp = p + len(tv_idx); beta = np.zeros(pp)
    for _ in range(iters):
        g = np.zeros(pp); H = np.zeros((pp, pp))
        for j in range(len(et)):
            Zj = np.column_stack([Z] + [Z[:, k] * logt[j] for k in tv_idx]) if tv_idx else Z
            eta = Zj @ beta; r = W[j] * np.exp(eta - eta.max()); s0 = r.sum(); zbar = (r[:, None] * Zj).sum(0) / s0
            g += Zj[D[j]].sum(0) - dj[j] * zbar; H += dj[j] * ((Zj.T * r) @ Zj / s0 - np.outer(zbar, zbar))
        step = np.linalg.solve(H, g); beta += step
        if np.max(np.abs(step)) < 1e-7: break
    return beta, np.linalg.inv(H)
T = d.time.values; E = d.event.values; Z = d[COV].astype(float).values
for spec, tvi in {"chew_only": (0,), "chew_age_fi": (0, COV.index("age10"), COV.index("fi01")), "all_covariates": tuple(range(len(COV)))}.items():
    b, V = fg(T, E, Z, tvi); k = Z.shape[1]
    res[f"fg_{spec}"] = dict(coef_logt=round(float(b[k]), 3), p=round(float(2 * stats.norm.sf(abs(b[k] / np.sqrt(V[k, k])))), 4),
                             shr_at={t: round(float(np.exp(b[0] + b[k] * np.log(t))), 2) for t in (2, 5, 10, 16)})
    print(spec, res[f"fg_{spec}"], flush=True)
json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res, indent=1))
