"""Incremental predictive performance of the chewing item beyond Model 3 covariates.
Harrell's C (cause-specific; deaths censored), Uno time-dependent cumulative/dynamic AUC at 5, 10, 15 y,
and competing-risk C-index (Wolbers 2009: deaths kept as controls). Bootstrap (200) CIs for differences,
plus optimism correction for the C-index difference (models refitted in each resample and tested on the original data)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from lifelines import KaplanMeierFitter
d = pd.read_pickle(sys.argv[2]); OUT = sys.argv[3]
rng = np.random.default_rng(3)
A = CORE; B = CORE + ["poor_chew"]


def lp(train, test, covs):
    c = CoxPHFitter().fit(train[["time", "ev"] + covs], "time", "ev")
    return (test[covs].astype(float).values @ c.params_[covs].values)


def cr_cindex(time, event, risk):
    """Wolbers competing-risk C: comparable pairs (i event1 at t_i; j with t_j > t_i, or j died before t_i)."""
    o = np.argsort(time); t, e, r = time[o], event[o], risk[o]
    conc = disc = 0.0
    ev_idx = np.where(e == 1)[0]
    for i in ev_idx:
        comp = (t > t[i]) | ((e == 2) & (t <= t[i]))
        comp[i] = False
        rr = r[comp]
        conc += (rr < r[i]).sum() + 0.5 * (rr == r[i]).sum(); disc += comp.sum()
    return conc / disc


def uno_auc(time, ev, marker, times, train):
    """Uno cumulative/dynamic AUC(t): cases T<=t with event (weight 1/G(T-)), controls T>t; G = KM of censoring in train."""
    km = KaplanMeierFitter().fit(train.time, 1 - train.ev)
    sf = km.survival_function_.iloc[:, 0]; tt, ss = sf.index.values, sf.values
    def G_left(t):
        idx = np.searchsorted(tt, t, side="left") - 1
        return np.where(idx >= 0, ss[np.clip(idx, 0, None)], 1.0)
    res = []
    for t in times:
        case = (time <= t) & (ev == 1); ctrl = time > t
        w = 1.0 / G_left(time[case])
        mc = np.sort(marker[ctrl]); n_ctrl = len(mc)
        less = np.searchsorted(mc, marker[case], side="left"); eq = np.searchsorted(mc, marker[case], side="right") - less
        res.append(float(np.sum(w * (less + 0.5 * eq)) / (np.sum(w) * n_ctrl)))
    return np.array(res)


def metrics(train, test, auc=True):
    la, lb = lp(train, test, A), lp(train, test, B)
    res = {"C_A": concordance_index(test.time, -la, test.ev), "C_B": concordance_index(test.time, -lb, test.ev),
           "CR_A": cr_cindex(test.time.values, test.event.values, la), "CR_B": cr_cindex(test.time.values, test.event.values, lb)}
    if not auc:
        return res
    times = np.array([5.0, 10.0, 15.0])
    aa = uno_auc(test.time.values, test.ev.values, la, times, train)
    ab = uno_auc(test.time.values, test.ev.values, lb, times, train)
    for k, t in enumerate(times):
        res[f"AUC{int(t)}_A"], res[f"AUC{int(t)}_B"] = aa[k], ab[k]
    return res


app = metrics(d, d)
keys = ["C", "CR", "AUC5", "AUC10", "AUC15"]
boots = {k: [] for k in keys}; optim = []
for b in range(200):
    s = d.iloc[rng.integers(0, len(d), len(d))]
    mb = metrics(s, s)
    for k in keys:
        boots[k].append(mb[f"{k}_B"] - mb[f"{k}_A"])
    mo = metrics(s, d, auc=False)                          # apparent-in-bootstrap minus test-on-original = optimism
    optim.append((mb["C_B"] - mb["C_A"]) - (mo["C_B"] - mo["C_A"]))
out = {}
for k in keys:
    diff = app[f"{k}_B"] - app[f"{k}_A"]; lo, hi = np.percentile(boots[k], [2.5, 97.5])
    out[k] = dict(without_chewing=round(app[f"{k}_A"], 4), with_chewing=round(app[f"{k}_B"], 4),
                  difference=f"{diff:.4f} ({lo:.4f} to {hi:.4f})")
out["C_difference_optimism_corrected"] = round(app["C_B"] - app["C_A"] - float(np.mean(optim)), 4)
out["notes"] = ("C and AUC are cause-specific (deaths censored); CR is the competing-risk C-index (Wolbers 2009). "
                "Model A = age, sex, education, baseline FI; Model B = A + chewing difficulty.")
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
