"""Table 2, survey-weighted models: Rao-Wu bootstrap with the full analysis weight (baseline weight x stabilized censoring weight, held fixed)
in every replicate, on the counting-process data; death model also on counting-process data with the same weight."""
import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE, hr_row, fmt
from lifelines import CoxPHFitter
d = pd.read_pickle(sys.argv[2]); cp = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
rng = np.random.default_rng(11); t0 = time.time()
d["stratum_ed"] = d.ed.map(d.groupby("ed").stratum.agg(lambda s: s.value_counts().index[0]))
cp = cp.merge(d[["pid", "wt0", "ed", "stratum_ed", "event"]], on="pid")
cp["W"] = cp.wt0 * cp.sw_t
cp["evd_int"] = ((cp.event == 2) & np.isclose(cp.stop, cp.time)).astype(int)
out = dict(cp_rows=len(cp), frailty_events=int(cp.ev_int.sum()), death_events=int(cp.evd_int.sum()))
specs = {"M1": ("ev_int", []), "M2": ("ev_int", ["age10", "female"]), "M3": ("ev_int", CORE), "death": ("evd_int", CORE)}
def fit(df, ev, cv, w):
    return CoxPHFitter().fit(df[["start", "stop", ev, "poor_chew", w] + cv], "stop", ev, entry_col="start", weights_col=w, robust=False)
pt = {k: fit(cp, ev, cv, "W").params_["poor_chew"] for k, (ev, cv) in specs.items()}
eds = d[["ed", "stratum_ed"]].drop_duplicates("ed"); boot = {k: [] for k in specs}
for b in range(200):
    mult = {}
    for s, g in eds.groupby("stratum_ed"):
        nh = len(g)
        if nh < 2:
            mult.update({e: 1.0 for e in g.ed}); continue
        cnt = pd.Series(rng.choice(g.ed.values, nh - 1, replace=True)).value_counts()
        mult.update({e: cnt.get(e, 0) * nh / (nh - 1) for e in g.ed})
    m = cp.ed.map(mult); y = cp[m > 0].copy(); y["Wb"] = y.W * m[m > 0]
    for k, (ev, cv) in specs.items(): boot[k].append(fit(y, ev, cv, "Wb").params_["poor_chew"])
    if b % 20 == 0: print("rep", b, round(time.time() - t0), flush=True)
for k in specs:
    se = np.std(boot[k], ddof=1)
    out[k] = f"{np.exp(pt[k]):.2f} ({np.exp(pt[k]-1.96*se):.2f}-{np.exp(pt[k]+1.96*se):.2f})"
    out[k + "_3dp"] = f"{np.exp(pt[k]):.3f} ({np.exp(pt[k]-1.96*se):.3f}-{np.exp(pt[k]+1.96*se):.3f})"
out["seconds"] = round(time.time() - t0)
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
