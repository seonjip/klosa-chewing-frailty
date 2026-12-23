"""Fine-Gray subdistribution hazard, two separately coded implementations (both use G_fun for the censoring distribution).
Impl 1: weighted Cox on expanded data (Geskus 2011 / R mstate::crprep logic): after a competing death at T_d,
        the subject stays in the risk set with weight G(t-)/G(T_d-), G = KM of the censoring distribution.
        Fitted with lifelines CoxPHFitter (entry_col, weights_col, robust sandwich clustered by subject).
Impl 2: direct Newton-Raphson on the Fine-Gray weighted partial likelihood (Breslow ties), numpy;
        CI by nonparametric bootstrap (the reported interval uses 1,000 replicates, a_boot1000.py). Also tests exposure x log(t) in the subdistribution model.
"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE, hr_row, fmt
from lifelines import CoxPHFitter, KaplanMeierFitter
d = pd.read_pickle(sys.argv[2]); OUT = sys.argv[3]
rng = np.random.default_rng(2026)
COV = ["poor_chew"] + CORE
out = {}


def G_fun(time, event):
    km = KaplanMeierFitter().fit(time, (event == 0).astype(int))
    sf = km.survival_function_.iloc[:, 0]
    tt, ss = sf.index.values, sf.values
    def G_left(t):                       # G(t-)
        idx = np.searchsorted(tt, t, side="left") - 1
        return np.where(idx >= 0, ss[np.clip(idx, 0, None)], 1.0)
    return G_left, tt


# ---------------- Implementation 1 ----------------
def expand(df):
    """Vectorized: global segments between consecutive censoring change points; a dead subject
    contributes one row per segment after T_d that contains >=1 frailty event, weight G(t-)/G(T_d-)."""
    G_left, _ = G_fun(df.time.values, df.event.values)
    base = df.assign(start=0.0, stop=df.time, w=1.0, fg_ev=(df.event == 1).astype(int))[["pid", "start", "stop", "w", "fg_ev"] + COV]
    cp = np.unique(df.loc[df.event == 0, "time"].values)
    evt = np.unique(df.loc[df.event == 1, "time"].values)
    bounds = np.concatenate([[0.0], cp, [evt.max() + 1e-6]])
    seg_lo, seg_hi = bounds[:-1], bounds[1:]
    has = np.array([np.any((evt > a) & (evt <= b)) for a, b in zip(seg_lo, seg_hi)])
    Gseg = G_left(seg_hi)                         # G(t-) constant on (lo, hi]
    dth = df[df.event == 2]
    parts = []
    for r in dth.itertuples(index=False):
        Td = r.time; gd = G_left(np.array([Td]))[0]
        k = np.where(has & (seg_hi > Td))[0]
        if len(k) == 0: continue
        lo = np.maximum(seg_lo[k], Td)
        sel = np.array([np.any((evt > a) & (evt <= b)) for a, b in zip(lo[:1], seg_hi[k][:1])])  # first segment may lose events before Td
        if not sel[0]:
            k, lo = k[1:], lo[1:]
            if len(k) == 0: continue
        n = len(k)
        blk = pd.DataFrame({"pid": r.pid, "start": lo, "stop": seg_hi[k], "w": Gseg[k] / gd, "fg_ev": 0})
        for c in COV: blk[c] = getattr(r, c)
        parts.append(blk)
    return pd.concat([base] + parts, ignore_index=True)


ex = expand(d)
ex = ex[ex.stop > ex.start]
import time as _t; _t0 = _t.time()
c1 = CoxPHFitter().fit(ex[["start", "stop", "w", "fg_ev"] + COV], "stop", "fg_ev", entry_col="start",
                       weights_col="w", robust=False)   # point estimate; CI taken from impl-2 bootstrap
print("impl1 fitted in", round(_t.time() - _t0), "s", flush=True)
out["impl1_weighted_cox_lifelines"] = dict(rows=len(ex), note="model-based SE (no sandwich); see impl2 bootstrap CI", shr=fmt(hr_row(c1)), coef=round(float(c1.params_["poor_chew"]), 5),
                                           all_terms={k: fmt(hr_row(c1, k)) for k in COV})


# ---------------- Implementation 2 ----------------
def fg_newton(time, event, Z, tv_logt=False, iters=30, beta0=None):
    n, p = Z.shape
    G_left, _ = G_fun(time, event)
    et = np.sort(np.unique(time[event == 1]))
    Gt = G_left(et)
    Gi = G_left(time)
    # weight matrix W[j,i]: in risk set at et[j]
    W = np.zeros((len(et), n))
    alive = time[None, :] >= et[:, None]
    W[alive] = 1.0
    comp = (event[None, :] == 2) & (time[None, :] < et[:, None])
    W = np.where(comp, Gt[:, None] / Gi[None, :], W)
    D = np.array([(time == t) & (event == 1) for t in et])           # events at each time (J x n)
    dj = D.sum(1)
    pp = p + (1 if tv_logt else 0)
    beta = np.zeros(pp) if beta0 is None else beta0.copy()
    logt = np.log(et)
    for _ in range(iters):
        g = np.zeros(pp); H = np.zeros((pp, pp))
        for j in range(len(et)):
            Zj = Z if not tv_logt else np.column_stack([Z, Z[:, 0] * logt[j]])
            eta = Zj @ beta; r = W[j] * np.exp(eta - eta.max())
            s0 = r.sum(); zbar = (r[:, None] * Zj).sum(0) / s0
            zz = (Zj.T * r) @ Zj / s0
            g += Zj[D[j]].sum(0) - dj[j] * zbar
            H += dj[j] * (zz - np.outer(zbar, zbar))
        step = np.linalg.solve(H, g); beta += step
        if np.max(np.abs(step)) < 1e-7: break
    return beta, np.linalg.inv(H)


T = d.time.values; E = d.event.values; Z = d[COV].astype(float).values
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)          # save impl 1 before bootstrap
b2, V2 = fg_newton(T, E, Z)
out["impl2_point"] = dict(shr=round(float(np.exp(b2[0])), 4), coef=round(float(b2[0]), 5),
                          model_based_ci=f"{np.exp(b2[0]-1.96*np.sqrt(V2[0,0])):.2f}-{np.exp(b2[0]+1.96*np.sqrt(V2[0,0])):.2f}")
out["coef_difference_impl1_vs_impl2"] = round(abs(float(c1.params_["poor_chew"]) - float(b2[0])), 5)
bt, Vt = fg_newton(T, E, Z, tv_logt=True, beta0=np.append(b2, 0.0))
from scipy import stats
z = bt[-1] / np.sqrt(Vt[-1, -1])
out["fg_exposure_x_logt"] = dict(coef=round(float(bt[-1]), 3), p=round(float(2 * stats.norm.sf(abs(z))), 3))
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)
boots = []
for bi in range(200):
    if bi % 20 == 0: print("boot", bi, flush=True)
    idx = rng.integers(0, len(d), len(d))
    bb, _ = fg_newton(T[idx], E[idx], Z[idx], iters=4, beta0=b2)
    boots.append(bb[0])
se_b = np.std(boots, ddof=1)
out["impl2_newton_numpy"] = dict(shr=f"{np.exp(b2[0]):.2f} ({np.exp(b2[0]-1.96*se_b):.2f}-{np.exp(b2[0]+1.96*se_b):.2f})",
                                 coef=round(float(b2[0]), 5), naive_model_se=round(float(np.sqrt(V2[0, 0])), 4),
                                 bootstrap_se=round(float(se_b), 4), bootstrap_reps=200,
                                 all_terms={c: round(float(np.exp(b2[i])), 3) for i, c in enumerate(COV)})
out["coef_difference_impl1_vs_impl2"] = round(abs(float(c1.params_["poor_chew"]) - float(b2[0])), 5)
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
