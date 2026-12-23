"""Calibration and overall accuracy of the predicted cumulative incidence of first observed frailty.
Cause-specific Cox models for frailty and for death before frailty give each participant's predicted cumulative incidence
of frailty at 5, 10 and 15 years (death as a competing event), from the base model (age, sex, education, baseline frailty
index) and from the base model plus chewing difficulty. Reported for both models:
  - ratio of the observed (Aalen-Johansen) to the mean predicted cumulative incidence,
  - observed and mean predicted cumulative incidence by tenth of predicted risk,
  - Brier score with inverse-probability-of-censoring weights, and the scaled Brier score (1 - Brier / Brier of a model
    that gives everyone the overall cumulative incidence),
  - bootstrap (200 replicates) percentile intervals for the differences in Brier score between the two models, and the
    optimism of these differences (models refitted in each resample and evaluated in the original cohort).
Apparent performance in the development cohort; there is no external validation sample.
Usage: python3 a_calib.py LIB_DIR COHORT.pkl OUT.json   (also writes OUT with the suffix _tenths.csv)"""
import sys, json, time as clock, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE
from lifelines import CoxPHFitter
d = pd.read_pickle(sys.argv[2]).reset_index(drop=True); OUT = sys.argv[3]
rng = np.random.default_rng(5)
A = CORE; B = CORE + ["poor_chew"]
HOR = [5.0, 10.0, 15.0]; REPS = 200; CHUNK = 2500


def fit_bh(df, ev, covs):
    c = CoxPHFitter().fit(df[["time", ev] + covs], "time", ev)
    bh = c.baseline_cumulative_hazard_.iloc[:, 0]
    # lifelines gives the baseline cumulative hazard at the covariate means
    return c.params_[covs].values, bh.index.values, np.diff(np.concatenate([[0.0], bh.values])), c._norm_mean[covs].values


def predict_cif(train, test, covs):
    """Predicted cumulative incidence of frailty at each horizon for every row of test; models fitted to train."""
    b1, t1, h1, m1 = fit_bh(train, "ev", covs); b2, t2, h2, m2 = fit_bh(train, "evd", covs)
    k1, k2 = t1 <= max(HOR), t2 <= max(HOR)
    grid = np.union1d(t1[k1], t2[k2])
    H1 = np.zeros(len(grid)); H1[np.searchsorted(grid, t1[k1])] = h1[k1]
    H2 = np.zeros(len(grid)); H2[np.searchsorted(grid, t2[k2])] = h2[k2]
    c1, c2 = np.cumsum(H1), np.cumsum(H2)
    pos = [np.searchsorted(grid, h, side="right") - 1 for h in HOR]
    X = test[covs].astype(float).values
    out = np.empty((len(X), len(HOR)))
    for s in range(0, len(X), CHUNK):                      # in blocks of participants, to limit memory
        x = X[s:s + CHUNK]
        r1 = np.exp((x - m1) @ b1)[:, None]; r2 = np.exp((x - m2) @ b2)[:, None]
        cum = c1[None, :] * r1 + c2[None, :] * r2          # cumulative hazard of any event
        S_left = np.exp(-np.concatenate([np.zeros((len(x), 1)), cum[:, :-1]], axis=1))
        cif = np.cumsum(S_left * H1[None, :] * r1, axis=1)
        out[s:s + CHUNK] = cif[:, pos]
    return out


def aj_cif(time, event, hor):
    """Aalen-Johansen cumulative incidence of event 1 at each horizon; tied times are handled jointly (no jitter)."""
    o = np.argsort(time, kind="stable"); t = time[o]; e = event[o]
    ut, first = np.unique(t, return_index=True)
    n_at = len(t) - first
    d1 = np.add.reduceat((e == 1).astype(float), first); dall = np.add.reduceat((e > 0).astype(float), first)
    S_left = np.concatenate([[1.0], np.cumprod(1 - dall / n_at)[:-1]])
    cif = np.cumsum(S_left * d1 / n_at)
    return np.array([cif[np.searchsorted(ut, h, side="right") - 1] if ut[0] <= h else 0.0 for h in hor])


def cens_km(time, event):
    """Kaplan-Meier estimate of the censoring distribution: distinct times and the estimate just after each of them."""
    o = np.argsort(time, kind="stable"); t = time[o]; c = (event[o] == 0).astype(float)
    ut, first = np.unique(t, return_index=True)
    return ut, np.cumprod(1 - np.add.reduceat(c, first) / (len(t) - first))


def brier(time, event, pred):
    """Brier score at each horizon with inverse-probability-of-censoring weights (competing risks)."""
    ut, G = cens_km(time, event)
    i_left = np.searchsorted(ut, time, side="left") - 1
    G_left = np.where(i_left >= 0, G[np.clip(i_left, 0, None)], 1.0)          # G just before each participant's own time
    out = []
    for j, h in enumerate(HOR):
        i_h = np.searchsorted(ut, h, side="right") - 1
        G_h = G[i_h] if i_h >= 0 else 1.0
        w = np.where((time <= h) & (event > 0), 1.0 / G_left, np.where(time > h, 1.0 / G_h, 0.0))
        y = ((time <= h) & (event == 1)).astype(float)
        out.append(float(np.mean(w * (y - pred[:, j]) ** 2)))
    return np.array(out)


T = d.time.values; E = d.event.values; n = len(d); t0 = clock.time()
pA, pB = predict_cif(d, d, A), predict_cif(d, d, B)
obs = aj_cif(T, E, HOR)
bA, bB, b0 = brier(T, E, pA), brier(T, E, pB), brier(T, E, np.tile(obs, (n, 1)))

tenth_rows = []
for name, p in (("without_chewing", pA), ("with_chewing", pB)):
    for j, h in enumerate(HOR):
        q = pd.qcut(p[:, j], 10, labels=False, duplicates="drop")
        for k in range(int(q.max()) + 1):
            m = q == k
            tenth_rows.append(dict(model=name, years=int(h), tenth=k + 1, n=int(m.sum()), predicted_pct=round(float(p[m, j].mean() * 100), 2),
                                   observed_pct=round(float(aj_cif(T[m], E[m], [h])[0] * 100), 2)))
tenths = pd.DataFrame(tenth_rows)
tenths.to_csv(OUT.replace(".json", "_tenths.csv"), index=False)

boot, optim = [], []
for r in range(REPS):
    idx = rng.integers(0, n, n); s = d.iloc[idx]
    qA, qB = predict_cif(s, d, A), predict_cif(s, d, B)                     # refitted in the resample; predictions for every original row
    app = brier(T[idx], E[idx], qB[idx]) - brier(T[idx], E[idx], qA[idx])   # apparent difference in the resample
    boot.append(app); optim.append(app - (brier(T, E, qB) - brier(T, E, qA)))
    if r % 25 == 0:
        print("replicate", r, round(clock.time() - t0), flush=True)
boot, optim = np.array(boot), np.array(optim)

out = {}
for j, h in enumerate(HOR):
    ta, tb = (tenths[(tenths.model == m) & (tenths.years == int(h))] for m in ("without_chewing", "with_chewing"))
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5]); diff = bB[j] - bA[j]
    out[f"{int(h)}y"] = dict(
        observed_cif_pct=round(float(obs[j] * 100), 2),
        mean_predicted_pct=dict(without_chewing=round(float(pA[:, j].mean() * 100), 2), with_chewing=round(float(pB[:, j].mean() * 100), 2)),
        observed_to_expected=dict(without_chewing=round(float(obs[j] / pA[:, j].mean()), 3), with_chewing=round(float(obs[j] / pB[:, j].mean()), 3)),
        max_abs_difference_across_tenths_pp=dict(without_chewing=round(float((ta.observed_pct - ta.predicted_pct).abs().max()), 2),
                                                 with_chewing=round(float((tb.observed_pct - tb.predicted_pct).abs().max()), 2)),
        brier_null=round(float(b0[j]), 5),
        brier=dict(without_chewing=round(float(bA[j]), 5), with_chewing=round(float(bB[j]), 5)),
        scaled_brier=dict(without_chewing=round(float(1 - bA[j] / b0[j]), 4), with_chewing=round(float(1 - bB[j] / b0[j]), 4)),
        brier_difference=f"{diff:.5f} ({lo:.5f} to {hi:.5f})",
        brier_difference_values=[round(float(diff), 7), round(float(lo), 7), round(float(hi), 7)],
        brier_difference_optimism_corrected=round(float(diff - optim[:, j].mean()), 5))
out["notes"] = ("Predicted cumulative incidence of frailty from cause-specific Cox models for frailty and for death before frailty. "
                "Base model: age, sex, education and baseline frailty index; second model adds chewing difficulty. Observed cumulative incidence: "
                "Aalen-Johansen. Brier score: inverse-probability-of-censoring weights from the Kaplan-Meier estimate of the censoring distribution; "
                "difference = with chewing minus without (negative values favor the model with chewing); 95% percentile intervals from "
                f"{REPS} bootstrap replicates. Apparent performance in the development cohort.")
out["reps"] = REPS; out["seconds"] = round(clock.time() - t0)
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False)); print(tenths.to_string(index=False))
