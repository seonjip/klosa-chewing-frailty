"""Sensitivity analyses: missing data and Model 4 (multiple imputation), interval censoring and outcome definitions, functional form of
age and the baseline index, interactions and subgroups, proportional hazards, and the two chewing items among denture wearers."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, build_cohort, cox, hr_row, fmt, CORE, YR
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
import statsmodels.api as sm
from scipy import stats
rng = np.random.default_rng(20261105)
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
out = {}
F = lambda c: fmt(hr_row(c))


def rcs(x, knots):
    """Harrell restricted cubic spline basis (k-2 nonlinear terms), scaled."""
    k = np.asarray(knots); n = len(k); x = np.asarray(x, float)
    norm = (k[-1] - k[0]) ** 2
    cols = []
    for j in range(n - 2):
        t = (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-2], 0) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
             + np.maximum(x - k[-1], 0) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2])) / norm
        cols.append(t)
    return np.column_stack(cols)


# ================= missing data and Model 4 =================
b = data["base"]
d["hhinc_log"] = np.log1p(d.hhinc)
miss = {v: int(d[v].isna().sum()) for v in ["age", "female", "edu", "FI0", "chew0", "married", "hhinc", "smoke", "alc", "bmi", "exercise"]}
out["missing_in_analytic"] = miss
out["excluded_missing_core"] = "see flow (edu missing excluded before analytic cohort)"


def m4_design(df):
    X = pd.DataFrame(index=df.index)
    X["inc_q2"] = ((df.hhinc > Q[0]) & (df.hhinc <= Q[1])).astype(float)
    X["inc_q3"] = ((df.hhinc > Q[1]) & (df.hhinc <= Q[2])).astype(float)
    X["inc_q4"] = (df.hhinc > Q[2]).astype(float)
    X["unmarried"] = 1 - df.married
    X["smk_former"] = (df.smoke == 1).astype(float); X["smk_current"] = (df.smoke == 2).astype(float)
    X["alc_former"] = (df.alc == 1).astype(float); X["alc_current"] = (df.alc == 2).astype(float)
    X["bmi_under"] = (df.bmi < 18.5).astype(float); X["bmi_over"] = ((df.bmi >= 23) & (df.bmi < 25)).astype(float)
    X["bmi_obese"] = (df.bmi >= 25).astype(float)
    X["no_exercise"] = 1 - df.exercise
    for c in X:   # propagate missingness
        src = {"inc": "hhinc", "unm": "married", "smk": "smoke", "alc": "alc", "bmi": "bmi", "no_": "exercise"}[c[:3]]
        X.loc[df[src].isna(), c] = np.nan
    return X
Q = d.hhinc.quantile([.25, .5, .75]).values
M4 = list(m4_design(d).columns)
dd = pd.concat([d, m4_design(d)], axis=1)
cc = dd.dropna(subset=M4)
out["model4_complete_case"] = dict(n=len(cc), events=int(cc.ev.sum()), hr=F(cox(cc, CORE + M4)[0]))
out["models_on_M4_cc_subset"] = {k: F(cox(cc, v)[0]) for k, v in
                                  {"M1": [], "M2": ["age10", "female"], "M3": CORE, "M4": CORE + M4}.items()}
# multiple imputation by predictive mean matching (chained), m = 20
from lifelines import NelsonAalenFitter
na = NelsonAalenFitter().fit(d.time, d.ev)
d["H"] = na.cumulative_hazard_at_times(d.time).values
imp_vars = ["hhinc_log", "bmi", "smoke"]
pred_base = ["age10", "female", "edu2", "edu3", "edu4", "fi01", "poor_chew", "ev", "evd", "H", "married", "alc", "exercise"]


def pmm_once(df, var, preds, k=5):
    obs = df[var].notna(); X = sm.add_constant(df[preds].astype(float))
    fit = sm.OLS(df.loc[obs, var], X[obs]).fit()
    beta = rng.multivariate_normal(fit.params, fit.cov_params())
    yhat_obs = X[obs] @ fit.params; yhat_mis = X[~obs] @ beta
    donors = df.loc[obs, var].values; yo = yhat_obs.values
    vals = [donors[rng.choice(np.argsort(np.abs(yo - v))[:k])] for v in yhat_mis.values]
    df.loc[~obs, var] = vals
    return df


mi_logs, mi_vars = [], []
for m in range(20):
    x = d.copy()
    for v in imp_vars:                       # initial fill by random draw
        mis = x[v].isna(); x.loc[mis, v] = rng.choice(x.loc[~mis, v].values, mis.sum())
    for it in range(10):
        for v in imp_vars:
            x.loc[d[v].isna(), v] = np.nan
            x = pmm_once(x, v, pred_base + [u for u in imp_vars if u != v])
    x["hhinc"] = np.expm1(x.hhinc_log)
    X = pd.concat([x, m4_design(x)], axis=1)
    c = cox(X, CORE + M4)[0]
    mi_logs.append(c.params_["poor_chew"]); mi_vars.append(c.variance_matrix_.loc["poor_chew", "poor_chew"])
qbar = np.mean(mi_logs); W = np.mean(mi_vars); B = np.var(mi_logs, ddof=1); T = W + (1 + 1 / 20) * B
dfr = 19 * (1 + W / ((1 + 1 / 20) * B)) ** 2
tq = stats.t.ppf(0.975, dfr)
out["model4_MI"] = dict(n=len(d), m=20, hr=f"{np.exp(qbar):.2f} ({np.exp(qbar - tq*np.sqrt(T)):.2f}-{np.exp(qbar + tq*np.sqrt(T)):.2f})",
                        p=float(2 * stats.t.sf(abs(qbar / np.sqrt(T)), dfr)))

# ================= interval censoring & outcome definitions =================
s = {}
for lab, kw in {"onset_midpoint": dict(assign="mid"), "onset_start": dict(assign="start"),
                "confirmed_two_waves": dict(confirm=True), "threshold_0.20": dict(thr=0.20),
                "threshold_0.30": dict(thr=0.30), "backbone_25item": dict(fi_var="fi_backbone"),
                "dichotomous_coding": dict(fi_var="fi_dich")}.items():
    x, fl = build_cohort(data, **kw)
    s[lab] = dict(n=len(x), events=int(x.ev.sum()), hr=F(cox(x, CORE)[0]))
# landmark (exclude events/deaths/censoring before ~2 and ~4 years)
for L in (2.5, 4.5):
    x = d[d.time > L].copy(); x["entry"] = L
    s[f"landmark_{L}y"] = dict(n=len(x), events=int(x.ev.sum()), hr=F(cox(x, CORE, entry="entry")[0]))
for T_ in (10, 15):
    x = d.copy(); m_ = x.time > T_; x.loc[m_, "ev"] = 0; x.loc[m_, "time"] = T_
    s[f"truncate_{T_}y"] = dict(n=len(x), events=int(x.ev.sum()), hr=F(cox(x, CORE)[0]))
x = d[(d.FI0 < 0.20)]
s["exclude_baseline_FI_0.20_0.25"] = dict(n=len(x), events=int(x.ev.sum()), hr=F(cox(x, CORE)[0]))
out["outcome_sensitivity"] = s
# discrete-time (grouped) proportional hazards: cloglog on person-wave records with log interval offset
long = data["long"]; long = long[long.pid.isin(d.pid) & long.fi.notna()].sort_values(["pid", "wave"])
recs = []
dd2 = d.set_index("pid")
for pid, g in long.groupby("pid"):
    r = dd2.loc[pid]; prev = r.iw_date0
    for row in g[g.wave > 1].itertuples():
        if r.event == 1 and row.iw_date > prev and (row.iw_date - r.iw_date0).days / YR > r.time + 1e-6:
            break
        y = int(row.fi >= 0.25)
        recs.append((pid, row.wave, y, np.log((row.iw_date - prev).days / YR)))
        prev = row.iw_date
        if y: break
pw = pd.DataFrame(recs, columns=["pid", "wave", "y", "logint"]).merge(d[["pid", "poor_chew"] + CORE], on="pid")
Xd = sm.add_constant(pd.concat([pd.get_dummies(pw.wave, prefix="w", drop_first=True, dtype=float),
                                pw[["poor_chew"] + CORE].astype(float)], axis=1))
gl = sm.GLM(pw.y, Xd, family=sm.families.Binomial(link=sm.families.links.CLogLog()), offset=pw.logint).fit(
    cov_type="cluster", cov_kwds={"groups": pw.pid})
b_, se_ = gl.params["poor_chew"], gl.bse["poor_chew"]
out["discrete_time_cloglog"] = dict(person_waves=len(pw), events=int(pw.y.sum()),
                                    hr=f"{np.exp(b_):.2f} ({np.exp(b_-1.96*se_):.2f}-{np.exp(b_+1.96*se_):.2f})")

# ================= age modelling =================
a = {}
kn = np.percentile(d.age, [5, 35, 65, 95])
A = rcs(d.age, kn); d["age_s1"], d["age_s2"] = A[:, 0], A[:, 1]
a["rcs_age_4knots"] = F(cox(d, ["age10", "age_s1", "age_s2", "female", "edu2", "edu3", "edu4", "fi01"])[0])
d["agecat"] = pd.cut(d.age, [44, 49, 54, 59, 64, 69, 74, 79, 120], labels=False)
for k in range(1, 8):
    d[f"ag{k}"] = (d.agecat == k).astype(int)
a["age_5y_categories"] = F(cox(d, [f"ag{k}" for k in range(1, 8)] + ["female", "edu2", "edu3", "edu4", "fi01"])[0])
x = d.copy(); x["age_in"] = x.age; x["age_out"] = x.age + x.time
c = CoxPHFitter().fit(x[["age_out", "ev", "age_in", "poor_chew", "female", "edu2", "edu3", "edu4", "fi01"]],
                      "age_out", "ev", entry_col="age_in")
a["attained_age_timescale"] = F(c)
c = CoxPHFitter().fit(x[["age_out", "ev", "age_in", "poor_chew", "female", "edu2", "edu3", "edu4", "fi01", "age_s1", "age_s2", "age10"]],
                      "age_out", "ev", entry_col="age_in")
a["attained_age_plus_rcs_baseline_age"] = F(c)
out["age_modelling"] = a

# ================= functional form of baseline FI =================
kf = np.percentile(d.FI0, [5, 35, 65, 95]); B_ = rcs(d.FI0, kf); d["fi_s1"], d["fi_s2"] = B_[:, 0], B_[:, 1]
out["rcs_baseline_FI"] = F(cox(d, CORE + ["fi_s1", "fi_s2"])[0])
out["rcs_age_and_FI"] = F(cox(d, ["age10", "age_s1", "age_s2", "female", "edu2", "edu3", "edu4", "fi01", "fi_s1", "fi_s2"])[0])

# ================= interactions and subgroups =================
it = {}
def inter(var, label, extra=None):
    x = d.copy(); x["int"] = x.poor_chew * x[var]
    covs = CORE + ([var] if var not in CORE else []) + ["int"]
    c = cox(x, covs)[0]; r = c.summary.loc["int"]
    it[label] = dict(ratio_of_HR=f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f}-{r['exp(coef) upper 95%']:.2f})", p=round(float(r.p), 5))
d["age65"] = (d.age >= 65).astype(int); d["robust"] = (d.FI0 <= 0.10).astype(int)
inter("fi01", "chewing x baseline FI (per 0.1, continuous)")
inter("robust", "chewing x robust (FI<=0.10)")
inter("age10", "chewing x age (per 10 y)")
inter("age65", "chewing x age>=65")
inter("female", "chewing x female")
out["interaction"] = it
sg = {}
for lab, m_ in {"age 45-64": d.age < 65, "age >=65": d.age >= 65, "men": d.female == 0, "women": d.female == 1,
                "robust FI<=0.10": d.FI0 <= 0.10, "prefrail FI 0.10-0.25": d.FI0 > 0.10}.items():
    x = d[m_]; cv = [c for c in CORE if not (lab in ("men", "women") and c == "female")]
    sg[lab] = dict(n=int(m_.sum()), events=int(x.ev.sum()), hr=F(cox(x, cv)[0]))
out["subgroups"] = sg

# ================= proportional hazards =================
c3, sub3 = cox(d, CORE)
ph = proportional_hazard_test(c3, sub3, time_transform="rank")
out["ph_schoenfeld_rank"] = {k: dict(chi2=round(float(v1), 2), p=round(float(v2), 5)) for k, v1, v2 in
                             zip(ph.summary.index.get_level_values(0), ph.summary.test_statistic, ph.summary.p)}
phk = proportional_hazard_test(c3, sub3, time_transform="km")
out["ph_schoenfeld_km"] = {k: dict(chi2=round(float(v1), 2), p=round(float(v2), 5)) for k, v1, v2 in
                           zip(phk.summary.index.get_level_values(0), phk.summary.test_statistic, phk.summary.p)}
# global test: piecewise time x covariate interactions (periods 0-6, 6-12, 12+ years), LR test
cuts = [0, 6, 12, 100]
ep = []
for r in d[["pid", "time", "ev", "poor_chew"] + CORE].itertuples(index=False):
    for j in range(3):
        lo_, hi_ = cuts[j], cuts[j + 1]
        if r.time <= lo_: break
        ep.append((r.pid, lo_, min(r.time, hi_), int(r.ev and r.time <= hi_), j) + tuple(getattr(r, c) for c in ["poor_chew"] + CORE))
ep = pd.DataFrame(ep, columns=["pid", "start", "stop", "ev", "period"] + ["poor_chew"] + CORE)
cov_all = ["poor_chew"] + CORE
for j in (1, 2):
    for c_ in cov_all:
        ep[f"{c_}_p{j}"] = ep[c_] * (ep.period == j)
base_fit = CoxPHFitter().fit(ep[["start", "stop", "ev"] + cov_all], "stop", "ev", entry_col="start")
full_fit = CoxPHFitter().fit(ep[["start", "stop", "ev"] + cov_all + [f"{c}_p{j}" for j in (1, 2) for c in cov_all]], "stop", "ev", entry_col="start")
lr = 2 * (full_fit.log_likelihood_ - base_fit.log_likelihood_); dfree = 2 * len(cov_all)
out["ph_global_piecewise_LR"] = dict(chi2=round(lr, 2), df=dfree, p=float(stats.chi2.sf(lr, dfree)))
chew_only = CoxPHFitter().fit(ep[["start", "stop", "ev"] + cov_all + ["poor_chew_p1", "poor_chew_p2"]], "stop", "ev", entry_col="start")
lr2 = 2 * (chew_only.log_likelihood_ - base_fit.log_likelihood_)
out["ph_chewing_piecewise_LR"] = dict(chi2=round(lr2, 2), df=2, p=float(stats.chi2.sf(lr2, 2)))
per = {}
for j, lab in enumerate(["0-6 y", "6-12 y", ">12 y"]):
    x = ep[ep.period == j]
    per[lab] = dict(events=int(x.ev.sum()), hr=F(CoxPHFitter().fit(x[["start", "stop", "ev"] + cov_all], "stop", "ev", entry_col="start")))
out["hr_by_period"] = per
# exposure x log(time) via fine episode split at event-time deciles
qs = np.unique(np.quantile(d.loc[d.ev == 1, "time"], np.linspace(0, 1, 11)[1:-1]))
cuts2 = np.concatenate([[0], qs, [100]])
ep2 = []
for r in d[["pid", "time", "ev", "poor_chew"] + CORE].itertuples(index=False):
    for j in range(len(cuts2) - 1):
        lo_, hi_ = cuts2[j], cuts2[j + 1]
        if r.time <= lo_: break
        st = min(r.time, hi_)
        ep2.append((lo_, st, int(r.ev and r.time <= hi_), np.log((lo_ + st) / 2 + 0.5)) + tuple(getattr(r, c) for c in ["poor_chew"] + CORE))
ep2 = pd.DataFrame(ep2, columns=["start", "stop", "ev", "logt", "poor_chew"] + CORE)
ep2["chew_logt"] = ep2.poor_chew * ep2.logt
ct = CoxPHFitter().fit(ep2[["start", "stop", "ev", "chew_logt"] + cov_all], "stop", "ev", entry_col="start")
r = ct.summary.loc["chew_logt"]
out["chewing_x_logtime"] = dict(coef=round(float(r.coef), 3), p=round(float(r.p), 5))

# ================= denture items =================
den = {}
den["n_wearers_denture_item"] = int((d.denture0 == 1).sum())
den["n_nonwearers_standard_item"] = int((d.denture0 == 0).sum())
den["pct_difficulty_wearers"] = round(d[d.denture0 == 1].poor_chew.mean() * 100, 1)
den["pct_difficulty_nonwearers"] = round(d[d.denture0 == 0].poor_chew.mean() * 100, 1)
w_ = d[d.denture0 == 1]
den["wearers_both_items"] = int((w_.chew_c0860.notna() & w_.chew_c0870.notna()).sum())
den["spearman_c086_c087_wearers"] = round(float(stats.spearmanr(w_.chew_c0860, w_.chew_c0870, nan_policy="omit").correlation), 3)
a1 = w_.chew_c0860.isin([4, 5]).astype(int); a2 = w_.chew_c0870.isin([4, 5]).astype(int)
po = (a1 == a2).mean(); pe = a1.mean() * a2.mean() + (1 - a1.mean()) * (1 - a2.mean())
den["kappa_dichotomous_wearers"] = round((po - pe) / (1 - pe), 3)
den["pct_difficulty_wearers_c086_vs_c087"] = f"{a1.mean()*100:.1f} vs {a2.mean()*100:.1f}"
den["crosstab_wearers_c086_rows_c087_cols"] = pd.crosstab(w_.chew_c0860, w_.chew_c0870).to_dict()
x = d.copy(); x["poor_c087"] = x.chew_c0870.isin([4, 5]).astype(int)
den["uniform_item_C087_all"] = dict(n=int(x.chew_c0870.notna().sum()), pct=round(x.poor_c087.mean() * 100, 1),
                                    hr=fmt(hr_row(cox(x[x.chew_c0870.notna()], CORE, expo="poor_c087")[0], "poor_c087")))
x = d[d.denture0 == 0]
den["excluding_denture_wearers"] = dict(n=len(x), events=int(x.ev.sum()), hr=F(cox(x, CORE)[0]))
x = d.copy(); x["den"] = x.denture0
den["adjusted_for_denture_use"] = F(cox(x, CORE + ["den"])[0])
x["int"] = x.poor_chew * x.den
r = cox(x, CORE + ["den", "int"])[0].summary.loc["int"]
den["chewing_x_denture_interaction"] = dict(ratio=f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f}-{r['exp(coef) upper 95%']:.2f})", p=round(float(r.p), 5))
x = d[d.denture0 == 1]
den["denture_wearers_only"] = dict(n=len(x), events=int(x.ev.sum()), hr=F(cox(x, CORE)[0]))
out["denture"] = den
json.dump(out, open(OUT, "w"), indent=1, default=str, ensure_ascii=False)
print(json.dumps(out, indent=1, default=str, ensure_ascii=False))
