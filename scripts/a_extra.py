"""Additional analyses: (i) adjustment for dental visit in past year (care access proxy) and >=5 kg weight change
(nutrition proxy); (ii) linear mixed model of the frailty index over time."""
import sys, json, numpy as np, pandas as pd, pyreadstat
sys.path.insert(0, sys.argv[1])
from lib import CORE, hr_row, fmt, load, YR
from lifelines import CoxPHFitter
import statsmodels.formula.api as smf
d = pd.read_pickle(sys.argv[2]); data = load(sys.argv[3]); OUT = sys.argv[4]
x, _ = pyreadstat.read_sav("klosa_raw/str01_20260413.sav", usecols=["pid", "w01C330", "w01C106"])
d = d.merge(x, on="pid", how="left")
d["dental_visit"] = (d.w01C330.where(d.w01C330 >= 0) > 0).astype(float).where(d.w01C330 >= 0)
d["wtchg"] = d.w01C106.map({2: 1.0, 1: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})   # weight loss >=5 kg in past year
out = {"missing": {"dental_visit": int(d.dental_visit.isna().sum()), "wtchg": int(d.wtchg.isna().sum())},
       "pct_dental_visit": {g: round(float(d[d.poor_chew == g].dental_visit.mean() * 100), 1) for g in (0, 1)},
       "pct_wtchg": {g: round(float(d[d.poor_chew == g].wtchg.mean() * 100), 1) for g in (0, 1)},
       "raw_C106_values": {str(k): int(v) for k, v in d.w01C106.value_counts(dropna=False).items()}}
for lab, add in {"M3_plus_dental_visit": ["dental_visit"], "M3_plus_weight_change": ["wtchg"],
                 "M3_plus_both": ["dental_visit", "wtchg"]}.items():
    s = d.dropna(subset=add)
    c = CoxPHFitter().fit(s[["time", "ev", "poor_chew"] + CORE + add], "time", "ev")
    c0 = CoxPHFitter().fit(s[["time", "ev", "poor_chew"] + CORE], "time", "ev")
    out[lab] = dict(n=len(s), events=int(s.ev.sum()), hr=fmt(hr_row(c)), hr_M3_same_sample=fmt(hr_row(c0)))
# FI trajectory: observations while alive and before (and after) frailty, all interviews in cohort
L = data["long"]; L = L[L.pid.isin(d.pid) & L.fi.notna()].merge(d[["pid", "iw_date0", "poor_chew"] + CORE], on="pid")
L["t"] = (L.iw_date - L.iw_date0).dt.days / YR
L = L[L.t >= 0]
L["fi100"] = L.fi * 100
m = smf.mixedlm("fi100 ~ poor_chew*t + age10*t + female + edu2 + edu3 + edu4", L, groups=L.pid, re_formula="~t").fit(method="lbfgs")
ci = m.conf_int()
out["fi_trajectory_lmm"] = dict(observations=len(L), persons=int(L.pid.nunique()),
                                chew_baseline_diff=f"{m.params['poor_chew']:.2f} ({ci.loc['poor_chew',0]:.2f} to {ci.loc['poor_chew',1]:.2f})",
                                chew_x_time_per_year=f"{m.params['poor_chew:t']:.3f} ({ci.loc['poor_chew:t',0]:.3f} to {ci.loc['poor_chew:t',1]:.3f})",
                                p_chew_x_time=float(m.pvalues["poor_chew:t"]),
                                slope_ref_per_year=round(float(m.params["t"]), 3),
                                note="FI x100; random intercept and slope; adjusted for age (with age x time), sex, education; all interviews incl. after frailty onset; MAR under the mixed model")
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
