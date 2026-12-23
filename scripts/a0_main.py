"""Analytic cohort and participant flow, Table 2 (Models 1-3 and death before frailty), Table 4 (chewing score), crude cumulative incidence."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, build_cohort, cox, hr_row, fmt, cif_at, CORE
data = load(sys.argv[2])
d, flow = build_cohort(data, verbose=True)
d.to_pickle(sys.argv[3])
out = {"flow": flow}
n = len(d)
out["cohort"] = dict(N=n, person_years=round(d.time.sum(), 0), median_fu=round(d.time.median(), 2),
                     max_fu=round(d.time.max(), 2), incident_frailty=int(d.ev.sum()),
                     death_before_frailty=int(d.evd.sum()), censored=int((d.event == 0).sum()),
                     pct_chew=round(d.poor_chew.mean() * 100, 1), n_chew=int(d.poor_chew.sum()),
                     mean_age=round(d.age.mean(), 1), sd_age=round(d.age.std(), 1),
                     pct_female=round(d.female.mean() * 100, 1),
                     n_45_64=int((d.age < 65).sum()), pct_45_64=round((d.age < 65).mean() * 100, 1))
for g in (0, 1):
    s = d[d.poor_chew == g]
    out[f"rate_{g}"] = round(s.ev.sum() / s.time.sum() * 1000, 1)
# Table 2 cause-specific
m = {}
m["M1"] = hr_row(cox(d, [])[0])
m["M2"] = hr_row(cox(d, ["age10", "female"])[0])
m["M3"] = hr_row(cox(d, CORE)[0])
c3, _ = cox(d, CORE)
m["sex_only_frailty"] = hr_row(cox(d, [], expo="female")[0], "female")
m["death_M3"] = hr_row(cox(d, CORE, ev="evd")[0])
out["models"] = {k: dict(v, txt=fmt(v)) for k, v in m.items()}
out["M3_all_terms"] = {k: fmt(hr_row(c3, k)) for k in ["poor_chew"] + CORE}
# CIF at 10 and 18 years
out["cif"] = {f"{k}_{g}_{t}": round(cif_at(d, k, g, t) * 100, 1) for k in (1, 2) for g in (0, 1) for t in (10, 18)}
# Table 4: chewing score
d["chew_cat"] = d.chew0.astype(int)
for k in (2, 3, 4, 5):
    d[f"ch{k}"] = (d.chew_cat == k).astype(int)
from lifelines import CoxPHFitter
sub = d[["time", "ev", "ch2", "ch3", "ch4", "ch5"] + CORE]
c = CoxPHFitter().fit(sub, "time", "ev")
out["dose"] = {k: fmt(hr_row(c, k)) for k in ["ch2", "ch3", "ch4", "ch5"]}
out["dose_n"] = d.chew_cat.value_counts().sort_index().to_dict()
d["chew_cont"] = d.chew0
ct = CoxPHFitter().fit(d[["time", "ev", "chew_cont"] + CORE], "time", "ev")
out["trend"] = dict(hr_row(ct, "chew_cont"), txt=fmt(hr_row(ct, "chew_cont")))
print(json.dumps(out, indent=1, default=float, ensure_ascii=False))
json.dump(out, open(sys.argv[4], "w"), indent=1, default=float, ensure_ascii=False)
