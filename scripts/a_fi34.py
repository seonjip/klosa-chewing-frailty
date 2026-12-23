"""Table S4: 34-item frailty index (31 items plus shopping, telephone use and medication management)."""
import sys, json, pickle, pandas as pd
sys.path.insert(0, "scripts")
from lib import build_cohort, cox, hr_row, fmt, CORE
data = pickle.load(open("work/data.pkl", "rb"))
out = {}
for lab, col in [("fi31_check", "fi"), ("fi34", "fi_34")]:
    dd = {k: v.copy() for k, v in data.items()}
    dd["long"]["fi"] = dd["long"][col]; dd["base"]["fi0"] = dd["base"][col + "0"]
    c, _ = build_cohort(dd)
    out[lab] = dict(n=len(c), events=int((c.event == 1).sum()), deaths=int((c.event == 2).sum()), hr=fmt(hr_row(cox(c, CORE)[0])))
json.dump(out, open("work/a_fi34.json", "w"), indent=1); print(out)
