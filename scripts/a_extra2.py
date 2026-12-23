"""Index without the two oral-function-related activities (C202, C204; Table S4) and follow-up interview counts.
Usage: python3 a_extra2.py LIB_DIR DATA.pkl COHORT.pkl OUT.json"""
import sys, json, pickle, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import build_cohort, cox, hr_row, fmt, CORE
data = pickle.load(open(sys.argv[2], "rb")); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
out = {}
for lab, col in [("fi_without_C202_C204", "fi_nooral"), ("primary_check", "fi")]:
    dd = {k: v.copy() for k, v in data.items()}
    dd["long"]["fi"] = dd["long"][col]; dd["base"]["fi0"] = dd["base"][col + "0"]
    c, _ = build_cohort(dd)
    out[lab] = dict(n=len(c), events=int((c.event == 1).sum()), hr=fmt(hr_row(cox(c, CORE)[0])))
L = data["long"]; fu = L[L.pid.isin(d.pid) & (L.wave > 1)]
out["followup_interviews"] = int(len(fu)); out["followup_interviews_FI_missing"] = int(fu.fi.isna().sum())
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
