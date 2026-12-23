"""Panel of observed states for the multistate model (1 = not frail, 2 = frail, 3 = dead).
One row for every interview of each cohort member, with the state given by the frailty index at that interview
(2 if the index is 0.25 or higher, otherwise 1), and one row for the date of death of those with a death record.
Times are years since the baseline interview. Interviews after the first observation of frailty are kept, so that
returns to an index below 0.25 are part of the data.
The output is an individual-level file: do not share it.
Usage: python3 a_msm_export.py LIB_DIR DATA.pkl COHORT.pkl OUT.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, YR
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
COV = ["poor_chew", "age10", "female", "edu2", "edu3", "edu4", "fi01"]
long = data["long"]; long = long[long.pid.isin(d.pid) & long.fi.notna()]
t0 = d.set_index("pid").iw_date0
iw = long[["pid", "wave", "iw_date", "fi"]].copy()
iw["time"] = (iw.iw_date - iw.pid.map(t0)).dt.days / YR
iw["state"] = np.where(iw.fi >= 0.25, 2, 1)
dr = d[d.death_date.notna()][["pid", "iw_date0", "death_date"]].copy()
dr["time"] = (dr.death_date - dr.iw_date0).dt.days / YR; dr["state"] = 3; dr["wave"] = 99
ms = pd.concat([iw[["pid", "wave", "time", "state"]], dr[["pid", "wave", "time", "state"]]], ignore_index=True)
ms = ms.merge(d[["pid"] + COV], on="pid").sort_values(["pid", "time"]).reset_index(drop=True)
ms["id"] = ms.groupby("pid", sort=False).ngroup() + 1          # running number; the survey identifier is not written out
# integrity checks
g = ms.groupby("id")
assert (g.time.diff().dropna() > 0).all(), "observation times must increase within participants"
assert (g.state.first() == 1).all() and (g.time.first() == 0).all(), "every participant starts not frail at time 0"
assert not ((ms.state == 3) & (g.cumcount(ascending=False) > 0)).any(), "death must be the last record"
tr = ms.assign(prev=g.state.shift(1)).dropna(subset=["prev"])
print("rows", len(ms), "| participants", ms.id.nunique(), "| interviews", int((ms.state < 3).sum()), "| deaths", int((ms.state == 3).sum()),
      "| frail at one or more interviews", int(ms[ms.state == 2].id.nunique()))
print("consecutive observed states (rows: from; columns: to)"); print(pd.crosstab(tr.prev.astype(int), tr.state).to_string())
ms[["id", "wave", "time", "state"] + COV].to_csv(OUT, index=False)
