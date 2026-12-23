"""Table S5: status of the analytic cohort at each wave."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, YR
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
long = data["long"]; long = long[long.pid.isin(d.pid) & long.fi.notna()]
iw = long.pivot(index="pid", columns="wave", values="iw_date").reindex(d.pid.values)
dd = d.set_index("pid")
med = data["long"].groupby("wave").iw_date.median()
# wave at which incident frailty was first detected (interview whose time equals t_detect)
det_wave = pd.Series(np.nan, index=iw.index)
for w in range(2, 11):
    tw = (iw[w] - dd.iw_date0.reindex(iw.index)).dt.days / YR
    m = (dd.event.reindex(iw.index) == 1) & np.isclose(tw, dd.t_detect.reindex(iw.index))
    det_wave[m] = w
rows = []
for w in range(2, 11):
    inter = iw[w].notna()
    later = iw[[k for k in range(w + 1, 11)]].notna().any(axis=1) if w < 10 else pd.Series(False, index=iw.index)
    dead = dd.death_date.reindex(iw.index) <= med[w]
    has_death = dd.death_date.reindex(iw.index).notna()
    frail_prior = (dd.event.reindex(iw.index) == 1) & (dd.t_detect.reindex(iw.index) < (med[w] - dd.iw_date0.reindex(iw.index)).dt.days / YR)
    st = np.select([inter, dead, ~inter & later, ~inter & ~later & has_death], 
                   ["Interviewed", "Died before wave", "Missed wave, returned later", "Not re-interviewed, died later"],
                   "Not re-interviewed, no death record")
    for grp, sel in [("All", pd.Series(True, index=iw.index)), ("Good-to-fair", dd.poor_chew.reindex(iw.index) == 0),
                     ("Chewing difficulty", dd.poor_chew.reindex(iw.index) == 1)]:
        vc = pd.Series(st[sel.values]).value_counts()
        row = dict(wave=w, year=2006 + 2 * (w - 1), group=grp, N=int(sel.sum()))
        row.update({k: int(vc.get(k, 0)) for k in ["Interviewed", "Died before wave", "Missed wave, returned later",
                                                    "Not re-interviewed, died later", "Not re-interviewed, no death record"]})
        row["At risk: interviewed, not frail at an earlier wave"] = int((inter & ~(det_wave < w) & sel).sum())
        row["Incident frailty first detected at this wave"] = int(((det_wave == w) & sel).sum())
        rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(t[t.group == "All"].drop(columns="group").to_string(index=False))
print(t[t.wave == 10].to_string(index=False))
