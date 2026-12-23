"""Table S11: time-updated chewing exposure, transitions after incident frailty (index below 0.25 again, death), and E-value."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, CORE, hr_row, fmt, YR
from lifelines import CoxPHFitter
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
long = data["long"]; long = long[long.pid.isin(d.pid) & long.fi.notna()].sort_values(["pid", "wave"])
out = {}
dd = d.set_index("pid")

# ---------- time-updated chewing (last observed value carried forward, lagged) ----------
rows = []
for pid, g in long.groupby("pid"):
    r = dd.loc[pid]; t0 = r.iw_date0
    obs = [(w, (iw - t0).days / YR, ch) for w, iw, ch in zip(g.wave, g.iw_date, g.chew)]
    cur = r.chew0; start = 0.0
    for w, t, ch in obs[1:] + [(None, r.time, None)]:
        stop = min(t, r.time)
        if stop <= start:
            if w is not None and pd.notna(ch): cur = ch
            continue
        ev = int(r.ev == 1 and np.isclose(stop, r.time))
        rows.append((pid, start, stop, ev, int(cur in (4, 5)) if pd.notna(cur) else np.nan))
        start = stop
        if w is not None and pd.notna(ch): cur = ch          # update after the interval (lagged exposure)
        if stop >= r.time: break
tv = pd.DataFrame(rows, columns=["pid", "start", "stop", "ev", "chew_tv"]).merge(d[["pid"] + CORE], on="pid")
tv = tv.dropna(subset=["chew_tv"])
c = CoxPHFitter().fit(tv[["start", "stop", "ev", "chew_tv", "pid"] + CORE], "stop", "ev", entry_col="start",
                      cluster_col="pid", robust=True)
out["time_updated_chewing"] = dict(intervals=len(tv), events=int(tv.ev.sum()), hr=fmt(hr_row(c, "chew_tv")),
                                   note="chewing ability updated at each interview and applied to the following interval")
# exposure change descriptives
ch = long.pivot(index="pid", columns="wave", values="chew")
poor = ch.isin([4, 5]).where(ch.notna())
b = poor[1]
nxt = poor[2]
out["chewing_change_w1_to_w2"] = dict(n_both=int((b.notna() & nxt.notna()).sum()),
                                      poor_to_good=int(((b == 1) & (nxt == 0)).sum()),
                                      good_to_poor=int(((b == 0) & (nxt == 1)).sum()),
                                      stable_poor=int(((b == 1) & (nxt == 1)).sum()))

# ---------- transitions after incident frailty ----------
fr = d[d.ev == 1].copy()
rec, death_after = [], []
for r in fr.itertuples():
    g = long[long.pid == r.pid]
    t_det = r.iw_date0 + pd.Timedelta(days=r.time * YR)
    later = g[g.iw_date > t_det + pd.Timedelta(days=1)]
    rec.append(int((later.fi < 0.25).any()) if len(later) else np.nan)
    last = g.iw_date.max()
    if pd.notna(r.death_date) and r.death_date > t_det:
        death_after.append(((r.death_date - t_det).days / YR, 1))
    else:
        death_after.append(((max(last, t_det) - t_det).days / YR, 0))
fr["recovered"] = rec
fr["t_after"] = [x[0] for x in death_after]; fr["dead_after"] = [x[1] for x in death_after]
out["after_frailty"] = {str(g): dict(n=int((fr.poor_chew == g).sum()),
                                     with_later_assessment=int(fr[fr.poor_chew == g].recovered.notna().sum()),
                                     recovered_below_0_25=int(fr[fr.poor_chew == g].recovered.sum()),
                                     died_after_frailty=int(fr[fr.poor_chew == g].dead_after.sum())) for g in (0, 1)}
x = fr[fr.t_after > 0]
c = CoxPHFitter().fit(x[["t_after", "dead_after", "poor_chew"] + CORE], "t_after", "dead_after")
out["death_after_frailty_hr"] = fmt(hr_row(c))
out["illness_death_transition_counts"] = dict(nonfrail_to_frail=int(d.ev.sum()), nonfrail_to_death=int(d.evd.sum()),
                                              frail_to_death=int(fr.dead_after.sum()),
                                              frail_to_nonfrail_recovery=int(fr.recovered.sum()))

# ---------- E-value (common outcome: HR converted to RR, VanderWeele 2017) ----------
def ev_hr(hr):
    rr = (1 - 0.5 ** np.sqrt(hr)) / (1 - 0.5 ** np.sqrt(1 / hr))
    return rr + np.sqrt(rr * (rr - 1)) if rr > 1 else 1.0
c3 = CoxPHFitter().fit(d[["time", "ev", "poor_chew"] + CORE], "time", "ev")
h = hr_row(c3)
out["e_value"] = dict(hr=round(h["hr"], 3), lower=round(h["lo"], 3), e_point=round(ev_hr(h["hr"]), 2), e_lower_ci=round(ev_hr(h["lo"]), 2),
                      note="HR converted to approximate RR for a common outcome: RR=(1-0.5^sqrt(HR))/(1-0.5^sqrt(1/HR))")
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
