"""Participation by wave, comparison by final status, inverse-probability-of-censoring weights (IPCW), loss to follow-up as a third
competing event, and deaths after a long gap. Also writes the counting-process data used by a_weighted.py and a_weighted2.py."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, build_cohort, cox, hr_row, fmt, CORE, YR, AJ_SEED
import statsmodels.api as sm
from lifelines import CoxPHFitter, AalenJohansenFitter
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
long = data["long"]; long = long[long.pid.isin(d.pid) & long.fi.notna()]
med = data["long"].groupby("wave").iw_date.median()
out = {}

# ---------- participation status by wave (whole analytic cohort) ----------
iw = long.pivot(index="pid", columns="wave", values="iw_date").reindex(d.pid)
rows = []
for w in range(2, 11):
    interviewed = iw[w].notna()
    later = iw[[k for k in range(w + 1, 11)]].notna().any(axis=1) if w < 10 else pd.Series(False, index=iw.index)
    dead_by = d.set_index("pid").death_date.reindex(iw.index) <= med[w]
    frail_before = d.set_index("pid").apply(lambda r: r.event == 1 and r.time < (med[w] - r.iw_date0).days / YR, axis=1).reindex(iw.index)
    cat = np.select([interviewed, dead_by & ~interviewed, ~interviewed & later], ["interviewed", "deceased", "intermittent"], "lost")
    s = pd.Series(cat, index=iw.index)
    for g in (0, 1):
        sel = d.set_index("pid").poor_chew.reindex(iw.index) == g
        rows.append(dict(wave=w, year=2006 + 2 * (w - 1), group=g, **s[sel].value_counts().to_dict(),
                         frail_before=int(frail_before[sel].sum())))
    rows.append(dict(wave=w, year=2006 + 2 * (w - 1), group="all", **s.value_counts().to_dict(),
                     frail_before=int(frail_before.sum()), at_risk_interviewed=int((interviewed & ~frail_before).sum())))
part = pd.DataFrame(rows).fillna(0)
out["participation"] = part.to_dict("records")

# ---------- final status and attrition ----------
end10 = d.pid.map(iw[10].notna())
d["status"] = np.select([d.event == 1, d.event == 2, (d.event == 0) & end10], ["frailty", "death", "complete"], "lost")
out["final_status"] = {str(g): d[d.poor_chew == g].status.value_counts().to_dict() for g in (0, 1)}
out["final_status_all"] = d.status.value_counts().to_dict()
d["lost"] = (d.status == "lost").astype(int)
desc = {}
for st in ["complete", "frailty", "death", "lost"]:
    s = d[d.status == st]
    desc[st] = dict(n=len(s), age=f"{s.age.mean():.1f} ({s.age.std():.1f})", female=f"{s.female.mean()*100:.1f}",
                    edu_elem=f"{(s.edu==1).mean()*100:.1f}", chew=f"{s.poor_chew.mean()*100:.1f}",
                    fi0=f"{s.FI0.mean():.3f} ({s.FI0.std():.3f})", urban=f"{(data['base'].set_index('pid').stratum.reindex(s.pid).str.split('_').str[1]=='1').mean()*100:.1f}")
out["baseline_by_status"] = desc
# cause-specific hazard of non-death loss by chewing
d["ev_lost"] = d.lost
out["loss_hr_crude"] = fmt(hr_row(cox(d, [], ev="ev_lost")[0]))
out["loss_hr_adj"] = fmt(hr_row(cox(d, CORE, ev="ev_lost")[0]))
cl, _ = cox(d, CORE, ev="ev_lost")
out["loss_hr_terms"] = {k: fmt(hr_row(cl, k)) for k in ["poor_chew"] + CORE}
# lost proportion by group
out["lost_pct"] = {str(g): round(d[d.poor_chew == g].lost.mean() * 100, 1) for g in (0, 1)}

# ---------- three competing events: frailty / death / loss ----------
d["event3"] = np.where(d.status == "lost", 3, d.event)
cif3 = {}
for g in (0, 1):
    s = d[d.poor_chew == g]
    for k in (1, 2, 3):
        a = AalenJohansenFitter(calculate_variance=False, seed=AJ_SEED).fit(s.time, s.event3, event_of_interest=k)
        c = a.cumulative_density_; cif3[f"{k}_{g}"] = round(float(c[c.index <= 18].iloc[-1, 0]) * 100, 1)
out["cif_three_events_18y"] = cif3

# ---------- IPCW (non-death dropout) ----------
# One record per participant and wave (2..10) while under follow-up (no prior event, not censored earlier).
# Record boundaries lie midway between the median interview dates of consecutive waves, so that every
# interview of wave w falls inside record w; the record of wave 10 runs to the end of follow-up.
bnd = {w: med[w] + (med[w + 1] - med[w]) / 2 for w in range(2, 10)}
allw = data["long"].groupby("wave").iw_date.agg(["min", "max"])
assert all(allw.loc[w, "max"] <= bnd[w] for w in range(2, 10)) and all(allw.loc[w + 1, "min"] > bnd[w] for w in range(2, 10))
recs = []
dd = d.set_index("pid")
fihist = {pid: list(zip(g.wave, g.fi)) for pid, g in long.sort_values("wave").groupby("pid")}
lastw = {pid: max(k for k in range(1, 11) if pd.notna(iw.at[pid, k])) for pid in dd.index}
for pid, r in dd.iterrows():
    L = lastw[pid]
    lost = (r.event == 0) and (L < 10)             # no event, no death record, last interview before wave 10
    for w in range(2, 11):
        tw = np.inf if w == 10 else (bnd[w] - r.iw_date0).days / YR
        tprev = 0 if w == 2 else (bnd[w - 1] - r.iw_date0).days / YR
        cens = int(lost and w == L + 1)            # censored at the first wave after the last interview
        if not cens and r.time <= tprev + 1e-9:    # follow-up ended before this interval
            break
        died_in = r.event == 2 and r.time <= tw
        lastfi = [f for (k, f) in fihist.get(pid, []) if k < w]
        ends_here = (r.event > 0 and r.time <= tw) or cens or (lost and w == L and r.time <= tw)
        stop = r.time if (w == 10 or ends_here) else tw
        recs.append(dict(pid=pid, wave=w, start=tprev, stop=stop,
                         uncens=1 - cens, died=int(died_in), lastfi=lastfi[-1] * 10 if lastfi else r.fi01))
        if cens or (r.event > 0 and r.time <= tw):
            break
pw = pd.DataFrame(recs).merge(d[["pid", "poor_chew", "ev", "time"] + CORE], on="pid")
# censoring models among those not dying in the interval
fitset = pw[(pw.died == 0) & (pw.wave > 2)]   # no one can be censored at wave 2 (cohort requires follow-up)
X = pd.get_dummies(fitset.wave, prefix="w", drop_first=True, dtype=float)
den_X = sm.add_constant(pd.concat([X, fitset[["poor_chew", "lastfi"] + CORE].astype(float)], axis=1))
num_X = sm.add_constant(pd.concat([X, fitset[["poor_chew"] + CORE].astype(float)], axis=1))
num0_X = sm.add_constant(X)                    # numerator with wave only
den = sm.Logit(fitset.uncens, den_X).fit(disp=0)
num = sm.Logit(fitset.uncens, num_X).fit(disp=0)
num0 = sm.Logit(fitset.uncens, num0_X).fit(disp=0)
# the models are fitted for remaining under follow-up; odds ratios are also stored for loss to follow-up
out["ipcw_censoring_model"] = {k: f"OR {np.exp(v):.2f} (p={den.pvalues[k]:.4g})" for k, v in den.params.items() if not k.startswith("w_")}
ci = den.conf_int()
out["ipcw_loss_model"] = {k: dict(or_loss=f"{np.exp(-v):.2f} ({np.exp(-ci.loc[k, 1]):.2f}-{np.exp(-ci.loc[k, 0]):.2f})", p=round(float(den.pvalues[k]), 5))
                          for k, v in den.params.items() if not (k.startswith("w_") or k == "const")}
pw["p_den"] = 1.0; pw["p_num"] = 1.0; pw["p_num0"] = 1.0
pw.loc[fitset.index, "p_den"] = den.predict(den_X); pw.loc[fitset.index, "p_num"] = num.predict(num_X)
pw.loc[fitset.index, "p_num0"] = num0.predict(num0_X)
pw = pw.sort_values(["pid", "wave"])
pw["sw"] = pw.groupby("pid").p_num.cumprod() / pw.groupby("pid").p_den.cumprod()
pw["sw0"] = pw.groupby("pid").p_num0.cumprod() / pw.groupby("pid").p_den.cumprod()
out["ipcw_records"] = dict(person_waves=int(len(pw)), censoring_events=int((pw.uncens == 0).sum()),
                           lost=int(((d.event == 0) & d.pid.map(lastw).lt(10)).sum()), records_in_censoring_model=int(len(fitset)))
pw = pw[pw.stop > pw.start].copy()        # records with time at risk, for the weighted Cox model
lo_, hi_ = pw.sw.quantile([0.01, 0.99])
pw["sw_t"] = pw.sw.clip(lo_, hi_)
lo0, hi0 = pw.sw0.quantile([0.01, 0.99])
pw["sw0_t"] = pw.sw0.clip(lo0, hi0)
out["ipcw_weights"] = dict(mean=round(pw.sw.mean(), 3), min=round(pw.sw.min(), 3), max=round(pw.sw.max(), 3),
                           p1=round(lo_, 3), p99=round(hi_, 3))
# event indicator at end of interval
pw["ev_int"] = ((pw.ev == 1) & (np.isclose(pw.stop, pw.time))).astype(int)
pw.to_pickle(OUT.replace(".json", "_cp.pkl"))
def tvfit(df, wcol):
    c = CoxPHFitter().fit(df[["start", "stop", "ev_int", "poor_chew", wcol, "pid"] + CORE], "stop", "ev_int",
                          entry_col="start", weights_col=wcol, cluster_col="pid", robust=True)
    return hr_row(c)
pw["one"] = 1.0
out["hr_counting_unweighted"] = fmt(tvfit(pw, "one"))
out["hr_ipcw"] = fmt(tvfit(pw, "sw_t"))
out["hr_ipcw_untrunc"] = fmt(tvfit(pw, "sw"))
out["ipcw_wave_only_numerator"] = dict(min=round(pw.sw0.min(), 3), max=round(pw.sw0.max(), 3), p1=round(lo0, 3), p99=round(hi0, 3),
                                       hr=fmt(tvfit(pw, "sw0_t")), hr_untrunc=fmt(tvfit(pw, "sw0")))
out["cp_records"] = dict(records=int(len(pw)), person_years=round(float((pw.stop - pw.start).sum()), 1))
out["events_in_cp"] = int(pw.ev_int.sum())

# ---------- deaths after a long gap: censor at last observation ----------
d2, _ = build_cohort(data, cens_gap_death=2.5)
out["deaths_reclassified_gap"] = int(((d.event == 2).sum()) - (d2.event == 2).sum())
out["hr_death_gap_censored"] = fmt(hr_row(cox(d2, CORE)[0]))
out["death_gap_model"] = dict(n=int(len(d2)), events=int(d2.ev.sum()), dropped_no_followup_interview=int(len(d) - len(d2)))
json.dump(out, open(OUT, "w"), indent=1, default=str, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "participation"}, indent=1, default=str, ensure_ascii=False))
print(part[part.group == "all"].to_string())
