"""Discrete-time model without and with the interval ending in death, frailty confirmed at the next assessment, participants excluded
for lack of follow-up, and numbers at risk at the time horizons."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, build_cohort, cox, hr_row, fmt, CORE, YR
import statsmodels.api as sm
from scipy import stats
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
out = {}
long = data["long"]; long = long[long.pid.isin(d.pid) & long.fi.notna()].sort_values(["pid", "wave"])
dd2 = d.set_index("pid")
def dt_records(include_death):
    recs = []
    for pid, g in long.groupby("pid"):
        r = dd2.loc[pid]; prev = r.iw_date0; prevw = 1; stopped = False
        for row in g[g.wave > 1].itertuples():
            if r.event == 1 and row.iw_date > prev and (row.iw_date - r.iw_date0).days / YR > r.time + 1e-6:
                stopped = True; break
            y = int(row.fi >= 0.25)
            recs.append((pid, row.wave, y, np.log((row.iw_date - prev).days / YR)))
            prev = row.iw_date; prevw = int(row.wave)
            if y: stopped = True; break
        if include_death and not stopped and r.event == 2:
            recs.append((pid, min(prevw + 1, 10), 0, np.log(max((r.death_date - prev).days, 1) / YR)))
    return pd.DataFrame(recs, columns=["pid", "wave", "y", "logint"])
for lab, inc in [("without_death_intervals", False), ("death_intervals_as_nonevents", True)]:
    pw = dt_records(inc).merge(d[["pid", "poor_chew"] + CORE], on="pid")
    wv = pw.wave   # a death interval belongs to the period of the wave after the last interview
    X = sm.add_constant(pd.concat([pd.get_dummies(wv, prefix="w", drop_first=True, dtype=float),
                                   pw[["poor_chew"] + CORE].astype(float)], axis=1))
    gl = sm.GLM(pw.y, X, family=sm.families.Binomial(link=sm.families.links.CLogLog()), offset=pw.logint).fit(
        cov_type="cluster", cov_kwds={"groups": pw.pid})
    b, se = gl.params["poor_chew"], gl.bse["poor_chew"]
    out[f"discrete_{lab}"] = dict(records=len(pw), events=int(pw.y.sum()),
                                  hr=f"{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})")
out["deaths_before_frailty"] = int((d.event == 2).sum())
# --- confirmation rule components
dc, _ = build_cohort(data, confirm=True)
dc = dc[dc.pid.isin(d.pid)]
ev = dc[dc.ev == 1]
lw = long.groupby("pid").iw_date.max()
tdet_date = ev.iw_date0 + pd.to_timedelta(ev.t_detect * YR, unit="D")
is_last = (tdet_date - ev.pid.map(lw)).abs() < pd.Timedelta(days=2)
out["confirmed_events_total"] = int(len(ev))
out["confirmed_by_next_assessment"] = int((~is_last).sum())
out["retained_because_death_followed_last_frail_assessment"] = int(is_last.sum())
out["confirmed_rule_hr"] = fmt(hr_row(cox(dc, CORE)[0]))
# strict: deaths after an unconfirmed final frail assessment are not counted as frailty; censored at the previous assessment
strict = dc.copy()
p_last = set(ev.pid[is_last])
prevobs = long[long.wave > 1].groupby("pid").iw_date.apply(lambda s: s.iloc[-2] if len(s) > 1 else pd.NaT)
m = strict.pid.isin(p_last)
pv = strict.loc[m, "pid"].map(prevobs)
strict.loc[m, "time"] = np.where(pv.notna(), (pv - strict.loc[m, "iw_date0"]).dt.days / YR, 0)
strict.loc[m, "ev"] = 0; strict.loc[m, "event"] = 0
strict = strict[strict.time > 0]
out["strict_next_assessment_only"] = dict(n=len(strict), events=int(strict.ev.sum()), hr=fmt(hr_row(cox(strict, CORE)[0])))
# --- excluded 496 vs analytic cohort
b = data["base"].copy(); b = b[(b.fi0 < 0.25) & b.chew0.notna() & b.age.notna() & b.edu.notna()]
b["grp"] = np.where(b.pid.isin(d.pid), "included", "excluded")
b["poor_chew"] = b.chew0.isin([4, 5]).astype(int)
res = {"n": b.grp.value_counts().to_dict()}
for v, kind in [("age", "mean"), ("female", "prop"), ("poor_chew", "prop"), ("fi0", "mean"), ("married", "prop"), ("denture0", "prop")]:
    x = b[b.grp == "included"][v].dropna(); y = b[b.grp == "excluded"][v].dropna()
    if kind == "mean":
        p = stats.ttest_ind(x, y).pvalue; sd = np.sqrt((x.var() + y.var()) / 2); smd = (x.mean() - y.mean()) / sd
        res[v] = dict(included=f"{x.mean():.3f} ({x.std():.3f})", excluded=f"{y.mean():.3f} ({y.std():.3f})", p=float(p), smd=round(float(smd), 2))
    else:
        tab = pd.crosstab(b[v].notna() & (b[v] == 1), b.grp); p = stats.chi2_contingency(tab)[1]
        px, py = x.mean(), y.mean(); smd = (px - py) / np.sqrt((px * (1 - px) + py * (1 - py)) / 2)
        res[v] = dict(included=f"{(x==1).sum()} ({px*100:.1f})", excluded=f"{(y==1).sum()} ({py*100:.1f})", p=float(p), smd=round(float(smd), 2))
ex = b[b.grp == "excluded"]; inc = b[b.grp == "included"]
e = pd.crosstab(b.edu, b.grp, normalize="columns").round(3).to_dict(); res["edu_col_pct"] = e
res["edu_p"] = float(stats.chi2_contingency(pd.crosstab(b.edu, b.grp))[1])
res["inc_median"] = dict(included=float(inc.hhinc.median()), excluded=float(ex.hhinc.median()))
out["excluded_vs_included"] = res
# --- horizon timing: years from baseline to each wave's interview
iw = long.merge(d[["pid", "iw_date0"]], on="pid"); iw["yrs"] = (iw.iw_date - iw.iw_date0).dt.days / YR
out["years_to_wave"] = {int(w): dict(n=int(len(g)), q=[round(float(x), 2) for x in g.yrs.quantile([0.05, 0.25, 0.5, 0.75, 0.95])])
                        for w, g in iw.groupby("wave") if w >= 8}
out["wave_dates"] = {int(w): [str(g.iw_date.min().date()), str(g.iw_date.median().date()), str(g.iw_date.max().date())]
                     for w, g in long.groupby("wave") if w >= 8}
out["at_risk_15y"] = int((d.time >= 15).sum()); out["at_risk_16y"] = int((d.time >= 16).sum()); out["at_risk_17y"] = int((d.time >= 17).sum())
out["death_date_completeness"] = dict(with_death=int(d.death_date.notna().sum()),
                                      deaths_before_frailty=int((d.event == 2).sum()))
json.dump(out, open(OUT, "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
