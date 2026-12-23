"""Dates of death, distribution of the frailty index, missed waves, and models by baseline frailty index.
  - dates of death with imputed components, by exposure group, and sensitivity analyses without them
  - deaths after the median interview date of wave 10 (reference date of the wave-by-wave table)
  - distribution of the frailty index at baseline and at each wave; missing responses per item
  - model without the baseline frailty index; estimates by band of the baseline index
  - frailty first observed after one or more missed waves; follow-up stopped before the first missed wave
Usage: python3 a_dates_index.py LIB_DIR DATA.pkl COHORT.pkl OUT.json"""
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, sys.argv[1])
from lib import load, cox, hr_row, fmt, CORE, YR
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
long = data["long"]; long = long[long.pid.isin(data["base"].pid)]          # original panel only
out = {}
G = {0: "good_to_fair", 1: "chewing_difficulty"}


def est(x, covs=CORE, ev="ev"):
    return fmt(hr_row(cox(x, covs, ev=ev)[0]))


def line(x):
    return dict(n=int(len(x)), frailty=int(x.ev.sum()), deaths_before_frailty=int(x.evd.sum()), hr=est(x), hr_death=est(x, ev="evd"))


# ---- 1. dates of death
dth = d.exit_wave.notna()
year_ok = d.dy.notna() & (d.dy > 0); month_ok = d.dm.notna() & d.dm.between(1, 12); day_ok = d.dd.notna() & d.dd.between(1, 31)
d["dd_status"] = np.select([dth & ~year_ok, dth & year_ok & ~month_ok, dth & year_ok & month_ok & ~day_ok, dth],
                           ["year_imputed", "month_and_day_imputed", "day_imputed", "complete"], "no_death_record")
order = ["complete", "day_imputed", "month_and_day_imputed", "year_imputed"]


def by_group(x):
    t = pd.crosstab(x.dd_status, x.poor_chew).reindex(order).fillna(0).astype(int)
    return {s: dict({G[g]: int(t.loc[s, g]) for g in (0, 1)}, all=int(t.loc[s].sum())) for s in order}


D = d[dth]
out["death_dates_by_exposure"] = dict(all_deaths=by_group(D), deaths_before_frailty=by_group(D[D.event == 2]),
                                      n_deaths={G[g]: int((D.poor_chew == g).sum()) for g in (0, 1)},
                                      n_deaths_before_frailty={G[g]: int(((D.poor_chew == g) & (D.event == 2)).sum()) for g in (0, 1)})
tab = pd.crosstab(D.dd_status != "complete", D.poor_chew)
out["death_dates_by_exposure"]["p_any_imputed_vs_exposure"] = round(float(stats.chi2_contingency(tab, correction=False)[1]), 5)
out["death_dates_by_exposure"]["year_imputed_by_event"] = dict(frailty_observed_first=int(((D.dd_status == "year_imputed") & (D.event == 1)).sum()),
                                                               death_before_frailty=int(((D.dd_status == "year_imputed") & (D.event == 2)).sum()))
out["death_date_sensitivity"] = dict(primary=line(d), year_imputed_excluded=line(d[d.dd_status != "year_imputed"]),
                                     any_imputed_excluded=line(d[d.dd_status.isin(["complete", "no_death_record"])]))

# ---- 2. deaths after the reference date of wave 10 in the wave-by-wave table (median interview date)
ref10 = data["long"][data["long"].wave == 10].iw_date.median()   # all respondents of wave 10 in the structured file, as in a_flowtable.py
                                                                 # (the original-panel median is one day later; the counts are the same)
late = D[D.death_date > ref10]
out["deaths_after_wave10_reference"] = dict(reference_date=str(ref10.date()), before=int((D.death_date < ref10).sum()), on=int((D.death_date == ref10).sum()),
                                            after=int(len(late)), after_by_group={G[g]: int((late.poor_chew == g).sum()) for g in (0, 1)},
                                            after_death_before_frailty=int((late.event == 2).sum()), after_frailty_observed_first=int((late.event == 1).sum()),
                                            after_exit_wave=sorted(late.exit_wave.astype(int).unique().tolist()), after_any_imputed=int((late.dd_status != "complete").sum()))

# ---- 3. frailty index: distribution at baseline and at each wave, missing responses per item
def dist(s):
    qs = s.quantile([.05, .25, .5, .75, .95, .99])
    return dict(n=int(len(s)), mean=round(float(s.mean()), 6), sd=round(float(s.std()), 6), p5=round(float(qs[.05]), 6), q1=round(float(qs[.25]), 6),
                median=round(float(qs[.5]), 6), q3=round(float(qs[.75]), 6), p95=round(float(qs[.95]), 6), p99=round(float(qs[.99]), 6),
                max=round(float(s.max()), 6), zero=int((s == 0).sum()))


edges = [0.05, 0.10, 0.15, 0.20, 0.25]; labels = ["0", ">0 to <0.05", "0.05 to <0.10", "0.10 to <0.15", "0.15 to <0.20", "0.20 to <0.25"]


def bands(s):
    k = np.where(s == 0, 0, 1 + np.searchsorted(edges, s.values, side="right"))
    return {labels[i]: int((k == i).sum()) for i in range(6)}


out["fi_baseline"] = {name: dict(dist(x.FI0), bands=bands(x.FI0)) for name, x in [("all", d), (G[0], d[d.poor_chew == 0]), (G[1], d[d.poor_chew == 1])]}
b0 = data["base"].fi0
out["fi_baseline_before_exclusions"] = dict(dist(b0), bands=bands(b0[b0 < 0.25]), frail=int((b0 >= 0.25).sum()))
items = data["items_w1"]; cols = [c for c in items.columns if c not in ("pid", "C214", "C216", "C217")]
assert len(cols) == 31
inc = items.pid.isin(d.pid)
out["item_missing_baseline"] = dict(cohort={c: int(items.loc[inc, c].isna().sum()) for c in cols}, all_baseline={c: int(items[c].isna().sum()) for c in cols},
                                    cohort_by_number_missing={str(int(k)): int(v) for k, v in items.loc[inc, cols].isna().sum(axis=1).value_counts().sort_index().items()})
comp = items[cols].dropna(); k = len(cols)
out["cronbach_alpha_baseline"] = dict(n=int(len(comp)), alpha=round(float(k / (k - 1) * (1 - comp.var(ddof=1).sum() / comp.sum(axis=1).var(ddof=1))), 4))
lc = long[long.pid.isin(d.pid)]
out["fi_by_wave"] = {str(int(w)): dict(n=int(len(s)), mean=round(float(s.mean()), 6), median=round(float(s.median()), 6), p99=round(float(s.quantile(.99)), 6),
                                         max=round(float(s.max()), 6), zero_pct=round(float((s == 0).mean() * 100), 4), frail_pct=round(float((s >= 0.25).mean() * 100), 4))
                     for w, s in lc.groupby("wave").fi}
wide = lc.pivot(index="pid", columns="wave", values="fi")
out["fi_spearman_consecutive_waves"] = {f"{w}-{w+1}": round(float(wide[w].corr(wide[w + 1], method="spearman")), 3) for w in range(1, 10)}

# ---- 4. adjustment without the baseline index; estimates by band of the baseline index
out["model_age_sex_education"] = est(d, ["age10", "female", "edu2", "edu3", "edu4"])
cut = [(-1, 0.05, "<0.05"), (0.05, 0.10, "0.05 to <0.10"), (0.10, 0.15, "0.10 to <0.15"), (0.15, 0.25, "0.15 to <0.25")]
fb, coefs = {}, []
for lo, hi, lab in cut:
    x = d[(d.FI0 >= lo) & (d.FI0 < hi)]; c = cox(x, CORE)[0]
    fb[lab] = dict(n=int(len(x)), chewing_difficulty=int(x.poor_chew.sum()), events=int(x.ev.sum()), hr=fmt(hr_row(c)))
    coefs.append((c.params_["poor_chew"], c.standard_errors_["poor_chew"]))
b = np.array([c[0] for c in coefs]); w = 1 / np.array([c[1] for c in coefs]) ** 2
Q = float((w * (b - (w * b).sum() / w.sum()) ** 2).sum())
x = d.copy(); x["band"] = np.searchsorted([0.05, 0.10, 0.15], x.FI0.values, side="right")
for j in (1, 2, 3):
    x[f"b{j}"] = (x.band == j).astype(int); x[f"pb{j}"] = x[f"b{j}"] * x.poor_chew
l0 = cox(x, CORE + ["b1", "b2", "b3"])[0].log_likelihood_; l1 = cox(x, CORE + ["b1", "b2", "b3", "pb1", "pb2", "pb3"])[0].log_likelihood_
out["fi_bands"] = dict(estimates=fb, heterogeneity_separate_fits=dict(Q=round(Q, 3), df=3, p=round(float(stats.chi2.sf(Q, 3)), 4)),
                       heterogeneity_product_terms=dict(lr_chi2=round(2 * (l1 - l0), 3), df=3, p=round(float(stats.chi2.sf(2 * (l1 - l0), 3)), 4)))

# ---- 5. missed waves
lw = lc.sort_values(["pid", "wave"])[["pid", "wave", "iw_date", "fi"]].copy()
lw["prev_wave"] = lw.groupby("pid").wave.shift(1); lw["prev_iw"] = lw.groupby("pid").iw_date.shift(1)
t0 = d.set_index("pid").iw_date0
frail = lw[(lw.wave > 1) & (lw.fi >= 0.25)].groupby("pid").first()                 # first follow-up interview with frailty
ev = d[d.event == 1].merge(frail[["wave", "prev_wave"]], left_on="pid", right_index=True)
ev["missed"] = (ev.wave - ev.prev_wave) > 1
out["frailty_after_missed_wave"] = dict(events=int(len(ev)), after_missed_wave=int(ev.missed.sum()),
                                        by_group={G[g]: dict(events=int((ev.poor_chew == g).sum()), after_missed_wave=int((ev.missed & (ev.poor_chew == g)).sum())) for g in (0, 1)})
gap = lw[(lw.wave - lw.prev_wave) > 1].groupby("pid").first()                      # first return after a missed wave
x = d.merge(gap[["prev_iw"]].rename(columns={"prev_iw": "gap_from"}), left_on="pid", right_index=True, how="left")
t_gap = (x.gap_from - x.iw_date0).dt.days / YR
cutm = x.gap_from.notna() & (x.time > t_gap)
x.loc[cutm, ["ev", "evd"]] = 0; x.loc[cutm, "event"] = 0; x.loc[cutm, "time"] = t_gap[cutm]
out["frailty_after_missed_wave"]["returned_after_missed_wave"] = int(x.gap_from.notna().sum())
out["frailty_after_missed_wave"]["returned_after_missed_wave_by_group"] = {G[g]: int((x.gap_from.notna() & (x.poor_chew == g)).sum()) for g in (0, 1)}
out["censored_before_first_missed_wave"] = dict(line(x[x.time > 0]), follow_up_cut=int(cutm.sum()), no_time_at_risk=int((x.time <= 0).sum()))

# ---- 6. interval between the last interview and death; numbers under observation
last_iw = lc.groupby("pid").iw_date.max()
z = d[d.event == 2]; g_ = (z.death_date - z.pid.map(last_iw)).dt.days / YR
out["last_interview_to_death_years"] = dict(n=int(len(z)), le_1=int((g_ <= 1).sum()), gt_1_le_2_5=int(((g_ > 1) & (g_ <= 2.5)).sum()), gt_2_5=int((g_ > 2.5).sum()),
                                            median=round(float(g_.median()), 2))
out["under_observation"] = {str(t): {G[g]: int(((d.time >= t) & (d.poor_chew == g)).sum()) for g in (0, 1)} for t in (5, 10, 15, 16)}
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
