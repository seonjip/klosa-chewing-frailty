"""Descriptive values quoted in the text and tables that no other step writes out:
follow-up summaries, events and incidence by chewing score (Table 4), death-date handling and interview periods."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import load, YR
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); OUT = sys.argv[4]
out = {}


def q(s):
    return dict(median=round(float(s.median()), 3), q1=round(float(s.quantile(.25)), 3), q3=round(float(s.quantile(.75)), 3))


# follow-up
out["followup_years"] = dict(all=q(d.time), good_to_fair=q(d[d.poor_chew == 0].time), chewing_difficulty=q(d[d.poor_chew == 1].time),
                             person_years=round(float(d.time.sum()), 2), max=round(float(d.time.max()), 2))
n = len(d)
out["events"] = dict(n=n, frailty=int(d.ev.sum()), frailty_pct=round(100 * d.ev.mean(), 3), death=int(d.evd.sum()),
                     death_pct=round(100 * d.evd.mean(), 3), censored=int((d.event == 0).sum()))
out["rates_per_1000py"] = {str(g): round(1000 * float(s.ev.sum() / s.time.sum()), 3) for g, s in d.groupby("poor_chew")}

# Table 4: chewing score
t4 = {}
for k, s in d.groupby("chew0"):
    t4[str(int(k))] = dict(n=int(len(s)), events=int(s.ev.sum()), person_years=round(float(s.time.sum()), 1),
                           rate_per_1000py=round(1000 * float(s.ev.sum() / s.time.sum()), 2))
out["table4_by_score"] = t4

# death dates among cohort members with a death record
b = d[d.exit_wave.notna()]
year_ok = b.dy.notna() & (b.dy > 0)
month_ok = b.dm.notna() & b.dm.between(1, 12)
day_ok = b.dd.notna() & b.dd.between(1, 31)
long = data["long"]; long = long[long.pid.isin(d.pid)]
last_iw = long.groupby("pid").iw_date.max()
med_iw = data["long"].groupby("wave").iw_date.median()
moved = dict(recorded=0, imputed=0); impossible = 0
for r in b.itertuples():
    li = last_iw.get(r.pid)
    full = bool(pd.notna(r.dy) and r.dy > 0 and pd.notna(r.dm) and 1 <= r.dm <= 12 and pd.notna(r.dd) and 1 <= r.dd <= 31)
    if pd.notna(r.dy) and r.dy > 0:
        if pd.notna(r.dm) and 1 <= r.dm <= 12:
            m = int(r.dm); dday = int(r.dd) if pd.notna(r.dd) and 1 <= r.dd <= 31 else 15
        else:
            m, dday = 7, 2
        try:
            dt = pd.Timestamp(int(r.dy), m, dday)
        except ValueError:
            dt = pd.Timestamp(int(r.dy), m, 15); impossible += 1
    else:
        dt = li + (med_iw[int(r.exit_wave)] - li) / 2
    if dt <= li:
        moved["recorded" if full else "imputed"] += 1
out["death_dates"] = dict(with_death_record=int(len(b)), complete=int((year_ok & month_ok & day_ok).sum()),
                          day_missing_only=int((year_ok & month_ok & ~day_ok).sum()),
                          month_missing=int((year_ok & ~month_ok).sum()), year_missing=int((~year_ok).sum()),
                          impossible_day_set_to_15th=impossible, moved_to_day_after_last_interview=moved)

# interview periods, all respondents in the structured files (the original panel and, from wave 5, the panel members added in 2014)
out["interview_period"] = {str(int(w)): [str(s.min().date()), str(s.median().date()), str(s.max().date())]
                           for w, s in data["long"].groupby("wave").iw_date}
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
