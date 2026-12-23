"""Two sensitivity analyses: corrected dates of death, and proxy answers in the baseline health section.
  - deaths with any imputed or corrected date excluded: the imputed components of Table S12, recorded dates with an
    impossible calendar day, and recorded dates on or before the last interview that were moved to the day after it
  - participants whose baseline health-status section (which holds the chewing items) was answered by a proxy excluded;
    a proxy is identified by a recorded proxy relationship for that section (w01C143a)
Usage: python3 a_dates_proxy.py LIB_DIR DATA.pkl COHORT.pkl STR01.sav OUT.json"""
import sys, json, numpy as np, pandas as pd, pyreadstat
sys.path.insert(0, sys.argv[1])
from lib import load, cox, hr_row, fmt, CORE
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); W01 = sys.argv[4]; OUT = sys.argv[5]
long = data["long"]; long = long[long.pid.isin(data["base"].pid)]
li = long.groupby("pid").iw_date.max()
out = {}
G = {0: "good_to_fair", 1: "chewing_difficulty"}


def line(x):
    return dict(n=int(len(x)), frailty=int(x.ev.sum()), hr=fmt(hr_row(cox(x, CORE)[0])))


# ---- death dates: imputed components (as in a_dates_index.py) plus corrected recorded dates
dth = d.exit_wave.notna()
year_ok = d.dy.notna() & (d.dy > 0); month_ok = d.dm.notna() & d.dm.between(1, 12); day_ok = d.dd.notna() & d.dd.between(1, 31)
d["dd_status"] = np.select([dth & ~year_ok, dth & year_ok & ~month_ok, dth & year_ok & month_ok & ~day_ok, dth],
                           ["year_imputed", "month_and_day_imputed", "day_imputed", "complete"], "no_death_record")


def valid(r):
    try:
        pd.Timestamp(int(r.dy), int(r.dm), int(r.dd)); return True
    except (ValueError, TypeError):
        return False


def raw_date(r):                        # date before any move, by the rules of lib.death_dates
    if r.dd_status == "year_imputed":
        return pd.NaT                   # placed between the last interview and the exit wave by construction
    m = int(r.dm) if r.dd_status in ("day_imputed", "complete") else 7
    dd = int(r.dd) if r.dd_status == "complete" else (15 if r.dd_status == "day_imputed" else 2)
    try:
        return pd.Timestamp(int(r.dy), m, dd)
    except ValueError:
        return pd.Timestamp(int(r.dy), m, 15)


D = d[dth].copy(); D["li"] = D.pid.map(li)
D["impossible_day"] = (D.dd_status == "complete") & ~D.apply(valid, axis=1)
D["moved"] = D.apply(raw_date, axis=1) <= D.li
assert int((D[D.moved].death_date == D[D.moved].li + pd.Timedelta(days=1)).sum()) == int(D.moved.sum())
imputed = D.dd_status != "complete"
corrected = imputed | D.impossible_day | D.moved
out["death_dates_corrected"] = dict(
    imputed_component=int(imputed.sum()), impossible_day_recorded=int(D.impossible_day.sum()),
    moved=int(D.moved.sum()), moved_recorded=int((D.moved & ~imputed).sum()), moved_imputed=int((D.moved & imputed).sum()),
    any_imputed_or_corrected=int(corrected.sum()),
    excluded=line(d[~d.pid.isin(D[corrected].pid)]))

# ---- proxy answers to the baseline health-status section
w1, _ = pyreadstat.read_sav(W01, usecols=["pid", "w01C143a"])
proxy = d.pid.map(w1.set_index("pid").w01C143a.notna()).fillna(False).astype(bool)
out["proxy_health_section"] = dict(original_panel=int(w1.w01C143a.notna().sum()), cohort=int(proxy.sum()),
                                   by_group={G[g]: int((proxy & (d.poor_chew == g)).sum()) for g in (0, 1)},
                                   excluded=line(d[~proxy]))
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
