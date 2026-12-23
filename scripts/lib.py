"""Shared cohort construction and model helpers."""
import pickle, warnings
import numpy as np, pandas as pd
from lifelines import CoxPHFitter, AalenJohansenFitter
warnings.filterwarnings("ignore")
YR = 365.25
CORE = ["age10", "female", "edu2", "edu3", "edu4", "fi01"]


def load(path):
    return pickle.load(open(path, "rb"))


def death_dates(base, long):
    """Death date with imputation rules; returns Series of Timestamps (NaT if no death record)."""
    last_iw = long.groupby("pid").iw_date.max()
    med_iw = long.groupby("wave").iw_date.median()
    out = {}
    for r in base[base.exit_wave.notna()].itertuples():
        li = last_iw.get(r.pid)
        if pd.notna(r.dy) and r.dy > 0:
            if pd.notna(r.dm) and 1 <= r.dm <= 12:          # month known; day unknown -> 15th
                m = int(r.dm)
                d = int(r.dd) if pd.notna(r.dd) and 1 <= r.dd <= 31 else 15
            else:                                           # month unknown -> mid-year (2 July)
                m, d = 7, 2
            try:
                dt = pd.Timestamp(int(r.dy), m, d)
            except ValueError:
                dt = pd.Timestamp(int(r.dy), m, 15)
        else:   # unknown death year: midpoint between last interview and exit-wave median interview
            dt = li + (med_iw[int(r.exit_wave)] - li) / 2
        if dt <= li:                 # same-year death imputed before last interview: place just after it
            dt = li + pd.Timedelta(days=1)
        out[r.pid] = dt
    return pd.Series(out)


def build_cohort(data, fi_var="fi", thr=0.25, assign="end", confirm=False, expo="chew0",
                 cens_gap_death=None, verbose=False):
    """Person-level competing-risk data. event: 1 incident frailty, 2 death before frailty, 0 censored."""
    base, long = data["base"].copy(), data["long"]
    long = long[long.pid.isin(base.pid)]
    obs = long[long[fi_var].notna()].sort_values(["pid", "wave"])
    flow = {"original sample": len(base)}
    b0 = base[f"{fi_var}0"] if f"{fi_var}0" in base else base.pid.map(obs[obs.wave == 1].set_index("pid")[fi_var])
    base["FI0"] = b0
    base = base[base.FI0 < thr]; flow["not frail at baseline"] = len(base)
    base = base[base[expo].notna()]; flow["non-missing chewing ability"] = len(base)
    base = base[base.age.notna() & base.edu.notna()]; flow["non-missing core covariates"] = len(base)
    ddate = death_dates(base, long)
    base["death_date"] = base.pid.map(ddate)
    rows = []
    g = {pid: d for pid, d in obs[obs.wave > 1].groupby("pid")}
    for r in base.itertuples():
        t0 = r.iw_date0
        f = g.get(r.pid)
        tf, ev, tprev = None, 0, None
        if f is not None:
            fw = f[f[fi_var] >= thr]
            if len(fw):
                if confirm:
                    seq = f.reset_index(drop=True)
                    for i in range(len(seq)):
                        if seq.loc[i, fi_var] >= thr:
                            nxt_frail = i + 1 < len(seq) and seq.loc[i + 1, fi_var] >= thr
                            last_then_death = i + 1 == len(seq) and pd.notna(r.death_date)
                            if nxt_frail or last_then_death:
                                tf = seq.loc[i, "iw_date"]
                                tprev = seq.loc[i - 1, "iw_date"] if i > 0 else t0
                                break
                else:
                    first = fw.iloc[0]
                    tf = first.iw_date
                    prev = f[f.wave < first.wave]
                    tprev = prev.iw_date.iloc[-1] if len(prev) else t0
            last = f.iw_date.max()
            if confirm and tf is None and len(fw):
                # frail only at final observation, unconfirmed: censor at the previous observation
                lastfrail = f[f.iw_date == last][fi_var].iloc[0] >= thr
                if lastfrail and pd.isna(r.death_date):
                    prevobs = f[f.iw_date < last]
                    last = prevobs.iw_date.max() if len(prevobs) else t0
        else:
            last = None
        if tf is not None:
            if assign == "mid":
                te = tprev + (tf - tprev) / 2
            elif assign == "start":
                te = tprev + pd.Timedelta(days=1)
            else:
                te = tf
            rows.append((r.pid, (te - t0).days / YR, 1, (tf - t0).days / YR))
        elif pd.notna(r.death_date):
            lastobs = last if last is not None else t0
            gap = (r.death_date - lastobs).days / YR
            if cens_gap_death is not None and gap > cens_gap_death:
                rows.append((r.pid, (lastobs - t0).days / YR, 0, np.nan))
            else:
                rows.append((r.pid, (r.death_date - t0).days / YR, 2, np.nan))
        elif last is not None:
            rows.append((r.pid, (last - t0).days / YR, 0, np.nan))
        else:
            rows.append((r.pid, 0.0, -1, np.nan))       # no follow-up information
    te = pd.DataFrame(rows, columns=["pid", "time", "event", "t_detect"])
    df = base.merge(te, on="pid")
    df = df[df.event >= 0].copy(); flow["with follow-up information"] = len(df)
    df = df[df.time > 0].copy()
    df["ev"] = (df.event == 1).astype(int)
    df["evd"] = (df.event == 2).astype(int)
    df["poor_chew"] = df[expo].isin([4, 5]).astype(int)
    df["age10"] = df.age / 10
    df["fi01"] = df.FI0 * 10
    for k in (2, 3, 4):
        df[f"edu{k}"] = (df.edu == k).astype(int)
    if verbose:
        print(flow)
    return df, flow


def cox(d, covs, ev="ev", expo="poor_chew", entry=None, weights=None, cluster=None, strata=None, robust=False):
    cols = ["time", ev] + ([expo] if expo else []) + covs + [c for c in (entry, weights, cluster) if c] + (strata or [])
    sub = d[list(dict.fromkeys(cols))].dropna()
    cph = CoxPHFitter()
    cph.fit(sub, "time", ev, entry_col=entry, weights_col=weights, cluster_col=cluster, strata=strata,
            robust=robust or bool(weights) or bool(cluster))
    return cph, sub


def hr_row(cph, var="poor_chew"):
    s = cph.summary.loc[var]
    return dict(hr=s["exp(coef)"], lo=s["exp(coef) lower 95%"], hi=s["exp(coef) upper 95%"], p=s["p"])


def fmt(r, nd=2):
    return f"{r['hr']:.{nd}f} ({r['lo']:.{nd}f}-{r['hi']:.{nd}f})"


AJ_SEED = 2026   # lifelines breaks tied event times at random; a fixed seed makes the Aalen-Johansen estimates exactly repeatable.
                 # (The reported one-decimal percentages are the same for any seed and for an estimator without tie-breaking.)


def cif_at(d, k, grp, t, expo="poor_chew"):
    s = d[d[expo] == grp]
    a = AalenJohansenFitter(calculate_variance=False, seed=AJ_SEED).fit(s.time, s.event, event_of_interest=k)
    c = a.cumulative_density_
    return float(c[c.index <= t].iloc[-1, 0]) if (c.index <= t).any() else 0.0
