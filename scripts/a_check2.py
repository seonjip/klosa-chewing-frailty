"""Primary Cox models fitted with a second package (statsmodels); splines for age and the baseline index; chewing x log(time);
stratified Cox model (Table S4)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import cox, hr_row, fmt, CORE
from lifelines import CoxPHFitter
from statsmodels.duration.hazard_regression import PHReg
d = pd.read_pickle(sys.argv[2]); out = {}
def rcs(x, k):
    x = np.asarray(x, float); norm = (k[-1]-k[0])**2; cols=[]
    for j in range(len(k)-2):
        cols.append((np.maximum(x-k[j],0)**3 - np.maximum(x-k[-2],0)**3*(k[-1]-k[j])/(k[-1]-k[-2]) + np.maximum(x-k[-1],0)**3*(k[-2]-k[j])/(k[-1]-k[-2]))/norm)
    return np.column_stack(cols)
def sm_hr(df, covs, expo="poor_chew", ev="ev"):
    X = df[[expo]+covs].astype(float); m = PHReg(df.time, X, status=df[ev], ties="efron").fit()
    ci = np.exp(m.conf_int()[0]); return f"{np.exp(m.params[0]):.2f} ({ci[0]:.2f}-{ci[1]:.2f})"
# cross-engine check of primary models (Efron ties both)
out["engine_check"] = {lab: dict(lifelines=fmt(hr_row(cox(d, cv)[0])), statsmodels=sm_hr(d, cv))
                       for lab, cv in {"M1": [], "M2": ["age10","female"], "M3": CORE}.items()}
ka = np.percentile(d.age,[5,35,65,95]); A = rcs(d.age, ka); d["age_s1"], d["age_s2"] = A[:,0], A[:,1]
kf = np.percentile(d.FI0,[10,50,90]); B = rcs(d.FI0, kf); d["fi_s1"] = B[:,0]*100
out["fi_knots_10_50_90"] = [round(x,4) for x in kf]
r = {}
for lab, cv in {"rcs_age": ["age10","age_s1","age_s2","female","edu2","edu3","edu4","fi01"],
                "rcs_FI": CORE+["fi_s1"],
                "rcs_age_and_FI": ["age10","age_s1","age_s2","female","edu2","edu3","edu4","fi01","fi_s1"]}.items():
    r[lab] = dict(lifelines=fmt(hr_row(cox(d, cv)[0])), statsmodels=sm_hr(d, cv))
out["spline_models"] = r
# chewing x log(time): time-varying via episode split at event-time deciles, covariate value from interval (not person)
qs = np.unique(np.quantile(d.loc[d.ev==1,"time"], np.linspace(0,1,11)[1:-1])); cuts = np.concatenate([[0], qs, [d.time.max()+0.01]])
mids = (cuts[:-1]+cuts[1:])/2
ep=[]
for rr in d[["time","ev","poor_chew"]+CORE].itertuples(index=False):
    for j in range(len(cuts)-1):
        lo, hi = cuts[j], cuts[j+1]
        if rr.time <= lo: break
        ep.append((lo, min(rr.time,hi), int(rr.ev and rr.time<=hi), np.log(mids[j]))+tuple(getattr(rr,c) for c in ["poor_chew"]+CORE))
ep = pd.DataFrame(ep, columns=["start","stop","ev","logt","poor_chew"]+CORE); ep["chew_logt"] = ep.poor_chew*ep.logt
c = CoxPHFitter().fit(ep[["start","stop","ev","poor_chew","chew_logt"]+CORE], "stop","ev", entry_col="start")
s = c.summary.loc["chew_logt"]
out["chewing_x_logtime"] = dict(coef=round(float(s.coef),3), se=round(float(s["se(coef)"]),3), p=round(float(s.p),5),
                                hr_at_2y=round(float(np.exp(c.params_["poor_chew"]+c.params_["chew_logt"]*np.log(2))),2),
                                hr_at_10y=round(float(np.exp(c.params_["poor_chew"]+c.params_["chew_logt"]*np.log(10))),2),
                                hr_at_16y=round(float(np.exp(c.params_["poor_chew"]+c.params_["chew_logt"]*np.log(16))),2))
# stratified Cox for non-proportional confounders
d["ageb"] = pd.cut(d.age,[44,54,64,74,120],labels=False); d["fiq4"] = pd.qcut(d.FI0,4,labels=False,duplicates="drop")
c = CoxPHFitter().fit(d[["time","ev","poor_chew","female","edu2","edu3","edu4","age10","fi01","ageb","fiq4"]],"time","ev",strata=["ageb","fiq4"])
out["stratified_age_band_FI_quartile"] = fmt(hr_row(c))
d["age_lt"] = d.age10*np.log(d.time); 
print(json.dumps(out, indent=1, ensure_ascii=False)); json.dump(out, open(sys.argv[3],"w"), indent=1, ensure_ascii=False)
