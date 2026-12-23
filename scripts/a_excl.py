"""Table S6: participants excluded for lack of follow-up information, compared with the analytic cohort."""
import sys, json, numpy as np, pandas as pd, pickle
from decimal import Decimal, ROUND_HALF_UP
from scipy import stats
data = pickle.load(open(sys.argv[1], "rb")); d = pd.read_pickle(sys.argv[2])
b = data["base"].copy(); b = b[(b.fi0 < 0.25) & b.chew0.notna() & b.age.notna() & b.edu.notna()]
s = b[~b.pid.isin(d.pid)]; inc = b[b.pid.isin(d.pid)]
urb = lambda x: (data['base'].set_index('pid').stratum.reindex(x.pid).str.split('_').str[1] == '1')
o = dict(n=len(s), age=f"{s.age.mean():.1f} ({s.age.std():.1f})", female=str((Decimal(int(s.female.sum()) * 100) / Decimal(len(s))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)),
         edu_elem=f"{(s.edu==1).mean()*100:.1f}", chew=f"{s.chew0.isin([4,5]).mean()*100:.1f}",
         fi0=f"{s.fi0.mean():.3f} ({s.fi0.std():.3f})", urban=f"{urb(s).mean()*100:.1f}",
         urban_included=f"{urb(inc).mean()*100:.1f}")
o["p_age"] = stats.ttest_ind(s.age, inc.age).pvalue; o["p_fi"] = stats.ttest_ind(s.fi0, inc.fi0).pvalue
o["p_chew"] = stats.chi2_contingency(pd.crosstab(b.chew0.isin([4,5]), b.pid.isin(d.pid)))[1]
o["p_urban"] = stats.chi2_contingency(pd.crosstab(urb(b).values, b.pid.isin(d.pid).values))[1]
o["chew_included"] = f"{inc.chew0.isin([4,5]).mean()*100:.1f}"
# age-adjusted: chewing difficulty by exclusion, logistic adjusted for age
import statsmodels.api as sm
y = (~b.pid.isin(d.pid)).astype(float); X = sm.add_constant(pd.DataFrame({"chew": b.chew0.isin([4,5]).astype(float), "age10": b.age/10, "female": b.female, "fi01": b.fi0*10}))
g = sm.Logit(y, X).fit(disp=0); o["or_excl_chew_adj"] = f"{np.exp(g.params.chew):.2f} ({np.exp(g.conf_int().loc['chew',0]):.2f}-{np.exp(g.conf_int().loc['chew',1]):.2f}), p={g.pvalues.chew:.3f}"
json.dump(o, open(sys.argv[3], "w"), indent=1, default=float); print(json.dumps(o, indent=1, default=float))
