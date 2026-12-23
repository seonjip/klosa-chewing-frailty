"""Table 1: characteristics by chewing ability (the remaining rows are written by a_table1_more.py)."""
import sys, json, numpy as np, pandas as pd
d = pd.read_pickle(sys.argv[1]); OUT = sys.argv[2]
g0, g1 = d[d.poor_chew == 0], d[d.poor_chew == 1]
def smd_c(a, b): return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
def smd_b(p, q): return abs(p - q) / np.sqrt((p*(1-p) + q*(1-q)) / 2)
def smd_cat(a, b, cats):
    p = np.array([(a == c).mean() for c in cats]); q = np.array([(b == c).mean() for c in cats])
    pp, qq = p[1:], q[1:]; S = (np.diag(pp) - np.outer(pp, pp) + np.diag(qq) - np.outer(qq, qq)) / 2
    dlt = pp - qq; return float(np.sqrt(dlt @ np.linalg.pinv(S) @ dlt))
from scipy import stats
rows = []
rows.append(["N", len(g0), len(g1), "", ""])
rows.append(["Age, mean (SD), y", f"{g0.age.mean():.1f} ({g0.age.std():.1f})", f"{g1.age.mean():.1f} ({g1.age.std():.1f})",
             f"{stats.ttest_ind(g0.age, g1.age).pvalue:.3g}", f"{smd_c(g0.age, g1.age):.2f}"])
for lab, m0, m1 in [("Aged 45-64 y, No. (%)", g0.age < 65, g1.age < 65), ("Female, No. (%)", g0.female == 1, g1.female == 1),
                    ("Denture wearer, No. (%)", g0.denture0 == 1, g1.denture0 == 1)]:
    p = stats.chi2_contingency(pd.crosstab(pd.concat([m0, m1]), [0]*len(m0)+[1]*len(m1)))[1]
    rows.append([lab, f"{m0.sum()} ({m0.mean()*100:.1f})", f"{m1.sum()} ({m1.mean()*100:.1f})", f"{p:.3g}", f"{smd_b(m0.mean(), m1.mean()):.2f}"])
p = stats.chi2_contingency(pd.crosstab(d.edu, d.poor_chew))[1]
rows.append(["Education", "", "", f"{p:.3g}", f"{smd_cat(g0.edu, g1.edu, [1,2,3,4]):.2f}"])
for k, lab in zip([1, 2, 3, 4], ["  Elementary or less", "  Middle school", "  High school", "  College or higher"]):
    rows.append([lab, f"{(g0.edu==k).sum()} ({(g0.edu==k).mean()*100:.1f})", f"{(g1.edu==k).sum()} ({(g1.edu==k).mean()*100:.1f})", "", ""])
rows.append(["Baseline FI, mean (SD)", f"{g0.FI0.mean():.3f} ({g0.FI0.std():.3f})", f"{g1.FI0.mean():.3f} ({g1.FI0.std():.3f})",
             f"{stats.ttest_ind(g0.FI0, g1.FI0).pvalue:.3g}", f"{smd_c(g0.FI0, g1.FI0):.2f}"])
rows.append(["Baseline FI, median (IQR)", f"{g0.FI0.median():.3f} ({g0.FI0.quantile(.25):.3f}-{g0.FI0.quantile(.75):.3f})",
             f"{g1.FI0.median():.3f} ({g1.FI0.quantile(.25):.3f}-{g1.FI0.quantile(.75):.3f})", "", ""])
m0, m1 = g0.FI0 > 0.10, g1.FI0 > 0.10
rows.append(["Prefrail (FI >0.10 to <0.25), No. (%)", f"{m0.sum()} ({m0.mean()*100:.1f})", f"{m1.sum()} ({m1.mean()*100:.1f})", "", f"{smd_b(m0.mean(), m1.mean()):.2f}"])
for lab, col in [("Follow-up, median (IQR), y", "time")]:
    rows.append([lab, f"{g0[col].median():.1f} ({g0[col].quantile(.25):.1f}-{g0[col].quantile(.75):.1f})",
                 f"{g1[col].median():.1f} ({g1[col].quantile(.25):.1f}-{g1[col].quantile(.75):.1f})", "", ""])
for lab, col in [("Incident frailty, No. (%)", "ev"), ("Death before frailty, No. (%)", "evd")]:
    rows.append([lab, f"{g0[col].sum()} ({g0[col].mean()*100:.1f})", f"{g1[col].sum()} ({g1[col].mean()*100:.1f})", "", ""])
rows.append(["Frailty incidence per 1000 PY", f"{g0.ev.sum()/g0.time.sum()*1000:.1f}", f"{g1.ev.sum()/g1.time.sum()*1000:.1f}", "", ""])
t = pd.DataFrame(rows, columns=["Characteristic", "Good-to-fair", "Chewing difficulty", "P", "SMD"])
t.to_csv(OUT, index=False); print(t.to_string(index=False))
