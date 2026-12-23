"""Rows of Table 1 not written by a_table1.py (income, marital status, smoking, alcohol use, body mass index, exercise, dental visits,
weight loss, loss to follow-up, missing values) and the percentages of missing values quoted in Table S2.
P values: t test (means), Mann-Whitney U test (income), chi-square tests (categories). SMD: standardized mean difference;
multivariate standardized difference for variables with more than two categories.
Usage: python3 a_table1_more.py LIB_DIR DATA.pkl COHORT.pkl STR01.sav OUT.json"""
import sys, json, numpy as np, pandas as pd, pyreadstat
from scipy import stats
sys.path.insert(0, sys.argv[1])
from lib import load
data = load(sys.argv[2]); d = pd.read_pickle(sys.argv[3]); STR01 = sys.argv[4]; OUT = sys.argv[5]
DISEASE = ["C015", "C022", "C027", "C037", "C042", "C052"]; OTHER = ["C063"]
names = ["pid", "w01C330", "w01C106"] + ["w01" + c for c in DISEASE + OTHER]
raw, _ = pyreadstat.read_sav(STR01, usecols=names)
d = d.merge(raw[["pid", "w01C330", "w01C106"]], on="pid", how="left")
d["dental_visit"] = (d.w01C330 > 0).astype(float).where(d.w01C330 >= 0)
d["weight_loss"] = d.w01C106.map({2: 1.0, 1: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})
d["lost"] = ((d.event == 0) & (d.pid.map(data["long"].groupby("pid").wave.max()) < 10)).astype(float)
g0, g1 = d[d.poor_chew == 0], d[d.poor_chew == 1]
KEYS = ("good_to_fair", "chewing_difficulty")


def smd_mean(a, b):
    return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


def smd_cat(a, b, cats):
    p = np.array([(a == c).mean() for c in cats])[1:]; q = np.array([(b == c).mean() for c in cats])[1:]
    V = (np.diag(p) - np.outer(p, p) + np.diag(q) - np.outer(q, q)) / 2
    return float(np.sqrt((p - q) @ np.linalg.pinv(V) @ (p - q)))


def chi_p(col):
    x = d[d[col].notna()]
    return float(stats.chi2_contingency(pd.crosstab(x[col], x.poor_chew))[1])


rows, miss = {}, {}
a, b = g0.hhinc.dropna(), g1.hhinc.dropna()
rows["income_10000_krw"] = dict({k: dict(median=float(s.median()), q1=float(s.quantile(.25)), q3=float(s.quantile(.75))) for k, s in zip(KEYS, (a, b))},
                                p=float(stats.mannwhitneyu(a, b).pvalue), smd=round(float(smd_mean(a, b)), 4))
a, b = g0.bmi.dropna(), g1.bmi.dropna()
rows["body_mass_index"] = dict({k: dict(mean=round(float(s.mean()), 3), sd=round(float(s.std()), 3)) for k, s in zip(KEYS, (a, b))},
                               p=float(stats.ttest_ind(a, b).pvalue), smd=round(float(smd_mean(a, b)), 4))
for lab, col, cats in [("smoking", "smoke", {0: "never", 1: "former", 2: "current"}), ("alcohol_use", "alc", {0: "never", 1: "former", 2: "current"}),
                       ("married", "married", {0: "no", 1: "yes"}), ("regular_exercise", "exercise", {0: "no", 1: "yes"}),
                       ("dental_visit_past_year", "dental_visit", {0: "no", 1: "yes"}), ("weight_loss_5kg_past_year", "weight_loss", {0: "no", 1: "yes"}),
                       ("lost_to_follow_up", "lost", {0: "no", 1: "yes"})]:
    r = {}
    for k, s in zip(KEYS, (g0[col], g1[col])):          # percentages of all participants in the group, as in Table 1
        r[k] = {n: dict(n=int((s == c).sum()), pct=round(100 * float((s == c).mean()), 3)) for c, n in cats.items() if n != "no"}
    r["p"] = chi_p(col); r["smd"] = round(smd_cat(g0[col].dropna(), g1[col].dropna(), list(cats)), 4)
    rows[lab] = r
for lab, col in [("income", "hhinc"), ("smoking", "smoke"), ("alcohol_use", "alc"), ("married", "married"), ("body_mass_index", "bmi"),
                 ("regular_exercise", "exercise"), ("dental_visit", "dental_visit"), ("weight_loss", "weight_loss")]:
    miss[lab] = {k: int(s.isna().sum()) for k, s in zip(KEYS, (g0[col], g1[col]))}
base = raw[raw.pid.isin(data["base"].pid)]
pct = lambda c: round(100 * float((~(base["w01" + c] >= 0)).mean()), 2)
out = dict(table1=rows, missing=miss, table_s2_missing_pct={c: pct(c) for c in DISEASE + OTHER}, n_original_panel=int(len(base)))
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
