"""1,000 bootstrap replicates for the Fine-Gray model (second implementation in a_fg.py; Table 2) or the standardized
cumulative incidence (a_gcomp.py; Table 3). These are the reported confidence intervals."""
import sys, ast, json, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from lib import CORE
from lifelines import CoxPHFitter, KaplanMeierFitter
which, d, OUT = sys.argv[2], pd.read_pickle(sys.argv[3]), sys.argv[4]
B = 1000
src = open(f"{sys.argv[1]}/a_fg.py" if which == "fg" else f"{sys.argv[1]}/a_gcomp.py").read()
ns = dict(np=np, pd=pd, CoxPHFitter=CoxPHFitter, KaplanMeierFitter=KaplanMeierFitter, CORE=CORE,
          COV=["poor_chew"] + CORE, HOR=[5, 10, 16])
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef):
        exec(compile(ast.Module([node], []), "f", "exec"), ns)
rng = np.random.default_rng(20261105); t0 = time.time(); out = {}
if which == "fg":
    COV = ns["COV"]; T = d.time.values; E = d.event.values; Z = d[COV].astype(float).values
    b2, V2 = ns["fg_newton"](T, E, Z)
    boots = []
    for bi in range(B):
        idx = rng.integers(0, len(d), len(d))
        bb, _ = ns["fg_newton"](T[idx], E[idx], Z[idx], iters=4, beta0=b2); boots.append(bb[0])
        if bi % 50 == 0: print("fg boot", bi, round(time.time() - t0), flush=True)
    se = np.std(boots, ddof=1); lo, hi = np.percentile(boots, [2.5, 97.5])
    out = dict(coef=round(float(b2[0]), 5), reps=B, bootstrap_se=round(float(se), 4),
               wald_ci=f"{np.exp(b2[0]):.2f} ({np.exp(b2[0]-1.96*se):.2f}-{np.exp(b2[0]+1.96*se):.2f})",
               percentile_ci=f"{np.exp(lo):.2f}-{np.exp(hi):.2f}",
               wald_ci_3dp=f"{np.exp(b2[0]):.3f} ({np.exp(b2[0]-1.96*se):.3f}-{np.exp(b2[0]+1.96*se):.3f})")
else:
    est = ns["std_cif"](d); bt = {h: [] for h in ns["HOR"]}; br = {h: [] for h in ns["HOR"]}
    for i in range(B):
        r = ns["std_cif"](d.iloc[rng.integers(0, len(d), len(d))])
        for h in ns["HOR"]: bt[h].append(r[1][h] - r[0][h]); br[h].append(r[1][h] / r[0][h])
        if i % 50 == 0: print("gc boot", i, round(time.time() - t0), flush=True)
    for h in ns["HOR"]:
        rd = est[1][h] - est[0][h]; lo, hi = np.percentile(bt[h], [2.5, 97.5]); rlo, rhi = np.percentile(br[h], [2.5, 97.5])
        out[f"{h}y"] = dict(rd=f"{rd*100:.1f} ({lo*100:.1f} to {hi*100:.1f})", rd_3=f"{rd*100:.2f} ({lo*100:.2f} to {hi*100:.2f})",
                            rr=f"{est[1][h]/est[0][h]:.2f} ({rlo:.2f}-{rhi:.2f})")
    out["reps"] = B
out["seconds"] = round(time.time() - t0)
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
