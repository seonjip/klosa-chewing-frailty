"""Figures: Fig 1 flow, Fig 2 CIF (crude AJ frailty, death; standardized frailty), Fig 3 forest. One font family and size.
Figure 1 also shows the exclusion for a missing chewing response (none) and, in each outcome box, the deaths before
frailty with a partly imputed date and the participants who missed a wave and were interviewed later (from a_dates_index.json)."""
import sys, json, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from lifelines import AalenJohansenFitter
W = "work"; F = "fig"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.8,
                     "text.hinting": "no_hinting"})   # fixed, because the default differs between matplotlib builds
J = lambda f: json.load(open(f"{W}/{f}"))
a0, a1, s, fg, gc, wt, ex = J("a0.json"), J("a1.json"), J("a_sens.json"), J("a_fg.json"), J("a_gcomp.json"), J("a_weighted.json"), J("a_extra.json")
d = pd.read_pickle(f"{W}/cohort.pkl")
import os
# long resampling steps (skipped in fast mode): Rao-Wu on the counting-process data and the 1,000-replicate Fine-Gray bootstrap (Table 2)
wt2 = J("a_weighted2.json") if os.path.exists(f"{W}/a_weighted2.json") else None
bfg = J("a_boot_fg.json") if os.path.exists(f"{W}/a_boot_fg.json") else None
DPI = 600
AJ_SEED = 2026   # same fixed seed as in lib.py for the random tie-breaking of the Aalen-Johansen estimator
from PIL import Image
def save_tiff(fig, path, **kw):
    """600-dpi LZW TIFF in RGB: matplotlib writes an alpha channel, which is dropped (the figures have no transparency)."""
    fig.savefig(path, dpi=DPI, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    with Image.open(path) as im: rgb = im.convert("RGB")
    rgb.save(path, compression="tiff_lzw", dpi=(DPI, DPI))
C0, C1 = "#3b6fb6", "#c0392b"

# ---------------- Figure 1: flow ----------------
fl, fs = a0["flow"], a1["final_status"]
r2 = J("a_dates_index.json"); GK = {0: "good_to_fair", 1: "chewing_difficulty"}
dbf = r2["death_dates_by_exposure"]["deaths_before_frailty"]
IMP = {g: sum(dbf[k][GK[g]] for k in ("day_imputed", "month_and_day_imputed", "year_imputed")) for g in (0, 1)}
RET = {g: r2["frailty_after_missed_wave"]["returned_after_missed_wave_by_group"][GK[g]] for g in (0, 1)}
fig, ax = plt.subplots(figsize=(7.4, 7.4 * 1.07)); ax.set_xlim(0, 110); ax.set_ylim(-7, 100); ax.axis("off")
def box(x, y, w, h, txt, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="white", ec="black", lw=0.8))
    ax.text(x + (w / 2 if align == "center" else 1.5), y + h / 2, txt, ha=align, va="center", linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=9, shrinkA=0, shrinkB=0))
CX, BW, SX, SW = 38, 48, 70, 39
box(CX - BW / 2, 90, BW, 8, f"KLoSA original panel, wave 1 (2006)\nn = {fl['original sample']:,}")
box(SX, 79.5, SW, 7, f"Excluded: frailty index \u22650.25\nat baseline (n = {fl['original sample']-fl['not frail at baseline']:,})", "left")
box(CX - BW / 2, 72, BW, 7, f"Not frail at baseline\nn = {fl['not frail at baseline']:,}")
box(SX, 61, SW, 9, f"Excluded: chewing response\nmissing (n = {fl['not frail at baseline']-fl['non-missing chewing ability']:,}); education\nmissing (n = {fl['non-missing chewing ability']-fl['non-missing core covariates']:,})", "left")
box(CX - BW / 2, 54, BW, 7, f"Exposure and core covariates complete\nn = {fl['non-missing core covariates']:,}")
box(SX, 42.5, SW, 9, f"Excluded: no follow-up interview\nand no death record\n(n = {fl['non-missing core covariates']-fl['with follow-up information']:,})", "left")
box(CX - BW / 2, 35, BW, 7, f"Analytic cohort\nn = {fl['with follow-up information']:,}")
arrow(CX, 90, CX, 79); arrow(CX, 72, CX, 61); arrow(CX, 54, CX, 42)
for yy in [83, 65.5, 47]:
    arrow(CX, yy, SX, yy)
n0, n1 = (d.poor_chew == 0).sum(), (d.poor_chew == 1).sum()
box(3, 19, 46, 8, f"Good-to-fair chewing ability\n(scores 1\u20133), n = {n0:,}")
box(58, 19, 46, 8, f"Chewing difficulty\n(scores 4\u20135), n = {n1:,}")
ax.plot([CX, CX], [35, 31], color="black", lw=0.8); ax.plot([26, 81], [31, 31], color="black", lw=0.8)
arrow(26, 31, 26, 27); arrow(81, 31, 81, 27)
def outc(x, g):
    f = fs[str(g)]; n = sum(f.values())
    t = (f"Incident frailty: {f['frailty']:,} ({f['frailty']/n*100:.1f}%)\nDeath before frailty: {f['death']:,} ({f['death']/n*100:.1f}%)\n"
         f"Lost to follow-up: {f['lost']:,} ({f['lost']/n*100:.1f}%)\nFollowed to wave 10 without frailty:\n    {f['complete']:,} ({f['complete']/n*100:.1f}%)")
    t = t.replace(f"({f['death']/n*100:.1f}%)\n", f"({f['death']/n*100:.1f}%)\n    date of death partly imputed: {IMP[g]:,}\n", 1) + f"\nMissed a wave, interviewed later: {RET[g]:,}"
    box(x, -6, 46, 22, t, "left")
outc(3, 0); outc(58, 1); arrow(26, 19, 26, 16); arrow(81, 19, 81, 16)
save_tiff(fig, f"{F}/Figure1_flow.tiff", bbox_inches="tight"); fig.savefig(f"{F}/Figure1_flow.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 2: cumulative incidence ----------------
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for k, (ev, ttl) in enumerate([(1, "A  Incident frailty (crude)"), (2, "B  Death before frailty (crude)")]):
    a = axs[k]
    for g, col, lab in [(0, C0, "Good-to-fair"), (1, C1, "Chewing difficulty")]:
        sub = d[d.poor_chew == g]
        aj = AalenJohansenFitter(calculate_variance=True, seed=AJ_SEED).fit(sub.time, sub.event, event_of_interest=ev)
        cif = aj.cumulative_density_.iloc[:, 0]; ci = aj.confidence_interval_cumulative_density_
        a.step(cif.index, cif.values * 100, where="post", color=col, lw=1.1, label=lab)
        a.fill_between(ci.index, ci.iloc[:, 0] * 100, ci.iloc[:, 1] * 100, step="post", color=col, alpha=0.15, lw=0)
    a.set_title(ttl, loc="left"); a.set_xlabel("Years since baseline"); a.set_xlim(0, 18); a.set_xticks(range(0, 19, 3))
    a.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Cumulative incidence (%)"); axs[0].legend(frameon=False, loc="upper left")
cv = pd.read_csv(f"{W}/a_gcomp_curve.csv"); cv = cv[cv.t <= 16.5]
a = axs[2]
a.step(cv.t, cv.cif_good_fair * 100, where="post", color=C0, lw=1.1); a.step(cv.t, cv.cif_difficulty * 100, where="post", color=C1, lw=1.1)
a.set_title("C  Incident frailty (standardized)", loc="left"); a.set_xlabel("Years since baseline"); a.set_xlim(0, 18); a.set_xticks(range(0, 19, 3))
a.spines[["top", "right"]].set_visible(False); a.set_ylim(0, 40)
fig.tight_layout(); save_tiff(fig, f"{F}/Figure2_CIF.tiff"); fig.savefig(f"{F}/Figure2_CIF.png", dpi=150); plt.close(fig)

# ---------------- Figure 3: forest ----------------
P = lambda t: [float(v) for v in re.findall(r"\d+\.\d+", t)[:3]]
os_, den, sg, it = s["outcome_sensitivity"], s["denture"], s["subgroups"], s["interaction"]
H = json.load(open(f"{W}/a_hetero.json")); E2 = J("a_extra2.json"); PE = J("a_timing.json")
pfmt = lambda p: f"{p:.3f}".lstrip("0") if p < 0.1 else f"{p:.2f}".lstrip("0")
rows = [("Primary analysis", None),
        ("Cause-specific Cox model, Model 3", a0["models"]["M3"]["txt"]),
        ("Alternative models", None),
        ("Fine–Gray subdistribution hazard", bfg["wald_ci"] if bfg else fg["impl2_newton_numpy"]["shr"]),
        ("Model 4 (extended covariates), multiple imputation", s["model4_MI"]["hr"]),
        ("Model 4, complete cases", s["model4_complete_case"]["hr"]),
        ("Attrition and survey design", None),
        ("Inverse-probability-of-censoring weights", a1["hr_ipcw"]),
        ("Survey weights, strata and clusters", wt2["M3"] if wt2 else wt["M3_weighted_raowu"]),
        ("Event timing", None),
        ("Onset at interval midpoint", os_["onset_midpoint"]["hr"]),
        ("Onset at interval start", os_["onset_start"]["hr"]),
        ("Discrete-time model by wave", s["discrete_time_cloglog"]["hr"]),
        ("Frailty re-observed or death before reassessment", os_["confirmed_two_waves"]["hr"]),
        ("Frailty re-observed at next assessment", PE["strict_next_assessment_only"]["hr"]),
        ("2.5-year landmark analysis", os_["landmark_2.5y"]["hr"]),
        ("4.5-year landmark analysis", os_["landmark_4.5y"]["hr"]),
        ("Follow-up truncated at 10 years", os_["truncate_10y"]["hr"]),
        ("Confounder modeling", None),
        ("Attained age as time scale", s["age_modelling"]["attained_age_timescale"]),
        ("Splines for age and baseline FI", J("a_check2.json")["spline_models"]["rcs_age_and_FI"]["statsmodels"]),
        ("Plus dental visit and weight loss", ex["M3_plus_both"]["hr"]),
        ("Outcome definition", None),
        ("Frailty threshold 0.20", os_["threshold_0.20"]["hr"]),
        ("Frailty threshold 0.30", os_["threshold_0.30"]["hr"]),
        ("25-item index", os_["backbone_25item"]["hr"]),
        ("34-item index", J("a_fi34.json")["fi34"]["hr"]),
        ("Index without eating and tooth-brushing items", E2["fi_without_C202_C204"]["hr"]),
        ("Baseline FI 0.20–0.25 excluded", os_["exclude_baseline_FI_0.20_0.25"]["hr"]),
        ("Exposure measurement", None),
        ("Standard item for all participants", den["uniform_item_C087_all"]["hr"]),
        ("Denture wearers excluded", den["excluding_denture_wearers"]["hr"]),
        (f"Denture wearers only (P-het = {pfmt(H['denture']['p'])})", den["denture_wearers_only"]["hr"]),
        ("Subgroups", None),
        ("Age 45–64 y", sg["age 45-64"]["hr"]),
        (f"Age ≥65 y (P-het = {pfmt(H['age>=65']['p'])})", sg["age >=65"]["hr"]),
        ("Men", sg["men"]["hr"]),
        (f"Women (P-het = {pfmt(H['female']['p'])})", sg["women"]["hr"]),
        ("Baseline FI ≤0.10", sg["robust FI<=0.10"]["hr"]),
        (f"Baseline FI >0.10 (P-het = {pfmt(H['FI<=0.10']['p'])})", sg["prefrail FI 0.10-0.25"]["hr"])]
n = len(rows); fig, ax = plt.subplots(figsize=(7.2, 0.215 * n + 0.6))
CAP = 0.17   # half-height of the confidence-interval caps, in row units
y = n
for lab, txt in rows:
    y -= 1
    if txt is None:
        ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold"); continue
    hr, lo, hi = P(txt)
    ax.plot([lo, hi], [y, y], color="black", lw=0.8); ax.plot(hr, y, "s", color="black", ms=3.6)
    for xc in (lo, hi):   # caps at both ends of the confidence interval
        ax.plot([xc, xc], [y - CAP, y + CAP], color="black", lw=0.8, solid_capstyle="butt")
    ax.text(-0.02, y, "   " + lab, transform=ax.get_yaxis_transform(), ha="right", va="center")
    ax.text(1.02, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})", transform=ax.get_yaxis_transform(), ha="left", va="center")
ax.axvline(1, color="grey", lw=0.6, ls="--"); ax.set_xscale("log"); ax.set_xlim(0.7, 1.8)
ax.set_xticks([0.7, 0.8, 1.0, 1.25, 1.5, 1.8]); ax.set_xticklabels(["0.7", "0.8", "1.0", "1.25", "1.5", "1.8"])
ax.minorticks_off(); ax.set_ylim(-0.7, n - 0.3); ax.set_yticks([]); ax.spines[["top", "right", "left"]].set_visible(False)
ax.set_xlabel("Hazard ratio (95% CI), chewing difficulty vs good-to-fair ability")
ax.text(1.02, n - 0.2, "HR (95% CI)", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontweight="bold")
fig.subplots_adjust(left=0.42, right=0.80, top=0.98, bottom=0.07)
save_tiff(fig, f"{F}/Figure3_forest.tiff"); fig.savefig(f"{F}/Figure3_forest.png", dpi=150); plt.close(fig)
print("ok")
