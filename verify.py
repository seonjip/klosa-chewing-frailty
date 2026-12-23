"""Compare a pipeline run with the values reported in the manuscript (reference/ holds the result files
from which the manuscript and Additional file 1 were written).

    python3 verify.py OUT_DIR/work reference

Part 1 lists the headline numbers with their manuscript location. Part 2 compares every result file in full:
numbers within a relative tolerance of 1e-6, text exactly; run-time fields ("seconds") are ignored.
Exit status is 0 only when every reference file is reproduced."""
import sys, os, json, csv, math

NEW, REF = sys.argv[1], sys.argv[2]
TOL = 1e-6
IGNORE = {"seconds"}

KEY = [  # (manuscript location, quantity, file, path)
    ("Results; Figure 1", "Analytic cohort, N", "a0.json", "cohort/N"),
    ("Results; Figure 1", "Incident frailty events", "a0.json", "cohort/incident_frailty"),
    ("Results; Figure 1", "Deaths before frailty", "a0.json", "cohort/death_before_frailty"),
    ("Results", "Person-years", "a0.json", "cohort/person_years"),
    ("Results", "Median follow-up, years", "a0.json", "cohort/median_fu"),
    ("Results; Table 1", "Chewing difficulty, %", "a0.json", "cohort/pct_chew"),
    ("Table 1", "Incidence per 1,000 PY, good-to-fair", "a0.json", "rate_0"),
    ("Table 1", "Incidence per 1,000 PY, chewing difficulty", "a0.json", "rate_1"),
    ("Table 2", "Model 1, cause-specific HR", "a0.json", "models/M1/txt"),
    ("Table 2", "Model 2, cause-specific HR", "a0.json", "models/M2/txt"),
    ("Abstract; Table 2", "Model 3 (primary), cause-specific HR", "a0.json", "models/M3/txt"),
    ("Table 2", "Death before frailty, Model 3 HR", "a0.json", "models/death_M3/txt"),
    ("Abstract; Table 2", "Fine-Gray SHR, Model 3 (1,000 bootstrap)", "a_boot_fg.json", "wald_ci"),
    ("Table 2", "Design-weighted Model 3 (Rao-Wu)", "a_weighted2.json", "M3"),
    ("Abstract; Table 3", "Standardized risk difference at 16 y, pp", "a_boot_gc.json", "16y/rd"),
    ("Table 3", "Standardized risk ratio at 16 y", "a_boot_gc.json", "16y/rr"),
    ("Table 3", "Standardized CIF at 16 y, good-to-fair, %", "a_gcomp.json", "16y/cif_good_fair"),
    ("Table 3", "Standardized CIF at 16 y, chewing difficulty, %", "a_gcomp.json", "16y/cif_chewing_difficulty"),
    ("Table 4", "Per-point HR (trend)", "a0.json", "trend/txt"),
    ("Table 4", "Score 5 vs 1 HR", "a0.json", "dose/ch5"),
    ("Abstract; Table S10", "C-index difference", "a_pred.json", "C/difference"),
    ("Table S4", "34-item index HR", "a_fi34.json", "fi34/hr"),
    ("Table S4", "Index without C202/C204, HR", "a_extra2.json", "fi_without_C202_C204/hr"),
    ("Table S11", "Time-updated chewing HR", "a_tv.json", "time_updated_chewing/hr"),
    ("Discussion; Table S11", "E-value, point estimate", "a_tv.json", "e_value/e_point"),
    ("Discussion; Table S11", "E-value, lower limit", "a_tv.json", "e_value/e_lower_ci"),
    ("Table S6", "Excluded participants without follow-up, n", "a_excl.json", "n"),
    ("Supplementary Methods", "Still under observation at 15 y, n", "a_timing.json", "at_risk_15y"),
    ("Results; Table S12", "Deaths with a missing year excluded, HR", "a_dates_index.json", "death_date_sensitivity/year_imputed_excluded/hr"),
    ("Results; Table S4", "Deaths with any imputed component excluded, HR", "a_dates_index.json", "death_date_sensitivity/any_imputed_excluded/hr"),
    ("Results; Table S4", "Any imputed or corrected date excluded, HR", "a_dates_proxy.json", "death_dates_corrected/excluded/hr"),
    ("Results; Table S4", "Proxy answers excluded, HR", "a_dates_proxy.json", "proxy_health_section/excluded/hr"),
    ("Results; Table S4", "Without the baseline index, HR", "a_dates_index.json", "model_age_sex_education"),
    ("Results; Table S4", "Censored before first missed wave, HR", "a_dates_index.json", "censored_before_first_missed_wave/hr"),
    ("Results; Table S8", "Four index bands, P for heterogeneity", "a_dates_index.json", "fi_bands/heterogeneity_separate_fits/p"),
    ("Results; Table S10", "Brier score at 10 y, without chewing", "a_calib.json", "10y/brier/without_chewing"),
    ("Results; Table S10", "Brier score at 10 y, with chewing", "a_calib.json", "10y/brier/with_chewing"),
    ("Results; Table S15", "Three-state model, not frail to frail, HR", "msm_hr.csv", "row:MA,State 1 - State 2/hr"),
    ("Results; Table S15", "Three-state model, not frail to death, HR", "msm_hr.csv", "row:MA,State 1 - State 3/hr"),
    ("Results; Table S15", "Frail at the time of death, all, %", "msm_decomp.csv", "row:MA,observed,all/percent"),
    ("Results; Table S15", "Frail at the time of death, difficulty, %", "msm_decomp.csv", "row:MA,observed,chewing difficulty/percent"),
]


def get(obj, path):
    if path.startswith("row:"):                         # CSV: row given by its first fields, then the column name
        key, col = path[4:].rsplit("/", 1); key = key.split(",")
        line = next(x for x in obj[1:] if x[:len(key)] == key)
        return round(float(line[obj[0].index(col)]), 4)
    for k in path.split("/"):
        obj = obj[k]
    return obj


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def same(a, b):
    na, nb = num(a), num(b)
    if na is not None and nb is not None and not isinstance(a, bool):
        if math.isnan(na) and math.isnan(nb):
            return True
        return abs(na - nb) <= TOL * max(1.0, abs(nb))
    return a == b


def diff(a, b, path, out):
    if isinstance(b, dict) and isinstance(a, dict):
        for k in b:
            if k in IGNORE:
                continue
            if k not in a:
                out.append(f"{path}/{k}: missing in new run")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
        for k in a:
            if k not in b and k not in IGNORE:
                out.append(f"{path}/{k}: not in reference")
    elif isinstance(b, list) and isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif not same(a, b):
        out.append(f"{path}: new {a!r} vs reference {b!r}")


def load(fn):
    if fn.endswith(".json"):
        return json.load(open(fn))
    return [row for row in csv.reader(open(fn, newline=""))]


print("Part 1. Headline numbers")
print(f"{'Location':<24}{'Quantity':<50}{'Reference':<22}{'New run':<22}")
key_ok = True
for loc, lab, fn, path in KEY:
    ref = get(load(os.path.join(REF, fn)), path)
    p = os.path.join(NEW, fn)
    new = get(load(p), path) if os.path.exists(p) else "(not run)"
    ok = same(new, ref)
    key_ok &= ok
    print(f"{loc:<24}{lab:<50}{str(ref):<22}{str(new):<22}{'' if ok else '  <-- differs'}")

print("\nPart 2. Full comparison of result files")
all_ok = True
for fn in sorted(os.listdir(REF)):
    p = os.path.join(NEW, fn)
    if not os.path.exists(p):
        print(f"  MISSING   {fn}"); all_ok = False; continue
    out = []
    diff(load(p), load(os.path.join(REF, fn)), "", out)
    if out:
        all_ok = False
        print(f"  DIFFERS   {fn} ({len(out)} values)")
        for line in out[:15]:
            print("            " + line)
    else:
        print(f"  identical {fn}")
print("\nAll reference results reproduced." if all_ok and key_ok else "\nSome results were not reproduced (see above).")
sys.exit(0 if all_ok and key_ok else 1)
