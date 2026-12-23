# Chewing difficulty and incident frailty in the Korean Longitudinal Study of Aging

Analysis code for the article "Reappraising the magnitude of the association between chewing difficulty and incident frailty: a competing-risks cohort study with up to 18 years of follow-up" (Seon-Jip Kim, Jung-Ah Lee, Hyun-Jae Cho).

The code starts from the raw KLoSA files and produces the results reported in the text, Tables 1-4, Figures 1-3 and Additional file 1 (Tables S1-S15, Figure S1).

**No individual-level data are included.** KLoSA files are distributed by the Korea Employment Information Service (https://survey.keis.or.kr) to registered users and may not be redistributed. The same applies to the intermediate files that the code writes to `work/` (`data.pkl`, `cohort.pkl`, `a1_cp.pkl`, `fg_export.csv`, `msm_long.csv`, `msm_fits.rds`). `.gitignore` excludes them.

## Contents

| Path | Content |
|---|---|
| `run_all.sh` | runs every step in order and then the comparison with the reported results |
| `scripts/` | analysis scripts; `lib.py` holds the cohort construction, the rules for dates of death and the model helpers |
| `reference/` | aggregate result files from which the values in the article were taken |
| `verify.py` | compares a new run with `reference/` |
| `requirements.txt` | Python package versions |

## Data files needed

Place these SPSS files, with the names used by the data provider, in one folder:

- `Lt01_20260413.sav` to `Lt10_20260413.sav` (longitudinal files: interview dates, cumulative diagnoses, baseline covariates, design variables)
- `str01_20260413.sav` to `str07_20260413.sav`, `str08_20260827.sav`, `str09_20260413.sav`, `str10_20260413.sav` (items of each wave; the wave 8 file is the version with 27 August 2026 in its name)
- `w02_exit.sav` to `w09_exit.sav` and `w10_exit_20260227.sav` (dates of death)

## Software

Python 3.13.18 with the packages in `requirements.txt`; R 4.5.3 with cmprsk 2.2-12 and msm 1.8.2. The figures use the font Liberation Sans.

```bash
pip install -r requirements.txt
bash run_all.sh /path/to/klosa_files /path/to/new_output_folder         # all steps
bash run_all.sh /path/to/klosa_files /path/to/new_output_folder fast    # without the steps marked [long] in run_all.sh
```

The output folder receives `work/` (results), `fig/` (figures) and `logs/` (one log per step). In `fast` mode, the comparison reports the result files of the skipped steps as missing. The complete run of 22 December 2026, from the raw files to an empty output folder in a newly installed Python environment, took less than 2 hours on one core and reproduced every file in `reference/`.

## Steps and where the results appear

| Step | Script | Result file | Reported in |
|---|---|---|---|
| 01 | `build_data.py` | `data.pkl` | frailty index and its variants, chewing items, covariates, dates of death |
| 02 | `a0_main.py` | `a0.json`, `cohort.pkl` | Figure 1; Table 2 (Models 1-3, death before frailty); Table 4 |
| 03, 03b | `a_table1.py`, `a_table1_more.py` | `table1.csv`, `a_table1_more.json` | Table 1; percentages in Table S2 |
| 04 | `table_s1.py` | `table_s1_prevalence.csv` | Table S1, prevalence |
| 05 | `a_flowtable.py` | `flow_by_wave.csv` | Table S5 |
| 06 | `a1_attrition.py` | `a1.json` | Table S6; censoring weights; loss to follow-up as a third competing event |
| 07 | `a_excl.py` | `a_excl.json` | Table S6, participants without follow-up information |
| 07b | `a_desc.py` | `a_desc.json` | follow-up time, events by chewing score (Table 4), handling of dates of death, interview periods |
| 08-10 | `a_fg.py`, `fg_export.py`, `fg_cmprsk.R` | `a_fg.json`, `fg_cmprsk.csv` | Fine-Gray model: two implementations and the check with cmprsk |
| 11 | `a_fg_check.py` | `a_fg_check.json` | Table S7, subdistribution hazard ratio by period |
| 12 | `a_gcomp.py` | `a_gcomp.json`, `a_gcomp_curve.csv` | Table 3, standardized cumulative incidence; Figure 2C |
| 13 | `a_sens.py` | `a_sens.json` | Table 2 (Model 4); Table S3 (missing values); most of Table S4; Tables S7-S9 |
| 14 | `a_check2.py` | `a_check2.json` | Table S4, splines and stratified model |
| 15 | `a_extra.py` | `a_extra.json` | Table S4, dental visits and weight loss; Table S11, linear mixed model |
| 16, 17 | `a_extra2.py`, `a_fi34.py` | `a_extra2.json`, `a_fi34.json` | Table S4, alternative indices |
| 18 | `a_hetero.py` | `a_hetero.json` | Table S8, fully stratified models |
| 19, 20 | `a_tv.py`, `a_tvcheck.py` | `a_tv.json`, `a_tvcheck.json` | Table S11 (time-updated chewing ability, transitions, E-value); Table S7, panel C |
| 21 | `a_pred.py` | `a_pred.json` | Table S10, discrimination |
| 22 | `a_timing.py` | `a_timing.json` | Table S4, discrete-time model and confirmation of frailty at the next assessment; number at risk at 15 years |
| 23, 24 | `a_weighted.py`, `a_weighted2.py` | `a_weighted.json`, `a_weighted2.json` | Table 2, survey-weighted models with the Rao-Wu bootstrap |
| 23b | `a_dates_index.py` | `a_dates_index.json` | Table S1 (missing responses); Table S4 (imputed dates of death, missed waves, model without the baseline index); Table S8 (bands of the baseline index); Tables S12-S14 |
| 23c | `a_dates_proxy.py` | `a_dates_proxy.json` | Table S4, imputed or corrected dates of death and proxy relationship |
| 23d, 26c, 26d | `a_msm_export.py`, `a_msm.R`, `a_msm_decomp.R` | `msm_hr.csv`, `msm_unobserved.csv`, `msm_decomp.csv` | Table S15, three-state model |
| 25, 26 | `a_boot1000.py` | `a_boot_fg.json`, `a_boot_gc.json` | Table 2 (Fine-Gray) and Table 3, confidence intervals from 1,000 bootstrap replicates |
| 26b | `a_calib.py` | `a_calib.json`, `a_calib_tenths.csv` | Table S10, calibration and Brier scores |
| 27, 28 | `figs.py`, `dag.py` | `fig/` | Figures 1-3; Figure S1 |
| 29 | `verify.py` | `logs/29_verify.log` | comparison with `reference/` |

## Code implemented more than once

- The Fine-Gray model is estimated in `a_fg.py` in two separately coded ways: weighted Cox regression on expanded data, and a Newton-Raphson solution of the partial likelihood. Both use the same function to estimate the censoring distribution. `fg_cmprsk.R` checks both against `crr` of the R package cmprsk.
- `a_check2.py` fits the primary Cox models in statsmodels as a check of the lifelines estimates.

## Notes

- **Wave 8 chewing items.** In the public wave 8 file, the contents of the two chewing variables appear to be interchanged relative to the codebook and the other waves (participants without dentures have responses only in the variable for the denture-in-place item). `build_data.py` exchanges them at wave 8. This was inferred from the response pattern and the published questionnaire and has not been confirmed with the data provider. It affects only the time-updated analysis (Table S11).
- **Median interview dates.** Missing years of death are imputed with the median interview dates of the original panel. Tables by wave and the censoring weights use the medians of all respondents, including the panel members added in 2014; the two medians differ by at most 2 days.
- **Values not used in the article.** In `a_sens.json`, `chewing_x_logtime` is a cruder version (individual interval midpoints) of the time interaction reported from `a_tvcheck.json`, and `rcs_baseline_FI` and `rcs_age_and_FI` were superseded by `a_check2.json`.
- **Random numbers.** Every bootstrap and imputation step uses a fixed seed, as does the tie-breaking of the Aalen-Johansen estimator in lifelines, so repeated runs in the same environment give the same values.

The code was written with the assistance of a generative artificial intelligence tool (Claude, Anthropic). The authors specified the analysis plan, verified the code and output, and take full responsibility for the analyses.
