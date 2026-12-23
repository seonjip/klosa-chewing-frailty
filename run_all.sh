#!/usr/bin/env bash
# Statistical pipeline: KLoSA chewing difficulty and incident frailty (BMC Public Health).
# Rebuilds the results reported in the text, Tables 1-4, Figures 1-3 and Additional file 1 (Tables S1-S15, Figure S1) from the raw KLoSA files.
#
#   bash run_all.sh RAW_DIR OUT_DIR [fast]
#
#   RAW_DIR  folder holding the KLoSA SPSS files (Lt01-Lt10, str01-str10, w02-w10 exit files)
#   OUT_DIR  new folder for the outputs (work/ = results, fig/ = figures, logs/ = one log per step)
#   fast     optional: skip the steps marked [long] (bootstraps and the multistate model);
#            verify.py then reports their result files as missing.
#
# python3 and Rscript must be on the PATH, with the packages listed in requirements.txt and README.md.
set -euo pipefail
RAW_DIR=${1:?"usage: bash run_all.sh RAW_DIR OUT_DIR [fast]"}
OUT_DIR=${2:?"usage: bash run_all.sh RAW_DIR OUT_DIR [fast]"}
MODE=${3:-full}
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$OUT_DIR"/work "$OUT_DIR"/fig "$OUT_DIR"/logs
OUT_DIR=$(cd "$OUT_DIR" && pwd)                          # absolute path, so that the final verify step also works with a relative OUT_DIR
ln -sfn "$(cd "$RAW_DIR" && pwd)" "$OUT_DIR/klosa_raw"   # a_extra.py reads klosa_raw/str01_*.sav
ln -sfn "$HERE/scripts" "$OUT_DIR/scripts"               # several scripts import lib from scripts/
cd "$OUT_DIR"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

S=scripts
D=work/data.pkl      # person-wave analytic data (individual level; do not share)
C=work/cohort.pkl     # analytic cohort, N = 9,211 (individual level; do not share)
W=work

run() {
  local name=$1; shift
  printf '[%s] %-28s' "$(date +%H:%M:%S)" "$name"
  local t0=$SECONDS
  if "$@" > "logs/$name.log" 2>&1; then
    printf 'done (%ss)\n' "$((SECONDS - t0))"
  else
    printf 'FAILED, see logs/%s.log\n' "$name"; exit 1
  fi
}

# 1. Data and cohort
run 01_build_data      python3 $S/build_data.py klosa_raw $D
run 02_cohort_main     python3 $S/a0_main.py $S $D $C $W/a0.json                 # flow, Table 2 M1-M3, Table 4
run 03_table1          python3 $S/a_table1.py $C $W/table1.csv               # Table 1
run 03b_table1_more    python3 $S/a_table1_more.py $S $D $C klosa_raw/str01_20260413.sav $W/a_table1_more.json   # Table 1 (other rows), Table S2 percentages
run 04_table_s1        python3 $S/table_s1.py $D $W/table_s1_prevalence.csv     # Table S1 prevalence
run 05_flow_by_wave    python3 $S/a_flowtable.py $S $D $C $W/flow_by_wave.csv   # Table S5
run 06_attrition       python3 $S/a1_attrition.py $S $D $C $W/a1.json           # Tables S5-S6, IPCW; writes a1_cp.pkl
run 07_excluded        python3 $S/a_excl.py $D $C $W/a_excl.json                # Table S6, excluded column
run 07b_descriptives   python3 $S/a_desc.py $S $D $C $W/a_desc.json             # follow-up summaries, Table 4 events and rates, death dates

# 2. Competing risks and standardized risks
run 08_fine_gray       python3 $S/a_fg.py $S $C $W/a_fg.json                    # two implementations
run 09_fg_export       python3 $S/fg_export.py $C $W/fg_export.csv
run 10_fg_cmprsk_R     Rscript $S/fg_cmprsk.R $W/fg_export.csv $W/fg_cmprsk.csv # R cmprsk::crr check
run 11_fg_period       python3 $S/a_fg_check.py $S $C                           # Table S7 panel B (SHR by period)
run 12_gcomp           python3 $S/a_gcomp.py $S $C $W/a_gcomp.json              # Figure 2C; Table 3 point estimates

# 3. Sensitivity, effect modification and additional analyses
run 13_sensitivity     python3 $S/a_sens.py $S $D $C $W/a_sens.json             # Tables S3, S4, S7-S9 (MI, timing, age, PH, denture)
run 14_splines_check   python3 $S/a_check2.py $S $C $W/a_check2.json            # flexible confounder modeling
run 15_extra_covars    python3 $S/a_extra.py $S $C $D $W/a_extra.json           # dental visit, weight loss, FI trajectory
run 16_index_variants  python3 $S/a_extra2.py $S $D $C $W/a_extra2.json         # index without C202/C204
run 17_fi34            python3 $S/a_fi34.py                                     # 34-item index (reads work/data.pkl)
run 18_heterogeneity   python3 $S/a_hetero.py                                   # Table S8 fully stratified tests
run 19_time_varying    python3 $S/a_tv.py $S $D $C $W/a_tv.json                 # Table S11, E-value
run 20_tv_logtime      python3 $S/a_tvcheck.py $S $C $W/a_tvcheck.json          # Table S7 panel C
run 21_prediction      python3 $S/a_pred.py $S $C $W/a_pred.json                # Table S10
run 22_added_checks    python3 $S/a_timing.py $S $D $C $W/a_timing.json             # discrete-time, confirmation, horizons
run 23_weighted_crobust python3 $S/a_weighted.py $S $C $W/a1_cp.pkl $W/a_weighted.json  # weight summary, cluster-robust
run 23b_dates_index    python3 $S/a_dates_index.py $S $D $C $W/a_dates_index.json                 # Tables S1 (missing), S8 (index bands), S12-S14; missed waves; Table S4 rows
run 23c_dates_proxy    python3 $S/a_dates_proxy.py $S $D $C klosa_raw/str01_20260413.sav $W/a_dates_proxy.json   # Table S4: corrected dates of death, proxy answers
run 23d_msm_export     python3 $S/a_msm_export.py $S $D $C $W/msm_long.csv      # panel of observed states (individual level; do not share)

if [ "$MODE" != "fast" ]; then
  run 24_weighted_raowu python3 $S/a_weighted2.py $S $C $W/a1_cp.pkl $W/a_weighted2.json  # [long] Table 2 design-weighted rows
  run 25_boot_fg        python3 $S/a_boot1000.py $S fg $C $W/a_boot_fg.json      # [long] Table 2 Fine-Gray CI
  run 26_boot_gcomp     python3 $S/a_boot1000.py $S gc $C $W/a_boot_gc.json      # [long] Table 3 CIs
  run 26b_calibration   python3 $S/a_calib.py $S $C $W/a_calib.json              # [long] Table S10, calibration and Brier scores
  run 26c_msm           Rscript $S/a_msm.R $W/msm_long.csv $W/msm                # [long] Table S15, three-state model
  run 26d_msm_deaths    Rscript $S/a_msm_decomp.R $W/msm_long.csv $W/msm_fits.rds $W/msm_decomp.csv   # Table S15, frail at the time of death
fi

# 4. Figures
run 27_figures         python3 $S/figs.py                                       # Figures 1-3
run 28_dag             python3 $S/dag.py                                        # Figure S1

# 5. Comparison with the values reported in the manuscript
python3 "$HERE/verify.py" "$OUT_DIR/work" "$HERE/reference" | tee logs/29_verify.log
