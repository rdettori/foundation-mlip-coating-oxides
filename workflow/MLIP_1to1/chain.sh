#!/bin/bash
# 1:1 pipeline (MatterSim_1to1/ms1to1.py with MLIP=TAG) for a further uMLIP (user request, Dec 1).
# Steps as the MatterSim runs of Nov 19-20; kappa: templates only (KAPPA_RUN=0) and the four Table III /
# Fig. 4 scan sets (same cutoffs, methods, FC2 fixing and data subsets as the DFT and MatterSim estimates).
# usage: chain.sh TAG NTHREADS [STEP ...]    TAG = mace | 7net | orb; run pinned (taskset) by the caller
#   steps (default all, in order): relax anharm elastic qha sc443 parity disp kappa scans qha_analysis
TAG=$1; NT=$2; shift 2
case $TAG in mace) ENV=lammps-mace-cpu ;; orb) ENV=lammps-orb-cpu ;; *) ENV=lammps-mlip-cpu ;; esac
ROOT=/home/rdettori/Projects/ET_Coatings
OUT=$ROOT/MLIP_1to1/$TAG; mkdir -p $OUT
source /home/rdettori/anaconda3/etc/profile.d/conda.sh
conda activate $ENV
export MLIP=$TAG OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NPROC=$NT NTHREADS=$NT
log() { echo "[$(date '+%F %T')] $(hostname) chain $TAG: $1" >> $OUT/progress.txt; }
P() { (cd $ROOT/MatterSim_1to1 && python3 ms1to1.py "$@") >> $OUT/log_$1.txt 2>&1 < /dev/null; rc=$?; log "ms1to1 $* exit $rc"; return $rc; }
S() { (cd $ROOT/Anharmonic && python3 scan.py "$@") >> $OUT/log_scans.txt 2>&1 < /dev/null; rc=$?; log "scan $* (FIXFC2=${FIXFC2:-} RAND=${RAND:-}) exit $rc"; return $rc; }
steps=${@:-relax anharm elastic qha sc443 parity disp kappa scans qha_analysis}
log "start: steps [$steps], $NT threads, env $ENV, affinity $(taskset -pc $$ | awk -F: '{print $2}')"
for st in $steps; do
  case $st in
    relax|elastic|qha|sc443|parity|disp|qha_analysis) P $st ;;
    anharm) P anharm GeO2_P42mnm_lf TiO2_I41amd_lfk Ta2O5_C2c_lf SiO2_quartz_lf ;;
    kappa) KAPPA_RUN=0 P kappa GeO2_P42mnm_lf TiO2_I41amd_lfk Ta2O5_C2c_lf SiO2_quartz_lf ;;
    scans)
      FIXFC2=1 S GeO2_P42mnm_lf_$TAG q11x11x16 4 4.5 5 5.5
      FIXFC2=1 RAND=0:90 S TiO2_I41amd_lfk_$TAG q9x9x9 4 4.5 5 5.5
      FIXFC2=1 RAND=0:150 S Ta2O5_C2c_lf_$TAG q7x7x9 4 4.5 5
      RAND=0:300 S SiO2_quartz_lf_$TAG q10x10x9 5 6 ;;
    *) log "unknown step $st" ;;
  esac
done
log "end"
