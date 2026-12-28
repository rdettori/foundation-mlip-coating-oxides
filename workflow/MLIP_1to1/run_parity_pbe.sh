#!/bin/bash
# Dec 2: uMLIP force parity against PBE (ms1to1.py parity_pbe) on the PBE sets present now; rerun as they complete.
ROOT=/home/rdettori/Projects/ET_Coatings
source /home/rdettori/anaconda3/etc/profile.d/conda.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NPROC=4 NTHREADS=4
for TAG in ${@:-ms 7net mace}; do
  case $TAG in mace) ENV=lammps-mace-cpu ;; orb) ENV=lammps-orb-cpu ;; *) ENV=lammps-mlip-cpu ;; esac
  conda activate $ENV
  (cd $ROOT/MatterSim_1to1 && MLIP=$TAG python3 ms1to1.py parity_pbe) > $ROOT/MLIP_1to1/log_parity_pbe_$TAG.txt 2>&1 < /dev/null
  echo "$(date '+%F %T') parity_pbe $TAG exit $?"
  conda deactivate
done
echo "run_parity_pbe end"
