#!/bin/bash
# Reduce FIRE science frames on ONE Slurm node with Ray (FIREHOSE_PYRO, docs/SLURM.md).
#
# The simplest cluster recipe: firehose-run --parallel starts its own local Ray inside the
# allocation, limited to the CPUs Slurm gave the job (--workers), exactly as on a laptop.
# A night of FIRE data (~60 frames) fits comfortably on one node; use the multi-node script
# (slurm_firehose_ray.sbatch) only if you need more frames at once than one node has cores.
#
# Submit from the cluster's LOGIN node with `sbatch`; everything below runs on a COMPUTE node.
# Do not run firehose-run on the login node itself.
#
#SBATCH --job-name=firehose
##SBATCH --partition=<partition>    # cluster-specific (see your cluster's docs), then remove one '#'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16          # = number of frames reduced at once
#SBATCH --mem-per-cpu=3G            # ~2 GB per frame plus headroom
#SBATCH --time=02:00:00
#SBATCH --output=firehose-%j.log

set -euo pipefail

# ---------------------------------------------------------------- edit these
# Python from the cluster's module system (name is cluster-specific; check `module avail`), or your own conda:
# module load miniforge
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate fire_reduce                 # has firehose-pyro[ray] installed (built once from the login node)
STRUCT=/path/to/redux/firestrct.fits       # FireStruct
RAW=/path/to/Raw                           # raw frames
REDUX=/path/to/redux                       # reduction dir with Flat/ already made
SELECT=(--frames 3023-3055)                # or (--targets J1104+2134 HD109055), or () for all
EXTRA=()                                   # e.g. (--clobber) or (--idl2019) or (--prefs my.toml)
# ----------------------------------------------------------------------------

firehose-run "$STRUCT" --raw "$RAW" --redux "$REDUX" "${SELECT[@]}" "${EXTRA[@]}" \
    --parallel --workers "$SLURM_CPUS_PER_TASK" \
    --save-struct "$REDUX/firestrct_${SLURM_JOB_ID}.fits" --log "$REDUX/firehose_${SLURM_JOB_ID}.log"
