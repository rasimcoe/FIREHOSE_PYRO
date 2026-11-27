#!/bin/bash
# Reduce FIRE science frames on a Slurm cluster with Ray (FIREHOSE_PYRO, docs/SLURM.md).
#
# Starts a Ray head on the first node of the allocation and Ray workers on the others (srun),
# then runs firehose-run --parallel --ray-address auto on the first node (the batch host).
# Untested template: edit the settings below for your cluster. Pattern from Ray's
# "Deploying on Slurm" guide (https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html).
#
# Submit from the cluster's LOGIN node with `sbatch`; Ray and firehose-run run only on the allocated
# COMPUTE nodes, for the duration of the job. Try slurm_firehose_1node.sbatch first.
#
#SBATCH --job-name=firehose-ray
##SBATCH --partition=<partition>    # cluster-specific (see your cluster's docs), then remove one '#'
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=firehose-ray-%j.log

set -euo pipefail

# ---------------------------------------------------------------- edit these
# The same Python environment (same Python and Ray versions) on every node, e.g.:
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate fire_reduce                 # has firehose-pyro[ray] installed
STRUCT=/path/to/redux/firestrct.fits       # FireStruct
RAW=/path/to/Raw                           # raw frames (shared file system)
REDUX=/path/to/redux                       # reduction dir with Flat/ already made (shared file system)
SELECT=(--frames 3023-3055)                # or (--targets J1104+2134 HD109055), or () for all
EXTRA=()                                   # e.g. (--clobber) or (--idl2019) or (--prefs my.toml)
PORT=6379
# ----------------------------------------------------------------------------

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
read -r -a nodes_array <<< "$(echo $nodes)"
head_node=${nodes_array[0]}
head_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address | awk '{print $1}')
export RAY_ADDRESS="$head_ip:$PORT"
echo "Ray head: $head_node ($RAY_ADDRESS); nodes: ${nodes_array[*]}"

# Ray head (also runs tasks). If srun steps wait for resources on Slurm >= 20.11, add --overlap.
srun --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --node-ip-address="$head_ip" --port="$PORT" \
    --num-cpus="$SLURM_CPUS_PER_TASK" --include-dashboard=false --block &
sleep 15

# Ray workers on the other nodes
for ((i = 1; i < SLURM_JOB_NUM_NODES; i++)); do
    srun --nodes=1 --ntasks=1 -w "${nodes_array[$i]}" \
        ray start --address="$RAY_ADDRESS" --num-cpus="$SLURM_CPUS_PER_TASK" --block &
    sleep 5
done
sleep 10
ray status || true

# One frame per CPU; lower --workers if the nodes run short of memory.
NWORKERS=$((SLURM_JOB_NUM_NODES * SLURM_CPUS_PER_TASK))
firehose-run "$STRUCT" --raw "$RAW" --redux "$REDUX" "${SELECT[@]}" "${EXTRA[@]}" \
    --parallel --workers "$NWORKERS" --ray-address auto \
    --save-struct "$REDUX/firestrct_ray_${SLURM_JOB_ID}.fits" --log "$REDUX/firehose_ray_${SLURM_JOB_ID}.log" \
    && status=0 || status=$?

ray stop || true
exit $status
