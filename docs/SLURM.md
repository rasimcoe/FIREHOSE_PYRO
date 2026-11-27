# Running FIREHOSE_PYRO on a Slurm cluster

FIREHOSE_PYRO reduces science frames in parallel with [Ray](https://www.ray.io/): one Ray task per
science frame (plus its tellurics), after the shared calibrations are built once. The same code
runs on a laptop (Preferences ▸ Parallel processing, or `firehose-run --parallel`) and on a cluster;
only the way Ray is started differs. See `docs/RUNNING.md` ("Parallel reduction") for what a
parallel run does and how it differs from a serial one.

**Status:** tested on a laptop (serial and Ray products identical); **the Slurm scripts have not
yet been run on a real cluster.** Treat them as templates and check the first run (step 5).

## How a login-node cluster (e.g. MIT Engaging) differs from the laptop

On the laptop the GUI, the coordinator and the Ray workers all run on one machine. A cluster such
as MIT Engaging is different:

```
laptop ──ssh──> login (head) node ──sbatch──> Slurm ──> compute node(s)
                 edit, submit, check logs      queue      firehose-run + Ray run HERE
                 NO reductions here                        (inside the batch allocation)
```

- **The login node is only for editing, copying data and submitting.** Never run `firehose-run`
  or `ray start` there; login nodes are shared and limited. Everything heavy, including Ray, starts
  *inside* the batch job on the compute nodes Slurm assigns; Ray lives only for the job's duration
  and is gone when the job ends.
- **The GUI runs on a compute node, not the login node:** use Engaging's browser desktop (below),
  which is itself a session on a compute node. Batch jobs use the headless `firehose-run`.
- **Shared storage connects the two.** Raw data and `redux/` must be on a file system the compute
  nodes mount (your cluster's home/project/scratch areas); the batch job reads and writes there, and
  you copy `redux/` back to the laptop afterwards.
- **Software via the cluster's module system.** Clusters provide Python through modules (on
  Engaging, check `module avail` for a conda/miniforge module); build the `fire_reduce` environment
  once from the login node, then the batch script activates it on the compute nodes.
- **Cluster-specific settings** — partition, account, time and memory limits, node-local scratch —
  come from your cluster's documentation; the scripts mark them as placeholders. (I could not check
  Engaging's current partition names from here; fill them in from the Engaging docs.)
- **For a quick interactive test** on a compute node, request one with `salloc` (or
  `srun --pty bash`) and run `firehose-run --parallel --workers <cpus>` by hand, as in the
  single-node script.

## Recommended workflow on Engaging: the browser desktop (owner, 2026-11-27)

Engaging offers a graphical desktop in the web browser that runs on an Engaging compute node. Run the
GUI there, next to the data on the cluster file system, instead of copying `redux/` back and forth:

1. (Optional) Laptop: build `firestrct.fits` and copy it with the raw frames to the cluster storage
   once — or do this step on the desktop too.
2. Browser desktop (a compute-node session): `conda activate fire_reduce; firehose`. Load the
   firestrct, trace orders, make flats and check them in ds9, set Preferences, as on the laptop.
3. Extraction, either
   - **on the desktop node itself:** Preferences ▸ Parallel processing on, workers ≤ the cores the
     desktop session was given; then Run Pipeline as on the laptop; or
   - **as a batch job** (big runs, or a small desktop session): save the firestrct, then submit
     `scripts/slurm_firehose_1node.sbatch` with `sbatch` from a terminal on the desktop (or the
     login node). A "Run on cluster" button that does this from the GUI is planned (PUNCHLIST F6).
4. When the job ends, load its saved FireStruct (`firestrct_<jobid>.fits`) in the GUI on the desktop
   and do the telluric corrections and combining there.

Request the desktop session with enough cores and memory for what you plan to run on it (about
2 GB per frame reduced at once).

## Alternative: laptop + batch job (rsync)

1. Laptop: build the firestrct, trace orders and make flats in the GUI (they need checking by eye).
2. Copy `Raw/` and `redux/` (incl. `Flat/` and `firestrct.fits`) to the cluster's shared storage
   (`rsync` from the laptop to the login node).
3. Login node: edit `scripts/slurm_firehose_1node.sbatch` and `sbatch` it.
4. Compute node (automatic): `firehose-run --parallel` extracts all science frames and tellurics.
5. Laptop: `rsync` `redux/` back, load the saved FireStruct in the GUI, correct tellurics, combine.

## Which script?

| Script | When | How Ray starts |
|---|---|---|
| `scripts/slurm_firehose_1node.sbatch` | **Start here.** One node, up to as many frames at once as the node has cores. A night of FIRE data (~60 frames) fits comfortably. | `firehose-run --parallel` starts a local Ray inside the job, limited to `--workers` CPUs. Nothing else to set up. |
| `scripts/slurm_firehose_ray.sbatch` | More frames at once than one node has cores (several nights, or many targets). | The script starts a Ray head on the first node and Ray workers on the others (`srun`), then `firehose-run --parallel --ray-address auto` joins that cluster. |

Both write products to `--redux` exactly as a serial run would, plus a log and the updated
FireStruct (`--save-struct`), which you then load in the GUI on your laptop for tellurics and
combining.

## Step by step

1. **Environment on the cluster.** Create one Python environment that all nodes can see (e.g. on
   the shared home or project file system) and install FIREHOSE_PYRO with Ray:
   ```sh
   conda create -n fire_reduce python=3.13
   conda activate fire_reduce
   pip install -e '/path/to/FIREHOSE_PYRO[ray]'
   ```
   For the multi-node script, **every node and the driver must use the same Python and Ray
   versions** (Ray refuses to connect otherwise). Your laptop cannot join the cluster's Ray, so run
   the driver on the cluster, as the scripts do.
2. **Data on a shared file system.** `RAW` and `REDUX` must be readable/writable from every node
   at the same paths. Copy the raw frames and your `redux/` directory (with `firestrct.fits`) there.
3. **Calibrations first.** The scripts expect `Flat/` (Orders, Pixflat, Illumflat files) to exist:
   make them on the laptop and copy `redux/Flat/` over, or add
   `--calibrate --tilt-arc NNNN` to `EXTRA` (that step runs serially before the parallel part).
4. **Edit and submit.** Edit the block at the top of the script (environment activation, `STRUCT`,
   `RAW`, `REDUX`, `SELECT`, `EXTRA`) and the `#SBATCH` lines (CPUs, memory, time, and any
   partition/account options your cluster requires), then
   ```sh
   sbatch scripts/slurm_firehose_1node.sbatch
   ```
5. **First run: check it.** Start with one target, then compare a frame or two with a laptop
   reduction of the same frames: `Object/Obj_NNNN.fits` and `Final/fNNNN.fits.gz` should be
   identical. The log (`--log`) has `[NNNN] ...` status lines for every step of every frame and a
   table at the end listing each exposure as `done`, `exists`, `skipped` or `failed`.
6. **Back on the laptop.** Copy `redux/` back (or mount it), load the saved FireStruct
   (`firestrct_<jobid>.fits`) in the GUI, and do the telluric corrections and combining as usual.

## Resources

- `--workers` is the number of frames reduced at once; each takes one core. The single-node script
  uses `$SLURM_CPUS_PER_TASK`. Ray's own processes use no extra cores for tasks.
- Each worker's numerical libraries are limited to one thread (OpenMP, OpenBLAS, MKL, Accelerate),
  so N workers use N cores and do not oversubscribe a shared node.
- Memory: about 2 GB per frame being reduced; the template asks for 3 GB per CPU. Lower
  `--workers` (or raise the memory request) if jobs are killed for memory.
- Time: on the laptop one frame takes ~2–10 min (science frames with tellurics are the slowest);
  a parallel run cannot finish faster than its slowest frame.

## Troubleshooting (multi-node script)

- If the background `srun` steps that start Ray wait forever for resources (Slurm ≥ 20.11), add
  `--overlap` to them.
- `ray status` in the log shows how many nodes/CPUs joined; if it shows only the head node, the
  workers could not reach the head (firewall, wrong network interface): ask your cluster admins
  which interface/ports Ray may use, or use the single-node script.
- Ray's own guide: [Deploying on Slurm](https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html).

## Why Ray, and not a job array

One parallel implementation for laptop and cluster (owner decision, PUNCHLIST F2). A plain
`sbatch --array` of per-frame `firehose-run` calls would also work, but it would need separate
handling of shared calibrations, shared tellurics and struct updates, which the Ray coordinator
already does.
