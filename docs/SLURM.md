# Parallel reduction on a Slurm cluster (Ray)

FIREHOSE_PYRO reduces science frames in parallel with [Ray](https://www.ray.io/): one Ray task
per science frame (plus its tellurics). On a laptop `firehose-run --parallel` (or Preferences ▸
Parallel processing in the GUI) starts a local Ray; on a cluster the same code joins a Ray cluster
that the batch job starts (`--ray-address auto`). See `docs/RUNNING.md` ("Parallel reduction")
for what the parallel run does and how it differs from a serial one. **This recipe has not been
tested on a real cluster yet** (owner to test).

## Recipe

`scripts/slurm_firehose_ray.sbatch` is a template:

1. Slurm allocates N nodes (`#SBATCH --nodes`), one task per node with all its CPUs
   (`--cpus-per-task`).
2. `ray start --head` runs on the first node, `ray start --address=<head>:6379` on the others
   (each through `srun ... --block &`).
3. `firehose-run ... --parallel --workers <N × CPUs> --ray-address auto` runs on the first node (the
   batch host). It builds the shared wavelength solutions there, then sends one task per science
   frame to the cluster. All nodes read the raw frames and write the products through the shared
   file system, so `--raw` and `--redux` must be on it, with the same paths on every node.
4. `ray stop` at the end.

Edit the block at the top (environment activation, `STRUCT`, `RAW`, `REDUX`, frame selection) and
submit with `sbatch scripts/slurm_firehose_ray.sbatch`.

Before submitting:

- Build the flats first (`Flat/Orders_*`, `Pixflat_*`, `Illumflat_*`): either on the laptop, or
  add `--calibrate --tilt-arc NNNN` to the `firehose-run` line (that step is serial, on the head node).
- **Python and Ray versions must be the same on every node and in the driver** (Ray refuses to
  connect otherwise). Use one environment on the shared file system, with
  `pip install 'firehose-pyro[ray]'`. A laptop cannot join the cluster's Ray (and vice versa)
  unless its Python/Ray versions match too; run the driver on the cluster as in the template.
- Memory: each task holds a few full-frame float64 images (2048×2048) plus the extraction state;
  lower `--workers` if nodes run out of memory.
- On Slurm ≥ 20.11, if the background `srun` steps hang waiting for resources, add `--overlap` to them.
- Ray's own guide: [Deploying on Slurm](https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html).

## Checking the result

The log (`--log`) has one `[NNNN] ...` status line per step of each frame, and the end-of-run
table lists every exposure (`done`, `exists`, `skipped`, `failed`). `--save-struct` writes the
FireStruct with the product names filled in (only the coordinator writes it). To compare with a
serial run, reduce a few frames both ways into two scratch directories: the `Object/` and `Final/`
products should be identical (they were for J0910-0414 2046/2047 on the laptop).
