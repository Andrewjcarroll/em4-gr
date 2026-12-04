---
title: KO order tests in EM4
updated: 2026-12-04
owner: Luke Papenfuss
advisor: David Van Komen
branch: exp/ko-order (github.com/Andrewjcarroll/em4-gr)
---

# KO order tests in EM4

The idea: run E6, A6 and C6 with KO4, KO6 and KO8, and see whether higher-order KO cuts the error or calms down A6.

A heads-up on what to expect: near the outer boundary, KO falls back to one-sided rows that are only 2nd-order accurate, whatever the KO order. In BSSN that's where most of A6's trouble lives. So higher KO might clean up the interior and leave the boundary alone. That's still a useful answer, so pay attention to *where* the error is.

## Build it
On BYU:
```
git clone git@github.com:Andrewjcarroll/em4-gr.git
cd em4-gr && git checkout exp/ko-order && cd ..
git clone -b experimental git@github.com:dfvankomen/Dendro-5.01.git dendrolib

module use /grphome/grp_GR/.modulefiles
module load gcc/14.1 cmake/3.28 eigen/3.4.0-6kqviac gsl-GR mkl-GR openmpi5-GR

cmake -S em4-gr -B build_em4 -DCMAKE_BUILD_TYPE=Release \
      -DEM4_COMPUTE_ANALYTICAL=ON -DDENDRO_dendrolib_DIR=$HOME/dendrolib
cmake --build build_em4 --target em4Solver -j 8
```
`EM4_COMPUTE_ANALYTICAL` makes it write the error against the exact solution, which is what we'll compare.

## Set up a run
One folder per run:
```
mkdir -p ~/ko_runs/E6_KO4/vtu && cd ~/ko_runs/E6_KO4
cp ~/em4-gr/em4_simplified.param.toml em4.par.toml
```
(Don't skip `vtu/`. Without it, the solver hangs on more than one rank.)

Then edit `em4.par.toml`:
- `SOLVER_DERIVTYPE_FIRST`: `"E6"`, `"BYU_A6_1ST_R070_OP15"` (A6), or the C6 name. I'm *guessing* `"C6_1"`; ask Nate which one he used.
- Add `SOLVER_POSTRHS_FILTER = "KO4"` (or `KO6`/`KO8`) right under `SOLVER_DERIVTYPE_SECOND`.
- `"dsolve::SOLVER_ELE_ORDER"`: depends on the KO (see the table below). Don't run A6 or C6 at 10.
- Keep `"dsolve::KO_DISS_SIGMA"` at 0.8 or below.
- `"dsolve::SOLVER_PROFILE_FILE_PREFIX" = "E6_KO4"`, so the output files carry the run's name.
- `"dsolve::SOLVER_IO_OUTPUT_FREQ" = 1000000`, to skip the big 3D output for now.

### Which element order
dendrolib's KO names are shifted by one: `KO6` is the 9-point stencil and needs element order 8; `KO8` is the 11-point one and needs element order 10.

| | KO4 | KO6 | KO8 |
|---|---|---|---|
| E6 | order 6 | order 8 | order 10 |
| A6 | order 6 | order 8 | skip |
| C6 | order 6 | order 8 | skip |

Why no compact at order 10: at refinement boundaries Dendro fills the fine side's ghosts from a degree-10 polynomial, which amplifies grid noise about 25×, and A6 can't take it. It blows up, and the mesh balloons as it refines the noise. Details: `papers/reports/a6_eo10_report_2026-12-04` on David's machine. A6 at order 8 might grow slowly; that's worth watching, not a mistake.

## Try it, then submit it
Do a quick interactive run first (set `SOLVER_RK_TIME_END = 0.5` for this):
```
salloc --nodes=1 --ntasks=16 --time=00:30:00
srun --mpi=pmix -n 16 ~/build_em4/solver/em4Solver em4.par.toml 1
```
Near the top it should print your operator and `SOLVER_POSTRHS_FILTER: KO4`. If it says `default`, the key didn't get read. Then `exit`.

For the real run, set the end time back to `30.0` (keep the `.0`, or the parser complains) and save this as `job.sbatch`:
```
#!/bin/bash
#SBATCH --job-name=E6_KO4
#SBATCH --nodes=1 --ntasks=32 --mem=64G --time=04:00:00
#SBATCH --output=%x_%j.out
module use /grphome/grp_GR/.modulefiles
module load gcc/14.1 gsl-GR mkl-GR openmpi5-GR
srun --mpi=pmix ~/build_em4/solver/em4Solver em4.par.toml 1
```
Submit it with `sbatch job.sbatch`. Check on it with `squeue -u $USER`, watch it with `tail -f E6_KO4_*.out`, and kill it with `scancel <id>`. If Slurm asks for an account, check with Dr. Hirschmann.

## Results
Each run writes `E6_KO4_ANALYTICAL_DIFF.csv`. Plot `U_E0_DIFF_L2_INT` against `Time` on a log scale, one line per run.

**Heads-up, the old CSVs were scrambled.** Before 2026-12-04, each line held the previous step's constraint numbers and then this step's errors, so reading by column name was off. What you plotted as `U_E0_DIFF_L2_INT` was really `C_DIVB_L2` from the step before (an unweighted norm that grows with the mesh). My guess is that's part of your "error near 10". Pull and rebuild, and new files read fine.

For old files, `scripts/em4_accuracy_plot.py` straightens them out on read. Copy the CSVs into one folder as `<name>_diff.csv`:
```
mkdir ~/ko_runs/compare
cp ~/ko_runs/E6_KO4/E6_KO4_ANALYTICAL_DIFF.csv ~/ko_runs/compare/E6_KO4_diff.csv
python ~/em4-gr/scripts/em4_accuracy_plot.py ~/ko_runs/compare --vars U_E0 --metric DIFF_L2_INT
```
Or in your own script: `from em4_accuracy_plot import read_diff_csv` gives you a list of row dicts. The stdout `U_E0_DIFF (...)` lines were always right, if you want to double-check.

## Plan
1. Get E6 + KO4 working end to end, and note how long it takes.
2. All 8 runs in the table to t = 30 (plus re-plot what you already have). For each: final error, does it grow, does it blow up (and when).
3. Same runs to t = 200, long after the pulse is gone. Anything still growing is instability or boundary junk.
4. One level finer (`SOLVER_MAXDEPTH` + 1), to check the trends hold.

Check in with me after each step. EM2 (second derivatives) and CKO come after that.
