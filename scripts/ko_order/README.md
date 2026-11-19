---
title: KO order tests in EM4
updated: 2026-11-18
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
- `"dsolve::SOLVER_ELE_ORDER" = 10` for every run. KO8 needs it, and keeping it the same means only the KO order changes.
- `"dsolve::SOLVER_PROFILE_FILE_PREFIX" = "E6_KO4"`, so the output files carry the run's name.
- `"dsolve::SOLVER_IO_OUTPUT_FREQ" = 1000000`, to skip the big 3D output for now.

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
Each run writes `E6_KO4_ANALYTICAL_DIFF.csv`. Plot `U_E0_DIFF_L2_INT` against `Time` on a log scale, one line per run (good pandas/matplotlib practice). There's also `scripts/em4_accuracy_plot.py`, if you copy the CSVs into one folder as `<name>_diff.csv`.

## Plan
1. Get E6 + KO4 working end to end, and note how long it takes.
2. All 9 runs to t = 30. For each: final error, does it grow, does it blow up (and when).
3. Same runs to t = 200, long after the pulse is gone. Anything still growing is instability or boundary junk.
4. One level finer (`SOLVER_MAXDEPTH` + 1), to check the trends hold.

Check in with me after each step. EM2 (second derivatives) and CKO come after that.
