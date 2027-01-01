# Anisa performance on different computers

What Anisa needs, measured on real machines. The development Mac (machine 1) is far faster than
a typical user's computer, so add every machine you can, especially ordinary office PCs and
laptops.

## How to add a machine

On the machine, with Anisa installed (`pip install anisa` is enough, no repository needed):

```bash
python -m anisa.benchmark --label "short name, e.g. office PC" --json mymachine.json
```

That prints the two table rows below: copy them into this file (renumber `#`). From a clone of
the repository, `--append benchmarks/RESULTS.md` adds them directly. Close other heavy programs
first; on a laptop, plug in the charger. A full run takes about a minute on the development
Mac and may take ten or more on a slow PC; `--quick` skips the three slow scenarios.

## What the columns mean

Every scenario runs in a fresh Python process, so each time is the **cold** time (nothing
cached), what a user waits the first time. Formula 4c, default grids, 300 Q points per direction
unless stated. Times are wall-clock; memory is the peak resident memory of that process.

| Column | What it measures | What the user sees |
|---|---|---|
| Import (MB) | Python + NumPy + SciPy + Anisa loaded, nothing computed | the memory floor of any Anisa process (the GUI adds Qt, ~100–200 MB more) |
| 1×1 | 1 direction × 1 population, monodisperse | target ≤ 10 ms |
| 6×3 | 6 directions × 3 populations, Gauss sizes, R 200–520 Å | a typical *Graph Model* |
| 6×3 cached | the same after changing one volume fraction | one fit step, *Update automatically* |
| 15×5 | 15 × 5, Gauss, R 200–720 Å, all threads | target < 1 s, so auto-update stays usable |
| 15×5, 1 thread | the same on one core | how much the threads help |
| Large | 15 × 5, Gauss, R up to 2100 Å, Q to 0.1 Å⁻¹ (orientation grids of ~1.4 M nodes) | the hard case: big particles to high Q |
| Large, 1 thread | the same on one core | |
| Large peak (MB) | peak memory of the Large run | the memory a hard model needs |
| 4a | the `prolate_oblate` test system (6 × 2) with formula 4a (refraction) | the slower, exact formula |
| Fit (evals) | fit of `prolate_oblate` (6 directions, 2 populations, 120 Q points, 6 parameters) from its perturbed start; model evaluations in brackets | a typical *Fit* |
| Monte Carlo 10 | 10 Monte-Carlo refits of that fit in worker processes (number in brackets) | *Calc. Uncertainty (MC)* with 10 passes |
| Peak (MB) | the largest peak over all scenarios (Monte-Carlo workers not included; each is a separate process of about the Fit scenario's size) | |

## Machines

| # | Label | CPU | Cores | RAM (GB) | OS | Python / NumPy / SciPy / BLAS | Anisa | Date |
|---|---|---|---|---|---|---|---|---|
| 1 | development Mac (M5 Max, 64 GB) | Apple M5 Max | 6P + 12E (18 logical) | 64 | macOS 27.3.1 | 3.13.18 / 2.5.4 / 1.18.1 / blas 3.9.0 | 0.0.1b4 | 2027-01-01 |
<!-- machines-end -->

## Results

| # | Import (MB) | 1×1 | 6×3 | 6×3 cached | 15×5 | 15×5, 1 thread | Large | Large, 1 thread | Large peak (MB) | 4a | Fit (evals) | Monte Carlo 10 | Peak (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 118 | 2.31 ms | 55.5 ms | 0.77 ms | 309 ms | 657 ms | 730 ms | 1.88 s | 1584 | 37.4 ms | 808 ms (66) | 1.31 s (10 proc.) | 1584 |
<!-- results-end -->
