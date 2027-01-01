# Speed and accuracy

Anisa aims at a relative accuracy of 1e-4 against independent references (brute-force
orientation sums, scipy quadrature, analytic limits); its tests check that. Where that would
cost too much time, a **resolution cap** stops the refinement, and Anisa says so: the Log reads
*Reduced accuracy: …*, the status bar *Up to date, reduced accuracy (see Log)*, and the API and
MCP tools return the messages in `warnings`. A capped result is still shown; each message says
how much more would be needed and, for size distributions, up to which Q the result holds.

## Radius cells of a size distribution

The sum over radius classes must resolve the form-factor oscillations up to the largest Q·R.

- **Formula 4c, spheres**: the engine uses as many classes as needed, up to 20 000 (a single
  vectorised sum: cheap).
- **Formula 4c, spheroids**: a convolution in ln(R·K) has no such limit.
- **Formulas 4a and 4b**: every class costs a full form-factor evaluation, so the engine stops at
  400 classes on its own (400 classes of a β = 0.5 spheroid with 4b to Q = 0.1 Å⁻¹ take about
  30 s). Set **Radius cells** (`n_bins`) higher if the warning appears and the accuracy matters;
  up to 20 000 are used as entered.

About 1 % is usually good enough for real samples; the warning tells you when even that is at
risk.

## Orientation grid and K nodes

The orientation grid (α × ω) and the nodes in K = √(1 + (β² − 1)X²) are refined automatically to
resolve sharp orientation distributions and large Q·R·|β − 1|. The grid settings in *Calculation
settings* are lower bounds. Caps: 4 000 000 grid nodes, 400 000 K nodes, 50 000 quadrature nodes
for formula 4a; each warns when it binds.

## Keeping calculations fast

- Leave *Update automatically* off for slow models and press *Graph Model*.
- Formula 4c is much faster than 4a / 4b; use 4a / 4b only where refraction matters.
- Fewer Q points (or a narrower Q range) and fewer directions make every evaluation cheaper; the
  fit recomputes only the population whose parameter changed.

## What computer you need

Anisa runs on any computer that runs Python 3.11–3.13; more cores make the hard cases faster.
Memory is modest for ordinary models (a few hundred MB including Python and Qt). The exception is
big particles measured to high Q: their orientation grids reach millions of nodes, and each
calculation thread holds its own share, so the peak grows with the number of cores in use
(1.6 GB on 18 threads, 0.8 GB on one, for the hardest benchmark case).

To see how fast Anisa is on your computer, run:

```bash
python -m anisa.benchmark
```

It takes a minute or a few and prints the time and peak memory of a typical calculation, a fit
and a Monte-Carlo run. Measurements on several computers are collected in
[benchmarks/RESULTS.md](https://github.com/jilavsky/anisa/blob/main/benchmarks/RESULTS.md).
