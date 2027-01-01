# Anisa — development plan

Anisa models small-angle scattering from **anisotropic particle populations**: spheroids with an
orientation distribution, measured as 1D cuts along several directions of Q in the sample frame.
It is a Python successor to the Igor Pro "AnisoSAS" macros (`Igor source/`, theory by A. J. Allen,
NIST 2001). It must:

- keep the Igor physics and the parameters users know, but **fix its bugs and ad hoc numerics**
  (Igor results are a sanity check, not a bit-for-bit target — decision 2026-11-04, §12),
- be much faster (vectorised and multicore),
- have no fixed limit on the number of directions or populations,
- install from PyPI into the same environment as pyIrena and Bernardyn,
- have three surfaces: **GUI (priority)**, command line with JSON configuration, and an MCP server.

Status (2027-01-01): **Phases 0–9 done and in use on real measurements; released as 0.1.0, the
first non-beta release.** Done: core engine, data I/O, project files, synthetic data, fitting,
GUI, anisotropy view, results file, CLI, MCP server, Bernardyn export, documentation site
(<https://jilavsky-docs.readthedocs.io/projects/anisa/>). Betas: 0.0.1b3 (2026-12-30, review
fixes and harmonisation with pyIrena, Bernardyn and Aida), 0.0.1b4 (2027-01-01, review items
G31–G34, docs). 0.1.0 (2027-01-01) added results file format 3 (plain `/entry`, fit
covariance), regression values, the performance table and the Monte-Carlo shutdown. Next: the
research phases 10–12, which can wait. **Every open item is listed once in §0 below**;
decisions are in §12.

---

## 0. Open items at a glance

One list of everything still open, so nothing hides in the detailed sections. Each item points
to where it is described; tick it here *and* there when done.

**Jan's tasks (need data, Igor or a decision)**
- [ ] Igor reference data: run Igor AnisoSAS on a few fixed configurations, save the `.pxp`,
      note the Igor run time (§13; §9 item 7). Also checks Δρ fitting for 4a/4b (§13.1).
- [ ] Real multi-direction data sets with known sample orientations, kept as test cases (§13).
- [ ] Performance on typical user machines: run `python -m anisa.benchmark` on the work PCs
      and add the rows to [benchmarks/RESULTS.md](benchmarks/RESULTS.md).
- [ ] Slit-smeared research questions (§11.8): χ in the 12-ID metadata, Couette geometry, a
      first real sample, the sasmodels `Slit2D` answer.

**Small, when convenient (no phase)**
- [ ] Aida: a dedicated `aida mcp add-anisa` helper and a skill file (Phase 8 leftover, §8).
- [ ] Launch Anisa from pyIrena: needs a plugin hook in pyIrena first (Phase 9 leftover, §8).
- [ ] Promote the pyIrena internals Anisa uses to public pyIrena API (§13; review
      2026-12-24 §6.4).
- [ ] Intersphinx links to the pyIrena / Bernardyn docs where useful (§13.4).
- [ ] Optional write-back of `entry/anisa_results` into the source data files (§6 item 2).
- [ ] Save the Monte-Carlo standard errors in the results file too (today `params_std` holds
      the covariance errors and `fit` only the number of MC runs).

**Only if it becomes a problem (performance)**
- [ ] Cache by contrast for formula 4c (§13.1).
- [ ] Fingerprint cache for reloading large HDF5 sets (§13.1).

**Research phases (§8)**
- [ ] Phase 10: 2D detector images (§10).
- [ ] Phase 11: slit-smeared anisotropic data (§11).
- [ ] Phase 12: microstructure visualisation (§14); it brings the adaptive grid for
      `OrientationDistribution.density()` (§13.1) and the open choices of §14 item 4.

**Before 1.0**
- [ ] Freeze the Python API (`anisa.api`, `anisa.core` public names) and say so in the docs;
      the file formats are already stable (project schema 2, results format 3).

---

## 1. Goals and non-goals

**Goals for the first testable release (Phases 1–6)**
- Same physics and same parameters as Igor AnisoSAS (formulas 4a/4b/4c, size distributions,
  orientation distributions, interference, surface area, fitting, azimuthal anisotropy).
- Data input identical to pyIrena (NXcanSAS HDF5 and ASCII through `pyirena.io`).
- A pyIrena-style GUI the user can test end to end with real data.
- Calculation fast enough that "update automatically" is usable for 10–15 directions.

**Later**
- Command line and JSON batch runs, MCP server for agents (Aida).
- Bernardyn package export, launching from pyIrena.
- 3D visualisation of the fitted microstructure: particle shapes and orientation maps (§14).
- Direct modelling of 2D detector images.

**Data:** desmeared (pinhole-like) 1D cuts only for now. On USAXS that means 2D-collimated
USAXS, which is planned to return. Slit-smeared anisotropic data is a research item (§11); it
would make the package much more useful.

**Not planned:** multiple-scattering (MSANS) analysis. Allen's notes leave it unfinished.

---

## 2. What the Igor code does (physics to keep; bugs are fixed, see §2.8)

Source: `Igor source/ASAS_*.ipf` (v1.1–1.2, 2005/2017). Theory: `Igor source/Theory AnisoSAS.pdf`.
Igor package folder: `root:Packages:AnisoSAS`.

### 2.1 Geometry
- Sample frame: z = substrate normal **n**. A direction is (α polar from z, ω azimuth from x).
- Each *population* is a set of axially symmetric spheroids with radii R₀, R₀, βR₀ (β<1 oblate,
  β>1 prolate). Their symmetry axes follow an orientation distribution P(α,ω) = p(α)·b(ω).
- Each *direction* (data set) is one 1D cut I(Q) with Q along (α_Q, ω_Q) in the sample frame
  (degrees in the GUI). Q is assumed to lie in the sample plane; Allen ignores the φs/2 tilt.
- cos η = X = cos ω_Q cos ω sin α_Q sin α + sin ω_Q sin ω sin α_Q sin α + cos α_Q cos α   (eq. 1)

### 2.2 Orientational average (eq. 3) — `ASAS_CalcIntOf1Scatterer`
dσ/dΩ(Q) = Σ_α Σ_ω b(ω) p(α) sin α · F(Q, X(α,ω)) · Δω Δα
- **Grid:**
  - α = 0…π/2 in `IntegrationStepsInAlpha` steps (default 90, so 91 points with both ends).
  - ω = 0…2π in `IntegrationStepsInOmega` steps (default 200, so 201 points with both ends).
  - Plain rectangle sum with both endpoints included, so ω = 0 and 2π are counted twice.
- **p(α):** a wave of `PAlphaSteps` points (default 100) spanning 0…π/2, read by linear
  interpolation. Normalised so ∫p(α) sin α dα = 1, using a trapezoid on a 500× oversampled copy.
- **b(ω):** a wave of `BOmegaSteps` points spanning 0…2π, read by linear interpolation.
  Normalised so ∫b dω = 1 (trapezoid `area`).
- **Parametric forms** (when "Use parameters" is checked; Par1 in degrees):
  - p(α) = Par3 + |cos(α − Par1)|^Par2
  - b(ω) = Par3 + |cos((ω − Par1)/2)|^Par2
  - Otherwise the user edits the table of bin values directly.
- **Lookup table for F(Q,X).** F is not evaluated at every grid point. Instead:
  1. Build a table over X ∈ [−1, 1] with N = floor(16·(1 + |Q R₀ (β−1)|/π)) points.
     If N > 400, N is set to 300 (but 300 < N ≤ 400 is kept).
  2. Smooth it with Igor `Smooth max(2, floor(N/10))`: that many passes of the [1,2,1]/4
     binomial filter with "bounce" end handling (Igor default, confirmed in the WaveMetrics docs).
  3. Read it by linear interpolation at X(α,ω).

### 2.3 Single-particle cross-section F(Q,X) — `UseOfFormula4`
Here K(β,X) = √(1 + (β²−1)X²), k = 2π/λ, and ν₀ = 2R₀Δρλ (Δρ in cm⁻², converted with 1e-16).
1. **4c — diffraction limit (default, fastest), with size distribution:**
   F = Σᵢ cᵢ Vᵢ² Δρ² (9π/2)[J₃/₂(QRᵢK)/(QRᵢK)^{3/2}]² / Σᵢ cᵢ,  with cᵢ = wᵢ V₀/Vᵢ.
   - The bracket is exactly the sphere amplitude [3(sin x − x cos x)/x³]², so Python uses the
     closed form.
   - **λ drops out of 4c entirely.**
   - Triangular distribution (default): 9 radii Rᵢ = R₀(1 + i·FWHM/4) for i = −4…4, with
     weights wᵢ = 0.2 − 0.04|i|.
   - "Gauss" distribution: an odd number of bins (`GaussSDNumBins`), step 1.5·R₀·GaussSDFWHM/N,
     weight exp(−(R−R₀)²/(R₀·GaussSDFWHM)²). The "FWHM" is really the 1/e half-width, and the
     range is truncated at ±0.75 of it (fixed in Anisa, §2.8).
2. **4a — full integral with refraction:**
   f = i k R₀² K ∫₀¹ J₀(QR₀Kξ)(1 − exp[iβν₀√(1−ξ²)/K]) ξ dξ, and F = |f|².
   The ξ grid has floor(20·QR₀K/6.2 + 40) points, integrated by trapezoid. No size distribution.
3. **4b — infinite series with refraction:**
   Σₘ (iβν₀/K)ᵐ 2^{m/2} Γ(1+m/2) J_{1+m/2}(x)/x^{1+m/2}, summed up to m = 328. Convergence
   (1e-3) is checked every 4 terms. No size distribution.

   **Anisa deviates here on purpose:** formulas 4a and 4b are also summed over the size
   distribution (direct sum over radius classes, `Engine._band_classes`), so every formula
   accepts every population. A monodisperse population gives Igor's case exactly.

### 2.4 Population and direction totals — `ASAS_CalcOnePopDir`, `ASAS_CalcAllIntensities`
- **Units:** V₀ = 4/3 π β R₀³ [Å³], N = 1e24·φ/V₀ [cm⁻³], and I_pop = F·N·1e-16 [cm⁻¹].
- **Optional interference:** I_pop /= (1 + Pack · 3(sin Qη − Qη cos Qη)/(Qη)³)
  (the Irena/Unified form).
- **Direction total:** I_dir(Q) = Σ_pop I_pop(Q).
- **Background** is subtracted from the data, never added to the model, and never fitted.
- **Surface area** per population: S = 4πβχR₀² · φ/V₀ · 1e8 [cm²/cm³], with the spheroid χ(β)
  factor.
- **Caching:** a population is recomputed only if its inputs changed (a string compare of every
  5th point). Changes to volume fraction alone are applied by rescaling.

### 2.5 Fitting — `ASAS_FitModelToData`
- All directions are concatenated into one vector and fitted with Igor `FuncFit`
  (Levenberg–Marquardt), weights 1/σ, box constraints from Min/Max.
- **Fittable per population:** VolumeFraction, Radius, PAlphaPar1–3, BOmegaPar1–3, InterfETA,
  InterfPack.
- **Not fittable:** β, Δρ, background, and distributions entered as tables.
- "Reverse fit" restores the pre-fit values. χ² is reported per direction and in total (χ²/N).

### 2.6 Anisotropy (azimuthal) tool — `ASAS_IntAnisotropy.ipf`
- Three fixed sample orientations (X, Y, Z), each with up to 6 Q values:
  - X: α_Q fixed (`Ani1_AlphaFixed`), ω_Q swept 0…360° (`NumberOmegaPoints`, default 32).
  - Y and Z: ω_Q fixed (0° and 90°), α_Q swept 0…360° (`NumberAlphaPoints`, default 32).
- The model is shown on polar plots. Experimental I(angle) can be overlaid, optionally rescaled
  to the model maximum.

### 2.7 Inputs
- USAXS desmeared data (`DSM_Int/Qvec/Error`) or multiple-scattering-corrected data (`M_DSM_*`)
  from Igor folders.
- The wavelength is read from the wave note of direction 1.
- No slit smearing in the model.
- **Hard limits:** 6 directions, 5 populations, and for anisotropy 6 Q values × 3 orientations.

### 2.8 Issues found in the Igor code — all fixed in Anisa (decision 2026-11-04)
Anisa keeps Igor's physics and parameters, but not its bugs or ad hoc numerics. With the same
parameters, Anisa results can therefore differ from Igor.

| # | Where | Igor behaviour | Anisa |
|---|---|---|---|
| 1 | `ASAS_FitCreateParametersWvs` | Uses `Pop1_UsePAlphaParam` / `Pop1_UseBOmegaParam` for *every* population | Each population uses its own flags (Phase 3) |
| 2 | `ASAS_CalcOneMterm`, theory eq. 4b | Formula 4b reads `GammWv`, but the line creating it is commented out in `ASAS_Initialize`, so 4b cannot run. **Also, the series itself is wrong**: Allen's printed (4b) and the Igor code lack the `1/m!` that follows from expanding `1 - exp(i y)` in (4a) (Sonine's finite integral). Without it the series is off by ~10 % at ν₀ = 0.24 and diverges for c = βν₀/K > 1 | Series with the `1/m!`, equal to 4a to ~1e-12 (`tests/test_formfactor.py`); entries with c > 10 fall back to 4a, where the terms cancel catastrophically |
| 3 | `ASAS_CalcIntOf1Scatterer` | Lookup-table size from a heuristic; N>400 becomes 300, but 300<N≤400 is kept | K grid with `points_per_period` nodes per 2π of form-factor phase, cubic binning (error ∝ nodes⁻⁴); the orientation grid is refined to resolve the same phase |
| 4 | 4c size distribution | Normalising by Σcᵢ gives I = φ Σwᵢ Vᵢ Fᵢ / (V₀ Σ wᵢ/Vᵢ), which does not conserve volume fraction for broad distributions | Volume-weighted: I = 1e8 φ Δρ² Σ vᵢ Vᵢ ⟨A²⟩ with Σ vᵢ = 1, for every distribution |
| 5 | Lookup smoothing | Binomial smoothing over X averages away oscillations (hidden polydispersity) | No smoothing; polydispersity comes only from the explicit size distribution |
| 6 | Size distributions | Triangle of 9 points, or a "Gauss" whose FWHM is the 1/e half-width, truncated at ±0.75 of it | Irena distributions from `pyirena.core.distributions` (Gauss, log-normal, Schulz–Zimm, LSW, Ardell) with Irena parameter names. **The triangular distribution is dropped** (it was an ad hoc 9-point sum, not a distribution users chose for its shape); say so if you want it back |
| 7 | Background | Subtracted from data, not fitted | Part of the model, fittable (Phase 3) |
| 8 | `ASAS_Initialize` | `RadiusMax` defaults to 1000, the same as Radius (the comment says 10000) | Sensible defaults (`DEFAULT_LIMITS`) |
| 9 | Integration | Rectangle sum including both ω endpoints (0 and 2π); α, ω steps fixed by the user (90, 200) | ω: periodic mid-point rule. α: Gauss–Legendre in cos α (exact for the sin α measure). Weights normalised on the grid (Σ W = 1 exactly). Grid sizes are lower bounds, raised automatically (items 3 and 11) |
| 10 | Size integration (found in Phase 1) | n/a in Igor (9 or ≤51 points). Irena's *equal-probability* radius grid, if reused as a quadrature, converges only to first order: with 25 classes a polydisperse sphere population was wrong by up to 50 % at high Q, and by 1 % even with 400 | Uniform mid-point grid in R (spectral on smooth distributions); class count raised with Q (Nyquist rule), default minimum `n_bins` = 100; formula 4c + size distribution uses a convolution in ln(R K), see §3 |
| 11 | Orientation resolution (found in Phase 1) | The weights are normalised on the grid, so a peak narrower than the node spacing silently becomes a broader one (par2 = 20000 at the pole was ~7× too wide with 64 nodes). Igor's fixed 90 α-steps have the same limit | `AngularDistribution.required_nodes`: α ≈ 14√par2 at the pole (Gauss–Legendre is sparsest there), ≈ 3√par2/sin α₀ off the pole, ω ≈ 3√par2, tables 16 per bin. Checked in `tests/test_orientation_resolution.py` |

**Consequence for users of the Igor version:** with a narrow size distribution, Anisa shows
form-factor oscillations that Igor's smoothing (item 5) removed. Refitting old Igor results may
need a broader size distribution. Document this in the user docs.

---

## 3. Where the time goes, and how Anisa avoids it

**Igor's cost:** for every direction × population × Q point, Igor builds a form-factor lookup
table and then interpolates it at all 91 × 201 = 18,291 (α,ω) grid points. With 6 directions,
3 populations and 300 Q points, that is ~10⁸ interpolations per model evaluation, repeated for
every Jacobian column of a fit.

**What can be computed once instead of per Q point:**
- **The X grid and the weights.** X(α,ω) and W(α,ω) = p(α)b(ω) sin α ΔαΔω do not depend on Q.
  Per direction, W can be binned once onto a fixed X grid, so each Q point costs a short dot
  product.
- **The 4c form factor.** It depends on Q and X only through Q·K(β,X), with a closed form for
  every radius in the size distribution. It is cheap to evaluate directly on a fine X grid.
- **The 4a/4b form factor.** It depends on Q, R₀, β, ν₀ and X, but **not on the direction**.
  It can be computed once per population and shared by all directions with the same Q grid.

**Implemented in Phase 1** (`anisa/core/engine.py`), in the order of their effect:
1. **K binning.** The cross section depends on the orientation only through K, so the
   orientation weights are binned once onto K nodes (cubic rule) and each Q point costs one short
   dot product. A cubic rule reaches the accuracy of a linear one with ~4× fewer nodes.
2. **Log-space convolution** (4c with a size distribution). The 4c cross section depends on
   radius and orientation only through R·K, so with u = ln(R K) the two densities convolve and
   `I(Q) = Σ ρ(u) A²(Q eᵘ)`: n_R + n_K evaluations per Q instead of n_R · n_K.
3. **Q bands** (factor 4 in Q): each band is computed at the resolution its own largest Q needs,
   so low Q does not pay for high-Q resolution.
4. **Caching** with single-flight computation: weights per population, cos η per direction,
   intensity shape per (direction, population, settings). Volume fraction and interference are
   applied afterwards, so a change in either recomputes nothing. Grid sizes are quantised so a
   fit that nudges a radius keeps hitting the cache.
5. **Threads** (`ThreadPoolExecutor`) over independent (direction × population) tasks.
   Gauss–Legendre nodes come from `scipy.special.roots_legendre` (6× faster than numpy's at
   n ≈ 1000) and are cached.

**Accuracy** (`benchmarks/convergence.py`, `tests/test_engine.py`): against an independent
brute-force orientation sum, the defaults give a worst-point relative error ≤ 2e-4 and a median
≤ 1.5e-5 over 18 shape/size/sharpness cases. The ~1e-4 plateau is the reference's own limit (it
moves by 3e-4 when its grid is doubled). Isotropic averages agree with an independent
4000-node quadrature to 1e-4, and with `pyirena.core.form_factors.spheroid_ff` to 2e-3 (that
function uses 50 nodes). Polydisperse spheres agree with scipy quadrature to 1e-4.

**Measured speed** (`benchmarks/performance.py`; the development Mac, Apple M5 Max with 18
cores and 64 GB, far faster than a typical user computer; formula 4c, 300 Q points,
defaults). Other machines, with peak memory, fit and Monte-Carlo times, are collected in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md) (`python -m anisa.benchmark`):

| Scenario | Cold | Cached |
|---|---|---|
| 1 direction × 1 population, monodisperse | 2 ms | 0.01 ms |
| 1 × 1, Gauss size distribution | 6 ms | 0.05 ms |
| 6 × 3, Gauss, typical sizes (R = 200–520 Å) | 58 ms | 0.7 ms |
| **15 × 5, Gauss, typical sizes** | **340 ms** (720 ms on 1 thread) | 1.9 ms |
| 15 × 5, monodisperse, large sizes (R up to 2100 Å, Q to 0.1) | 400 ms | 1.8 ms |
| 15 × 5, Gauss, large sizes (orientation grids of ~1.4 M nodes) | 940 ms (2.3 s on 1 thread) | 2.0 ms |
| 15 × 5 Gauss, after changing one volume fraction | | 2.3 ms |

Both targets below are met. The large-size case is close to the limit: its cost is the
orientation grid, which grows as (Q R |β − 1|)², and it scales on a few threads only (it is
memory-bound), so a machine with fewer cores will be slower there. The Igor time for the same
cases is the baseline still to be recorded (§13).

**Not done, on purpose:**
- **Numba** is not used anywhere in the pyIrena family and would be a new dependency. Consider
  it only if a later benchmark falls short, and ask first.
- **`ProcessPoolExecutor`** (spawn, BLAS pinned, as in `pyirena/core/modeling.py`) is for
  Monte-Carlo uncertainty runs (Phase 3) and later 2D images (§10).
- **Fit Jacobian:** each fitted parameter belongs to one population, so a finite-difference
  column recomputes only that population; the cache already provides this (Phase 3).

**Performance targets** (formula 4c, default grids), both met:
- 1 direction × 1 population × 300 Q points: ≤ 10 ms.
- 15 directions × 5 populations: < 1 s per full model evaluation, so auto-update stays usable.

---

## 4. Architecture

Flat package, house layering: `core` (numpy/scipy only) ← `io` ← `api` ← {`gui`, `cli`, `mcp`}.
No Qt or matplotlib below `gui`.

```
anisa/
  core/
    geometry.py      X(α,ω), integration grids, lab↔sample frame (needed for §10 and §11)
    orientation.py   p(α), b(ω): parametric / table modes, normalised on the integration grid
    formfactor.py    formulas 4a, 4b, 4c; size distributions via pyirena.core.distributions
    engine.py        orientational average, per-population cache, parallel execution
    model.py         dataclasses: Direction, Population, Parameter, CalcSettings, AnisaModel
    fitting.py       scipy least_squares (TRF, bounds), χ², revert, Monte-Carlo uncertainty
    derived.py       surface area, number density, scatterer volume
    anisotropy.py    azimuthal profiles I(angle) at fixed Q
  io/
    data.py          load directions via pyirena.io (discover_scattering / load_scattering)
    project.py       JSON project/config: to_dict / from_dict with defaults for every field
    results.py       HDF5 results writer/reader (format: §6)
  api/               JSON-serialisable functions shared by CLI and MCP (Phase 7)
  cli.py             `anisa` command (argparse, no new dependency) (Phase 7)
  mcp/server.py      FastMCP server `anisa-mcp`, tools prefixed `anisa_` (Phase 8)
  demo.py            synthetic multi-direction data with known parameters (testing without data)
  gui/
    _qt.py           the single PySide6 import point (no PyQt6 fallback, per house standard)
    app.py           `anisa-gui` entry point
    main_window.py   splitter: controls left, graph tabs right
    directions.py    directions table widget
    populations.py   population tabs and parameter grid
    orientation_editor.py  p(α)/b(ω) editor (parametric or table) with preview plot
    anisotropy_tab.py      azimuthal / polar plots
    workers.py       QThread workers for calculate / fit, with progress and cancel
tests/
```

### 4.1 Model and JSON configuration
One data model, used by the GUI, the CLI and MCP, and saved as both project JSON and an HDF5
attribute. JSON keys are snake_case; GUI labels keep the Igor names users know. The full mapping
table goes in `docs/parameters.md`.

| JSON key | Igor name | Unit |
|---|---|---|
| `directions[i].alpha_q`, `.omega_q` | `DirN_AlphaQ`, `DirN_OmegaQ` | deg |
| `directions[i].background` (+ `fit`, `limits`) | `DirN_Background` (not fittable in Igor) | cm⁻¹ |
| `directions[i].q_min`, `.q_max` | cursors on the Igor graph (`DirN_MaskWave`) | Å⁻¹ |
| `directions[i].source` {`path`, `internal_path`, `variant`, `fingerprint`, `q_unit`, `error_fraction`} | `DirN_DataFolderName`, `DirN_IntWvName` … | |
| `populations[j].radius` | `PopN_Radius` | Å |
| `populations[j].volume_fraction` | `PopN_VolumeFraction` | — |
| `populations[j].beta` | `PopN_Beta` (aspect ratio) | — |
| `populations[j].delta_rho` | `PopN_DeltaRho` | cm⁻² |
| `populations[j].size_dist` {`type`, Irena distribution parameters, `n_bins`} | `PopN_UseTriangularDist`, `_FWHM`, `_GaussSDFWHM`, `_GaussSDNumBins` (replaced by the Irena set, §2.8) | — |
| `populations[j].alpha_dist` {`mode`, `n_bins`, `par1..3`, `table`} | `PopN_UsePAlphaParam`, `_PAlphaSteps`, `_PAlphaPar1..3`, `_AlphaDist` | deg for par1 |
| `populations[j].omega_dist` {…} | `PopN_UseBOmegaParam`, `_BOmegaSteps`, `_BOmegaPar1..3`, `_OmegaDist` | deg for par1 |
| `populations[j].interference`, `eta`, `pack` | `PopN_UseInterference`, `_InterfETA`, `_InterfPack` | Å, — |
| `settings.formula` = `4c`/`4a`/`4b` | `UseOfFormula4` = 1/2/3 | — |
| `settings.n_alpha_steps`, `n_omega_steps` | `IntegrationStepsInAlpha/Omega` | — |
| `settings.wavelength` | `Wavelength` | Å |

Every fittable value is `{value, fit, min, max}`. Lists of directions and populations have no
length limit.

### 4.2 Reuse from pyIrena (confirmed in pyIrena 1.2.1)
| Need | pyIrena piece | Notes |
|---|---|---|
| Find and read data | `pyirena.io.discover_scattering`, `load_scattering` → `ScatteringRecord` (q, I, σ, dQ, units, metadata, sha256 fingerprint) | Public, Qt-free, built for companion apps (Bernardyn uses it) |
| File list filter / sort / types | `pyirena.gui.file_filter.make_file_matcher`, `pyirena.core.file_sorting`, `pyirena.core.file_types` | Same behaviour as the pyIrena Data Selector |
| Load one file in a panel | `pyirena.gui.data_loading.DataFileLoaderRow` (signal `data_loaded`) | Internal widget; see note below |
| Log-log plots, cursors, export | `pyirena.gui.sas_plot.make_sas_plot`, `plot_iq_data`, `plot_iq_model`, `make_cursors` | pyqtgraph |
| Saving settings into HDF5 | `pyirena.io.setup_config.write_setup_config` / `read_setup_config` | JSON envelope attribute |
| Fit-quality block | `pyirena.core.fit_metrics.fit_quality_metrics` + `pyirena.io.nxcansas_fit_quality.write_fit_quality` | Same `fit_quality/` group as the other tools |
| Size distributions | `pyirena.core.distributions` (`pdf`, `cdf`, `generate_radius_grid`; Gauss, log-normal, Schulz–Zimm, LSW, Ardell) | Same parameters as Irena Modeling |
| Cross-check of the physics | `pyirena.core.form_factors.spheroid_ff` (Gauss–Legendre orientation average) | The isotropic limit must match it |

**Policy (decision 2026-11-04): reuse pyIrena as much as possible.** The GUI widgets and
`sas_plot` are internal to pyIrena, not documented API, so pin `pyirena>=1.2.1,<2`. When Anisa
needs a pyIrena piece that is not public, promote it to documented public API in pyIrena (as
`pyirena.io.scattering` was for Bernardyn) rather than copy it. Those changes go to the pyIrena
repository as separate, coordinated commits.

---

### 4.3 Data input and project files (Phase 2)

- **Reading** goes only through `pyirena.io.discover_scattering` / `load_scattering`
  (`anisa/io/data.py`): NXcanSAS, simple HDF5 and text, never modified. A curve without an
  uncertainty gets `error_fraction × I` (pyIrena's 5 % default). Q is sorted ascending. A
  slit-smeared curve loads with a warning (§11); a non-cm⁻¹ intensity unit warns. A file with
  several curves needs `internal_path` (the GUI will offer pyIrena's picker).
- **Fit mask** (`Direction.fit_mask`): finite Q and I, Q > 0, finite uncertainty > 0, and
  `q_min ≤ Q ≤ q_max`. Igor marked the range with cursors; here it is two numbers per direction.
- **Fingerprint** is a SHA-256 of the file *content* (pyIrena's is path + size + mtime, which
  changes when a file is copied). A changed file loads with a warning; a missing file warns and
  the project still opens with that direction empty.
- **Project file** (`anisa/io/project.py`, `*.anisa.json`): `{"_anisa_project": {format,
  schema_version, saved_by, saved_at}, "model": …}`. Settings and data *references* only; the
  arrays stay in the data files. Paths are stored relative to the project (a project folder can
  be moved or shared) with the absolute path as a fallback (the project file alone can be moved).
  Written atomically with the user's umask permissions. Older and newer files load (defaults
  for missing fields; a newer schema warns).
- **Wavelength** for formulas 4a/4b is read from `entry/instrument/wavelength` of an HDF5 file
  when present (`find_wavelength`); the GUI will pre-fill it.
- **Synthetic data** (`python -m anisa.demo FOLDER`): Allen's thermal-spray example (cracks
  perpendicular to the substrate, pores parallel to it, spherical voids with a size
  distribution) along four directions, with noise equal to the stored uncertainty. Writes
  NXcanSAS or text files, `demo.anisa.json` (truth) and `demo_start.anisa.json` (perturbed
  start with fit flags set, for the Phase 3 round-trip test).

---

### 4.4 Fitting (Phase 3)

`anisa.core.fitting` (`fit`, `revert`, `goodness_of_fit`, `monte_carlo`):

- **Residuals** `(I_data − I_model)/σ` over the fit mask of every direction that is `use`d and
  has data, concatenated; `scipy.optimize.least_squares` (TRF, box constraints, `x_scale="jac"`).
- **Parameters** are those with `fit` set, per population and direction, and only where they
  apply (orientation parameters of a table distribution and `eta`/`pack` without interference
  are skipped). Each population uses its own flags (Igor bug #1). β and the background are
  fittable; Δρ is not (degenerate with the volume fraction in 4c).
- **Finite differences** use a relative step of 1e-3: the model's discretisation leaves ~1e-6
  noise that scipy's default step (~1e-8) would amplify. Only the population whose parameter
  moved is recomputed.
- **Uncertainty:** covariance `(JᵀJ)⁻¹ · χ²/dof` (so it does not depend on the absolute scale of
  σ), flagged where a parameter sits on a limit; `monte_carlo` refits data re-drawn within σ in
  worker processes (spawn, BLAS pinned) with a serial fallback.
- **Progress and cancel** callbacks after every evaluation; cancelling returns the best
  parameters so far. A failure leaves the model at its start values. `revert` = Igor's
  "Reverse fit". `goodness_of_fit` gives χ² per direction as Igor's `ASAS_CalcChiSquare` did.

---

## 5. GUI (priority)

Mirrors the pyIrena panel layout. A horizontal `QSplitter` holds a scrollable control column on
the left (≈ 400–460 px) and graph tabs on the right. Settings persist as JSON (pyIrena contract:
`save_state()` / `load_state()` / `_collect_state()` / `_apply_state()`), in `~/.anisa/`.

**Left column, top to bottom**
1. Title, help button, and a File menu: New / Open / Save project (JSON).
2. **Directions table**, unlimited rows. Columns: use ✓ | data (file : dataset) | α_Q° | ω_Q° |
   background | fit bkg | Q min | Q max | colour.
   - Buttons: Add files… (multi-select and drag-and-drop; HDF5 files with several datasets get
     the pyIrena picker), Remove, Duplicate, Up/Down.
   - Wavelength field, filled from file metadata when present. It only matters for 4a/4b.
3. **Populations**, as a tab per population with "+" to add and ✕ to remove (unlimited). Each tab:
   - Δρ, β, and the size distribution (the Irena set: Gauss, log-normal, Schulz–Zimm, LSW,
     Ardell, with Irena parameter names; Igor's triangle is dropped, §2.8 item 6).
   - A parameter grid with columns `Fit? | Parameter | Value | min | max | ± std` for Radius,
     Volume fraction, P-alpha par 1–3, B-omega par 1–3, interference η and Pack.
   - Orientation distributions: "use parameters" or "table", an Edit table… dialog, and a small
     live preview of p(α) and b(ω).
   - Derived values: scatterer volume, number density, surface area (cm²/cm³).
4. **Calculation settings:** formula 4c / 4a / 4b, α steps, ω steps, number of threads.
5. **Actions:** Calculate, Fit, Revert fit, ☐ Update automatically, ☐ Show single populations,
   Save results, Export…; a status line with χ² and calculation time.

**Right side, tabs**
- **I(Q):** log-log plot of all directions (one colour each), model lines, optional dashed lines
  per population, Q-range cursors, and a residuals plot underneath.
- **Orientation:** p(α) and b(ω) for one or all populations (the Igor "probability graph").
- **Anisotropy:** any number of azimuthal scans (not fixed X/Y/Z with ≤ 6 Q).
  - Each scan is either "α_Q fixed, sweep ω_Q" or "ω_Q fixed, sweep α_Q", with a list of Q values
    and a number of points.
  - Shown as linear I(angle) plots and as polar plots drawn in pyqtgraph.
  - Experimental I(angle) can be overlaid, optionally scaled to the model.
- **Microstructure** (later, Phase 12, §14): 3D particle shape and orientation map per population.

Calculations and fits run in a `QThread` worker with progress and cancel, so the window stays
responsive. Igor's "Reverse fit" becomes "Revert fit", with the same behaviour.

**Testing without data:** `anisa.demo` writes synthetic NXcanSAS files for several directions
from known parameters (with noise). The GUI can then be checked end to end, and a fit must
recover the parameters, before real data is available.

### 5.1 As built (Phase 4)

`anisa-gui [project.anisa.json]` (or `python -m anisa.gui`). Modules in `anisa/gui/`:
`main_window` (window, menus, workflow), `directions_panel` (table + settings), `population_editor`
(tabs, orientation table dialog), `plots` (I(Q) + residuals, orientation distributions),
`widgets` (number field, parameter grid), `workers` (threads), `state` (recent files, layout).

- **Left:** "? Help", directions table (use, label, α_Q, ω_Q, background, fit bkg, Q min/max,
  points used), a collapsible settings box, population tabs (add / duplicate / remove, any
  number), then pyIrena's control-column layout (harmonised 2026-12-30, review §6): *Update
  automatically* (off by default) and *Show single populations*; *Graph Model*, *Fit* (a red
  *Cancel* while it runs), *Fix limits?*, *No limits?*; the *Fit Results* box (χ², χ²/dof,
  DOF); *Revert back*, *Store in File*, *Load Setup from File…*; *Save Project*, *Reset to
  Defaults*; *Passes*, *cores*, *Calc. Uncertainty (MC)*; a progress bar.
- **Right:** I(Q) with all directions in their own colour (hollow symbols = outside the Q range),
  model lines, dashed lines for the selected population, pyIrena's rescaled residuals r′ below,
  fit-range cursors (dragging one sets the Q range of the selected direction), the fit status
  under the graph; an Orientation tab (p(α), b(ω) of every population); a Log tab with
  fit reports. Plots come from pyIrena's `make_sas_plot`, so they have its R = π/Q axis, export
  menu and zoom preservation.
- **Workflow:** *Add data…* (or drag files in) → set α_Q, ω_Q of each direction → set population
  parameters and tick *Fit?* → *Fit*. *File → Create demo data…* writes the synthetic data set and
  opens a perturbed start so every feature can be tried without data.
- **Threads:** calculations and fits run on a snapshot of the model in a `QThread`; the editing
  panels are disabled during a fit; with "Update automatically" on, the model refreshes after
  each edit (120 ms debounce).
- **Anisotropy tab (Phase 5):** see §5.2.
- **Not yet in the GUI:** saving results to HDF5 (Phase 6), the 3D microstructure views (Phase 12). Errors of directions' backgrounds appear in
  the fit report in the Log tab, not next to the table.

### 5.2 Anisotropy tab (Phase 5)

`anisa.core.anisotropy` (`AnisotropyScan`, `calculate_scan`, `measured_points`), tab
`anisa/gui/anisotropy_tab.py`.

- A **scan** sweeps ω_Q over 0–360° at fixed α_Q, or α_Q at fixed ω_Q, at any number of fixed |Q|
  values. Igor's X, Y and Z orientations are the scans (ω sweep, α_Q fixed), (α sweep, ω_Q = 0)
  and (α sweep, ω_Q = 90°); any number of scans, Q values and points are allowed (Igor: 3 × 6 and
  32 points). Scans are saved in the project.
- **Views:** polar plots (one per Q, the first six) and I(angle) on a log axis; optional dashed
  lines per population.
- **Measured overlay without a new file format.** A measured direction is a cut along
  (α_Q, ω_Q), so the cuts of a data set sample I(angle) at fixed Q wherever they lie on a scan
  path (within 1°). Each loaded direction is interpolated at the scan's Q (log-log), its
  background subtracted, and drawn at its angle and, since I(Q) = I(−Q), at the opposite
  direction. Igor needed separately prepared azimuthal profiles for this.
- The scan is computed in a background job only while the tab is visible (about one engine call
  per angle), and again after any edit, fit or revert. The first scan (through the sample normal,
  where textured samples show their anisotropy) is created automatically when data are loaded.
- **Checks** (`tests/test_anisotropy.py`): an axially symmetric sample is flat in ω; I(angle) =
  I(angle + 180°); a scan point equals a direct engine evaluation of the same direction; and the
  model passes through the measured cuts at their angles within the noise.

---

## 6. Saving results (format approved 2026-11-04)

A fit spans several data files (one per direction), so pyIrena's "one `entry/<tool>_results`
group per data file" does not map one-to-one.

**Proposal**
1. **Primary:** one self-contained results file, `<name>.anisa.h5`, in NXcanSAS form:
   - **One `SASentry` per direction** (`dir01`, `dir02`, …). Each holds the fitted data
     (Q, I, Idev, Qdev), α_Q and ω_Q, the source file and dataset path with its sha256
     fingerprint, and an `anisa_results` (NXprocess) group with `I_model`, the per-population
     curves, residuals and background.
   - **One `anisa` NXentry** holding the shared results: `params/<name>` with `limit_low` /
     `limit_high` (pyIrena convention), `params_std/`, `derived/` (surface areas, number
     densities), the orientation distributions, `fit_quality/` (pyIrena helper), and the full
     configuration as a JSON attribute (pyIrena `write_setup_config` envelope).
   - Any NXcanSAS reader (pyIrena Data Explorer, Bernardyn via `pyirena.io`) can open each
     direction's data. "Open project" restores the whole session from the file.
2. **Optional:** also write `entry/anisa_results` back into each source file, so pyIrena's
   per-file tools see the model next to the data. Off by default.
3. **Project JSON** (no arrays, just paths and fingerprints) for quick save/load and for the CLI.
4. **Bernardyn package** (Phase 9): write data plus model curves for all directions as
   `scattering_curve_v1` datasets through Bernardyn's `save_package`, or through the headless
   `create_plot` once Bernardyn can read `anisa` results. Bernardyn's result reader currently
   accepts only six hard-coded pyIrena analyses. Bernardyn stays an optional import, not a
   dependency.

Group and dataset names are frozen once released, and `from_dict()` supplies defaults for every
field.

**Format 3 (0.1.0, decision 2027-01-01).** `/entry` is a plain `NXentry` container: it holds no
SASdata, so it carries neither `canSAS_class` nor a `definition` (0.0.1 files had
`canSAS_class = SASentry` and `definition = NXsas` there, which a strict validator rejects). Only
the `dirNN` subentries are SAS entries (`NXsubentry`, `canSAS_class = SASentry`,
`definition = NXcanSAS`). `.anisa.h5` files are not meant for generic SAS packages as a whole;
pyIrena still finds each direction. `/anisa/fit` gains `covariance` (N × N) and
`covariance_parameters`; `read_summary`, `anisa.api.summary` and the MCP tool report the
covariance and correlation matrices. Older files open unchanged.

---

## 7. Command line, JSON batch, MCP (after the GUI)

- **Batch pattern:** config JSON → `anisa.api` → results HDF5, as in `pyirena.batch`.
  - Commands: `anisa calc config.json`, `anisa fit config.json [--mc N]`,
    `anisa anisotropy config.json`.
  - The config is the same JSON the GUI saves.
- **`anisa.api`:** functions that take and return only JSON-serialisable values (paths, numbers,
  lists). Both the CLI and MCP call these.
- **MCP:** `anisa-mcp` (FastMCP, `mcp>=1.0,<2.0` like pyIrena and Bernardyn), stdio, tools
  prefixed `anisa_`. Data access limited to a root folder, as with `PYIRENA_DATA_ROOT`.
  Registered in Aida with `aida mcp server add anisa --command …`; a dedicated
  `aida mcp add-anisa` helper can follow.

---

## 8. Phases

| Phase | Content | Done when |
|---|---|---|
| **0** ✅ | Repository, packaging, environment, CI skeleton, this plan | `conda env create` works; `import anisa`, ruff and pytest pass |
| **1** ✅ | Core engine: geometry (sample frame now, lab frame designed in), orientation, 4a/4b/4c, Irena size distributions, interference, totals, surface area; caching; threads | Validation §9 items 1–4 pass (165 tests); benchmarks recorded in §3 |
| **2** ✅ | Data I/O through `pyirena.io`; project JSON round trip; `anisa.demo` synthetic data | Load real and synthetic files; JSON save/load is lossless (204 tests) |
| **3** ✅ | Fitting: least_squares with bounds, fittable background, revert, χ² per direction, Monte-Carlo uncertainty | Synthetic round trip recovers parameters (227 tests) |
| **4** ✅ | GUI: main window, directions, populations, settings, I(Q) and orientation tabs, workers | Jan can load data, calculate and fit interactively (255 tests) |
| **5** ✅ | Anisotropy tab (azimuthal and polar, measured overlay) | Igor's X/Y/Z scans are reproducible as special cases (290 tests) |
| **6** ✅ | Results HDF5 (§6) | Save, reopen, and read the data in pyIrena (318 tests); write-back into source files (§6 item 2) deferred, Bernardyn read check comes with Phase 9 |
| — | **Milestone: testing release for Jan with real data** | |
| 7 ✅ | `anisa.api`, CLI, JSON batch | Same result headless as in the GUI (`anisa info/calc/fit/anisotropy/testdata`) |
| 8 ✅ | MCP server (`anisa-mcp`, 8 tools, confined to `ANISA_DATA_ROOT`) | An agent can run a fit end to end (stdio round trip tested); Aida registration is the one-line command in the README, a dedicated helper and skill file not done |
| 9 ✅ | Bernardyn package export (public `bernardyn.api` only; optional) | Data and model of all directions in one package (GUI, `anisa export-bernardyn`, MCP). Launch from pyIrena still open: needs a pyIrena plugin hook (separate pyIrena commit, not started) |
| 10 | 2D detector images (research, §10) | — |
| 11 | Slit-smeared anisotropic data (research, §11) | A forward model validated on synthetic data |
| 12 | Microstructure visualisation: 3D particle shapes, orientation maps (§14) | Shape and map shown per population, updating with the model |

---

## 9. Validation

1. **Analytic limits** ✅ (`tests/test_engine.py`)
   - β = 1 with any orientation distribution gives the sphere form factor × φΔρ²V for every
     direction.
   - An isotropic distribution with any β gives the same result for every direction, and it
     matches an independent quadrature (1e-4) and `pyirena.core.form_factors.spheroid_ff` (2e-3,
     limited by that function's 50 nodes).
   - Aligned particles: Q along or across the axis gives A²(QRβ) or A²(QR).
   - Polydisperse spheres match scipy quadrature over radius (1e-4).
2. **Formula consistency** ✅ (`tests/test_formfactor.py`): 4a → 4c as ν₀ → 0; 4b (with the `1/m!`)
   = 4a to 1e-9 for c up to 24, falling back to 4a above c = 10; the printed 4b is shown to be
   wrong.
3. **Normalisation** ✅: Σ W = 1 exactly for every orientation distribution, and Σ vᵢ = 1 for
   every size distribution.
4. **Convergence** ✅ (`benchmarks/convergence.py`, `tests/test_orientation_resolution.py`):
   against an independent brute-force sum the defaults give ≤ 2e-4 worst-point error (the
   reference's own limit) over 18 cases; sharp orientation distributions are resolved
   automatically.
5. **Fit round trip** ✅ (`tests/test_fitting.py`): from a start 99× worse in χ²/N the demo fit converges in
   92 evaluations (1.3 s) to χ²/dof = 1.04 and every parameter lies within 1.7σ of the truth.
6. **Anisa regression values** ✅ (`tests/test_regression.py`, 2027-01-01): I(Q) per direction
   and population, surface areas and number densities of every test system, formulas 4a and
   4b with refraction, every size-distribution type and table orientations, plus one azimuthal
   and one polar scan, stored with their full models in `tests/data/regression_values.json`
   and compared at 1e-8. A change that moves them must be explained (a fix, regenerated with
   `python -m tests.test_regression --write` and noted in the CHANGELOG) or it is a regression.
7. **Igor comparison (sanity check, §13):** expect agreement only where Igor's approximations
   are small (broad size distributions, fine grids); document the differences.
8. **Performance regression test** ✅ (2027-01-01): `tests/test_benchmark.py` has
   `performance`-marked tests with generous limits, deselected by default
   (`pytest -m performance`). `python -m anisa.benchmark` measures each scenario cold in a
   fresh process with its peak memory; the table of machines is
   [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

---

## 10. 2D detector images (later, design kept open now)

The core takes arrays of (Q, α_Q, ω_Q), not "a direction". A 1D cut, an azimuthal scan and a
detector image are then just different samplings. With binned orientation weights, a 2D image
becomes a matrix product: I(q, φ) = F(q, X_nodes) · H(φ, X_nodes)ᵀ.

Problems to solve then:
- **Lab → sample rotation** for sample stages: which angles are recorded and how.
- **The Q tilt out of the sample plane** (φs/2). Negligible for USAXS/SAXS, but not at WAXS
  angles.
- **Detector geometry and calibration input:** reuse NXcanSAS 2D or Matilda outputs rather
  than adding pyFAI.
- **Masks, binning, and fitting cost** with 10⁵–10⁶ pixels: fit on azimuthal sectors first.

---

## 11. Slit-smeared anisotropic data (research)

Igor AnisoSAS needs desmeared data, and so does Anisa for now. On USAXS that means 2D-collimated
USAXS. This section records the research of 2026-11-06 (prior art, physics, a prototype) and
the plan. **Conclusion: no existing tool fits slit-smeared data with physical orientation
distributions. A forward model in Anisa is feasible, reuses the engine, and is the feature that
makes Anisa unique.**

### 11.1 Prior art (checked 2026-11-06)
| Source | What it does | Why it does not solve our case |
|---|---|---|
| **sasmodels `resolution2d.Slit2D`** (SasView, since 2016; `example/oriented_usans.py`) | Fits 1D slit data from an oriented sample: evaluates the 2D model on a (qx, qy) grid and integrates over qy (log-spaced, 50–1000 points) | Script-only (bumps; the SasView GUI does not use it). One oriented particle with Gaussian jitter of its angles, not p(α)·b(ω). One population per model, one sample orientation per data set. No 1/(2ℓ) normalisation. **Bug in current master:** the 2022 rename (`qx_width, qy_width` → `q_length, q_width`) and the 2025 fix to `direct_model.py` make it integrate over qy up to the slit *width* and Gaussian-smear qx by the slit *length*. These are swapped relative to the original code |
| **Gu & Mildner**, J. Appl. Cryst. 49, 934 (2016); 51, 175 (2018) | USANS slit smearing of anisotropic scattering from porous media with elliptical iso-intensity contours | Assumes a specific functional form (affine/elliptical, power law) |
| **Tung, Huang, Wang, … Chen (ORNL)**, J. Chem. Phys. 164, 164108 (2026), doi:10.1063/5.0325436; J. Appl. Cryst. (2026), doi:10.1107/S1600576726007570 | Bayesian (Gaussian-process) *desmearing* of anisotropic Bonse–Hart USANS. Assumes the pattern is an **affine deformation of an isotropic one**, I(Q) = I_iso(√(Qᵀ A Q)). Uses two sample orientations (strain axis ∥ and ⟂ to the slit) and high-Q (unsmeared) overlap | Single ellipse per sample: right for stretched polymer melts, wrong for several populations with different orientations (cracks ⟂ + pores ∥ in coatings) or broad orientation distributions. No code released (data "on request"). The JAC paper itself discusses the "geometric limitations of anisotropic desmearing" |
| Allen's SBUSAXS work (the Igor code) | Avoided the problem with side-bounce (2D-collimated) USAXS | — |

Two take-aways: (1) the field has only *desmearing under an affine assumption*; nobody fits a
forward model with physical populations and orientation distributions. (2) The affine case is
exactly one perfectly aligned spheroid population in Anisa (formula 4c: F depends on Q·K =
|M Q|). That gives an independent analytic reference for the tests (§11.6).

### 11.2 Physics and geometry
- **Lab frame:** ê_b along the beam, ê_s the Bonse–Hart scan direction (horizontal), ê_l the
  slit-length direction (vertical). Q = q ê_s + l ê_l (small angles, Q ⟂ beam).
- **Smeared intensity** (rectangular slit, same convention as `pyirena.core.smearing`, SL = dQl):
  I_s(q) = (1/2SL) ∫₋SL^SL I(√(q²+l²), d) dl, with the direction in the sample frame
  d = R(cos ψ ê_s + sin ψ ê_l), tan ψ = l/q, and R the sample orientation (lab → sample).
  Both signs of l are needed unless the sample is mirror-symmetric about the scan plane. For an
  isotropic sample it reduces to pyIrena's (1/SL)∫₀^SL.
- **Key observation: the directions depend only on ψ, not on q.** All points of one measured
  curve share one family of directions d(ψ), ψ ∈ (−90°, 90°). This is a half circle in the plane
  ⟂ beam, and I(Q) = I(−Q) covers the other half. So the model needed is I(Q, ψ) on that plane:
  **the same polar "2D image" as §10.** Slit smearing is a line integral through it. The lab
  geometry code is therefore shared with §10.
- **What the data contain** (prototype, demo model, SL = 0.03 Å⁻¹, cross-section geometry):
  - q ≫ SL: ψ ≤ atan(SL/q) (17° at q = 0.1), so the smeared curve is nearly the pinhole cut along
    ê_s. Smeared z/x ratio 9.5 vs pinhole 9.6 at q = 0.3.
  - q ≪ SL (most of the USAXS range): the curve is dominated by directions near the *slit*
    direction. Smeared z/x ratio 0.41 vs pinhole 1.02 at q = 1e-4: the anisotropy appears
    *inverted*. Desmearing such a curve as isotropic gives a wrong answer in both magnitude and
    sign of the anisotropy.
  - So one curve is not enough: at least two scan directions are needed (two azimuthal
    rotations, or the two Couette geometries of §11.2a).
- **Slit profile: rectangular** (Jan, 2026-11-06: earlier measurements show its exact shape is
  a secondary effect).
- **Ignored for now, as in pyIrena:** slit width (8e-5, or 3e-5 in high-resolution mode,
  along ê_s; matters only at the lowest q) and the fly-scan bin width (a resolution along ê_s
  only, so the direction is unchanged). Both can be added later as an extra quadrature in q
  along ê_s; the design keeps that open.
- **Sample rotation at 12-ID:** about the beam only (the "azimuthal angle" χ), which rotates
  ê_s and ê_l within the plane ⟂ beam. How χ = 0 relates to the sample's anisotropy depends on
  the sample, so the user gives the sample frame per measurement (§11.5).

### 11.2a Primary use case: Couette (cup-and-bob) rheology
Routine USAXS data, and the case that most helps users (Jan, 2026-11-06). Only two geometries
are possible, and the cell cannot be rotated:
- **Sample frame:** z = flow, x = velocity gradient (gap normal), y = vorticity (cup axis,
  vertical). A rod population aligned by flow has p(α) peaked at α = 0. A tilt by the flow-
  alignment angle toward the gradient is p(α) peaked at Par1 together with b(ω) peaked at ω = 0.
- **Radial geometry** (beam through the cell centre, along x): scan ∥ flow (z), slit ∥ vorticity (y).
- **Tangential geometry** (beam through the gap at the side, along z): scan ∥ gradient (x),
  slit ∥ vorticity (y).
- Both have the slit along vorticity. Shear flow is mirror-symmetric in y, so ±l give equal
  intensity and only half of each slit integral needs computing (an optimisation, detected
  from the model, not assumed).
- **Radial beam crosses the gap twice** (front and back walls). Flow and gradient both reverse,
  so the undirected particle axes are the same: no correction is needed.
- **Tangential beam crosses a curved gap:** along the beam the local flow direction turns by up
  to ≈ ±√(g/R_o) (gap g, outer radius R_o; ±11° for g = 0.5 mm, R_o = 12.5 mm). This is a
  rotation of the sample frame about vorticity, mixing flow and gradient. Model it as a
  path-length-weighted average over that rotation (the same weighted sum of geometries the
  slit uses). It is likely needed, and is to be checked on synthetic data.

**Information content (2026-11-06, linearised Fisher analysis with the prototype).** Rods
R = 300 Å, β = 10, Gauss 20 %, φ = 0.01, 150 points per curve, q = 1e-4–0.1, 3 % errors, SL = 0.03.
Values are 1σ relative uncertainties:

| Data | φ | R | β | P α par2 (alignment) | P α par1 (tilt) | B ω par2 | max \|corr\| |
|---|---|---|---|---|---|---|---|
| *Aligned along flow, axially symmetric* | | | | | | | |
| slit: radial + tangential | 0.19 % | 0.15 % | 0.37 % | 0.31 % | — | — | 0.64 |
| pinhole: flow + gradient (2D-collimated) | 0.35 % | 0.23 % | 0.46 % | 1.3 % | — | — | 0.95 |
| pinhole: flow + gradient + vorticity | 0.27 % | 0.17 % | 0.36 % | 0.99 % | — | — | 0.94 |
| *Tilted 15° toward gradient* | | | | | | | |
| slit: radial + tangential | 0.43 % | 0.43 % | 0.92 % | 1.8 % | 2.3 % | 2.4 % | 0.975 |
| pinhole: flow + gradient | 1.3 % | 0.49 % | 0.42 % | 10 % | 17 % | 7.9 % | 0.998 |
| pinhole: flow + gradient + vorticity | 0.46 % | 0.20 % | 0.35 % | 2.9 % | 4 % | 0.55 % | 0.989 |

**Slit smearing helps here rather than hurts.** Each smeared curve also samples the vorticity
direction, which no pinhole cut in these two geometries reaches. The two routine Couette curves
then constrain the orientation better than two 2D-collimated cuts, and about as well as three.
Caveats: a local, linearised estimate; the model assumed correct; no background, multiple
scattering or gap-curvature average; idealised errors. Compare the rows with each other, not
the absolute numbers. Real fits from perturbed starts (§11.6 item 4) must confirm it. The tilt
case is strongly correlated (tilt vs alignment width), which the fit report must show.

### 11.3 Prototype (2026-11-06, `/tmp`, not committed)
Each slit-smeared curve was evaluated as N_ψ "virtual directions" through the unchanged
`Engine`. ln I(Q, ψ) was tabulated (800 log-spaced Q values up to √(q_max²+SL²)) and interpolated
(periodic cubic in ψ, linear in ln Q), then integrated over l (trapezoid). Demo model:
3 populations, cracks R = 2500 Å, 300 q points from 1e-4 to 0.3.

| Check | Result |
|---|---|
| Isotropic population vs `pyirena.core.smearing.smear_model` | max 3.6e-5, median 1.8e-5 |
| Convergence in N_ψ (24 → 180) | unchanged at 2e-3 vs a 360-node reference: **24 directions are enough** for these distributions. The 2e-3 floor comes from interpolating the Q table, not from ψ |
| Time per smeared curve, cold (18 CPUs) | 1.6 s (N_ψ = 24), 2.9 s (48) |
| Time, cached | 0.23 s (mostly the wasteful interpolation step). Above N_ψ ≈ 85 the engine's LRU (256 entries) overflowed and every call recomputed: cache sizes must scale with the number of virtual directions |

So the approach works with today's engine. Two things stop the prototype from being the final
version: accuracy (2e-3 against the 1e-4 target) and speed in fits (each Jacobian column
recomputes one population over every virtual direction of every smeared curve).

### 11.4 Computation: the plan
**Stage A: virtual directions (correctness first).** As in the prototype, but inside the core:
- New `anisa/core/smearing.py`: `SlitGeometry` (sample rotation, ê_s, ê_l, SL) →
  ψ nodes and directions d(ψ). `smear(engine, model, direction, ...)` returns I_s(q).
- **Avoid the Q table:** evaluate the model at the exact Q = √(q²+l²) values (see stage B), and
  interpolate only in ψ, where the integrand is smooth.
- **Choose N_ψ automatically, like the `required_nodes` floor:** the ψ spacing must resolve the
  angular width of I(Q, ψ). That width is at least the orientation-distribution width (≈ 3√par2
  nodes per radian, the existing ω rule) and shrinks for large Q·R·|β−1|. Test it with sharp
  distributions, as `tests/test_orientation_resolution.py` does.
- **l quadrature:** substitute l = q tan ψ near l = 0, or use Gauss–Legendre in l split at
  |l| = q. The integrand has its structure at |l| ≲ q, and a uniform trapezoid wastes nodes
  there at low q.

**Stage B: share the orientation work across ψ (speed).** The engine already factorises the
intensity into a form-factor part that depends on Q and K, and an orientation part h(K) that is
binned per direction. For a slit family:
- H(ψ, K): the K-binned orientation weights for each ψ node (one binning per ψ node; cached per
  slit geometry × population orientation).
- F(Q, K): the per-population cross section (4c closed form, the 4a/4b table, or for 4c with a
  size distribution the polydisperse sphere P_poly(Q·K) on a fine log grid).
- I_s(qᵢ) = Σⱼ wⱼ Σₖ H(ψᵢⱼ, Kₖ) F(Qᵢⱼ, Kₖ). The oscillations stay in F, evaluated exactly at
  Qᵢⱼ. H is interpolated in ψ, which is smooth. Cost is n_q · n_l · n_K (≈ 300 · 64 · 300 ≈ 6e6
  per population), comparable to one ordinary direction today.
- A volume-fraction change still recomputes nothing. A shape or orientation change of one
  population recomputes only that population's H or F.
- This is the same matrix product §10 needs for 2D images: I(q, φ) = F · Hᵀ.

**Not chosen:** a fully analytic reduction. For one orientation and 4c, the slit integral is a
1D integral of a function of a quadratic form in l. Completing the square gives a 2D table
C(R·q_eff, R·t) of the sphere's cumulative slit integral, with orientation weights binned on
(ê_s·n̂, ê_l·n̂). It is elegant and fast, but valid only for 4c (4a/4b depend on K beyond Q·K) and
needs an accurate 2D table of an oscillating function. It stays as an **independent reference
for tests**, not as the engine path.

### 11.5 Model, data and GUI
- `Direction` gets an optional `slit` block: `{slit_length, slit_alpha, slit_omega}`. No slit
  block means a pinhole cut along (α_Q, ω_Q), as now; `from_dict()` defaults keep old projects
  loading. For a slit-smeared direction, (α_Q, ω_Q) is the scan direction ê_s and
  (slit_alpha, slit_omega) the slit direction ê_l, both in the sample frame (orthogonal, checked).
  The existing table column then still means "where the scan points".
  - The user thinks in the sample frame (Couette: "scan ∥ flow, slit ∥ vorticity"). Presets
    for the two Couette geometries (and an optional curvature average, §11.2a) fill these in.
  - For plate samples rotated about the beam, the azimuthal angle χ and the orientation at
    χ = 0 generate them. χ itself is sample-dependent, so it is not the stored quantity.
- **Data:** `pyirena.io` already returns `slit_length` (NXcanSAS dQl). Loading a slit-smeared
  curve stops warning and switches the direction to smeared mode. χ is pre-filled from the file
  metadata if the 12-ID files record it.
- **Results file (§6):** add the slit block to the direction's settings and store the
  *unsmeared* model along ê_s next to the smeared one. These are additions only, so frozen
  names stay valid.
- **GUI:** a "Slit" column (SL, rotation) in the directions table; the I(Q) plot shows smeared
  model vs smeared data, with an optional dashed unsmeared model along ê_s. The anisotropy tab
  can overlay smeared data only at q ≫ SL (mark it as approximate there).

### 11.6 Validation (all against independent references, 1e-4 target)
1. **Isotropic limit** (β = 1, or an isotropic orientation distribution, or the beam along an
   axial-symmetry axis): equal to `pyirena.core.smearing.smear_model` of the pinhole curve. The
   prototype already gives 4e-5; pyIrena's own trapezoid is the limit there, so also compare
   with scipy `quad`.
2. **Affine limit** (one perfectly aligned monodisperse spheroid, 4c): I(Q) = A²(R|M Q|), and
   the slit integral via completed square and a 1D `quad` (§11.4, "not chosen").
3. **Brute force:** nested scipy quadrature over l of single-direction engine evaluations
   (each direction checked against the existing brute-force orientation sum).
4. **Couette round trip (the reference test case).** A synthetic flow-aligned rod system
   (§11.2a, aligned and tilted variants, optionally a second isotropic population) produces
   radial + tangential slit-smeared curves with noise. A fit from a perturbed start must
   recover the truth within σ, as the demo round trip does now (§9 item 5). It goes into
   `anisa.testsets` and `anisa.demo`. A plate-sample variant (azimuthal rotations 0°/90°, and
   0/45/90/135°) follows.
5. **N_ψ floor test** for sharp distributions (like `test_orientation_resolution.py`).
6. **Mirror-symmetry shortcut** (half slit integral) equals the full integral whenever it is
   used.

### 11.7 Steps (Phase 11)
1. `core/geometry.py`: `SlitGeometry` (ê_s, ê_l in the sample frame, SL) → d(ψ); azimuthal-angle
   and Couette helpers.
2. `core/smearing.py`, stage A with exact-Q evaluation, automatic N_ψ, the l quadrature and the
   mirror shortcut; validation items 1–3, 5 and 6.
3. Model/JSON/results additions (§11.5); fitting works unchanged on smeared directions.
4. Couette round trip (item 4), including the gap-curvature average; write the result here.
5. Stage B (H(ψ, K) · F(Q, K)) if fits are too slow; re-run `benchmarks/` and add a slit case to
   both scripts.
6. GUI (Couette presets) and CLI/MCP exposure; docs.
7. Real 12-ID Couette data with a known answer, e.g. a flow-aligned rod or fibre suspension
   (Jan).

### 11.8 Open questions for Jan
- Does the 12-ID metadata record the azimuthal angle χ, and for the Couette cell which
  geometry (radial / tangential) and the gap and radii?
- A good first real sample for step 7: something whose alignment is known independently
  (2D SAXS of the same flow, or rheo-optics)?
- sasmodels `Slit2D` argument swap: Jan e-mailed the SasView developers (2026-11-06).

---

## 12. Decisions (Jan, 2026-11-04)
1. **Results format (§6) approved:** a standalone `<name>.anisa.h5` with one SASentry per
   direction, following Bernardyn's self-contained package logic. Write-back into source files
   is optional.
2. **Fix the Igor bugs and leave Igor behind.** There is no reason to match Igor results that
   include bugs; this is the time to do it right. There is no Igor-compatible mode (§2.8).
3. **Igor reference data:** deferred until test data exists (generated or real) — see §13.
4. **Data:** desmeared data only, for now. Slit-smeared anisotropic data is research (§11).
   2D-collimated USAXS is planned to return.
5. **Reuse pyIrena as much as possible**; promote pieces to public pyIrena API when needed
   (§4.2).
6. **Allen's theory notes** (`Igor source/Theory AnisoSAS.*`) stay local: listed in
   `.gitignore`, not tracked. The Igor `.ipf` code is tracked as reference.

**2026-11-06 (slit-smeared data, §11):**

7. **Rectangular slit**; its exact shape is a secondary effect. Slit width and fly-scan bin
   width are ignored, as in pyIrena.
8. **Couette rheology** (radial + tangential geometry, slit ∥ vorticity) is the primary use
   case and the reference test case. Plate samples with azimuthal rotation about the beam
   come second.

**2027-01-01 (first non-beta release):**

9. **Release 0.1.0, not 1.0**, after Phases 0–9; Phases 10–12 can wait.
10. **Results file format 3:** `/entry` is strictly correct NeXus: no `canSAS_class` and no
    `definition` on a group without data. Generic SAS packages are not expected to read
    `.anisa.h5` files as a whole. The fit covariance is written so the files can be used for
    correlations (§6).
11. **Performance is measured on ordinary machines**, not only the development Mac (an M5 Max
    with 64 GB, far from a typical user computer): `benchmarks/RESULTS.md`.

---

## 13. To-do (outside the phase plan)

The details behind the list in §0. Finished items stay here, ticked, as the record.
- [ ] **Igor reference data** (Jan). Once synthetic or real test data exists, run Igor
      AnisoSAS on a few fixed configurations and save the experiment (`.pxp`, readable through
      `igor2`). Record the Igor run time (the speed baseline).
      - Configurations: oblate and prolate; isotropic and parametric; 4c and 4a; with and
        without interference.
      - Use: sanity check, §9 item 7.
- [ ] **Real user data** (Jan): desmeared multi-direction data sets with known sample
      orientations.
- [ ] **pyIrena public API:** list the pyIrena internals Anisa uses (Phase 4) and promote them.

### 13.1 Code review of 2026-11-15: open items

The review covered every module, the tests, CI and the docs (37 findings). The confirmed bugs
and the cheap items were fixed at once (CHANGELOG, 0.0.1b3). These remain, with when to do them:

- [x] **Results file format, before 1.0** (done 2027-01-01: format 3, `/entry` without
      `canSAS_class` and `definition`; §6, §12 item 10). The root `/entry` is `NXentry` with `canSAS_class = SASentry` and
      `definition = "NXsas"`, but it holds no `SASdata`; the real SAS entries are the `dirNN`
      sub-entries (`definition = "NXcanSAS"`). pyIrena reads it, a strict NXcanSAS validator
      would complain. Options: drop `canSAS_class` from `/entry` and set its definition to
      something neutral, or move the `dirNN` entries to the file root. Readers must keep
      opening 0.0.1 files.
- [x] **Write the fit covariance to the results file** (done 2027-01-01, format 3) (with the format item above, additions
      only): `FitResult.covariance` exists, but the file stores only the standard errors, so
      `read_summary` and the MCP tool cannot report correlations.
- [ ] **Cache by contrast for 4c** (performance, when fits feel slow). `Population.shape_key()`
      includes `delta_rho`; for formula 4c it is a pure Δρ² scale (like the volume fraction)
      and could be applied after the cached result. It must stay in the key for 4a/4b, where
      Δρ sets the refraction (ν₀ = 2RΔρλ).
- [x] **Δρ as a fit parameter for 4a/4b** (done 2027-01-01, review item G31): fittable with
      4a/4b, ignored with 4c (degenerate with the volume fraction). Validation against the Igor
      reference data (§13) is still to do.
- [x] **Performance regression test** (§9 item 8; done 2027-01-01).
- [x] **Monte-Carlo shutdown** (done 2027-01-01: `cancel` is polled every 0.2 s, the pool is
      shut down with `cancel_futures=True` and its workers terminated; serial refits get
      `cancel` too) (GUI polish): on close or cancel, `ProcessPoolExecutor` still
      waits for the runs already started (up to one fit each), so closing the window during a
      Monte-Carlo job can take that long. Use `shutdown(wait=False, cancel_futures=True)` and
      terminate the workers.
- [ ] **`OrientationDistribution.density()`** normalises on a fixed 256 × 512 grid; switch to
      the engine's adaptive grid (`required_nodes`) when the pole figures of Phase 12 (§14) use
      it.
- [ ] **Fingerprint cache** (only if reloading large HDF5 sets becomes slow):
      `content_fingerprint` hashes the whole file on every reload; cache by
      (path, size, mtime).

### 13.2 Code review of 2026-12-24

Findings, harmonisation with pyIrena / Bernardyn / Aida and the suggested order of work are in
[planning/code-review-2026-12-24.md](planning/code-review-2026-12-24.md). Item 1 there is the Windows CI failure.
T1, H1–H5, M1–M9 and L1–L14 are fixed (2026-12-30). Decisions (2026-12-30): D1 descriptive
labels with the Igor names in tooltips; D2 pyIrena's rescaled residuals; D3 pyIrena's button
names; D4 *Update automatically* off by default; D5 Anisa's own `~/.anisa/` (log file as in
Bernardyn); D6 the documentation site later (§13.4). The harmonisation of sections 5–6 follows
these decisions and is done (P1–P7, P10, S1–S6, G1–G30); G31–G34 followed on 2027-01-01
(Δρ and size-distribution parameters fittable, background limits and errors, Markdown report
and Results to graph, data-file browser, reordering of directions).

### 13.4 Documentation site (set up 2027-01-01)

Decided 2026-12-30 (review item P8, decision D6): Anisa gets the same documentation toolchain
as pyIrena, Bernardyn and Aida, from `~/GitHub/jilavsky-docs/templates/package-docs`:
`.readthedocs.yaml`, `docs/conf.py`, the `docs.yml` workflow, `dependabot.yml`,
`anisa/_docs.py`, `tests/test_help_targets.py` and `scripts/make_doc_screenshots.py`, published
as `jilavsky-docs.readthedocs.io/projects/anisa/`. Set up 2027-01-01; Aida joins Read the Docs
too.

- [x] Adopt the template (the existing `docs/parameters.md` and `docs/files.md` became
      `docs/reference/` pages; pages for getting started, the two tools, guides, the model).
- [x] `Documentation` URL in `pyproject.toml` `[project.urls]` (review item P9).
- [x] The *? Help* buttons and the Help menu open the Read the Docs pages (`anisa/_docs.py`,
      targets checked by `tests/test_help_targets.py`); screenshots are generated by
      `scripts/make_doc_screenshots.py` (shot list in `planning/docs-screenshots/`).
- [x] **Jan:** create the Read the Docs project for `jilavsky/anisa` and add it as subproject
      `anisa` of `jilavsky-docs` (live 2027-01-01).
- [x] Once it is live: add Anisa to the `FAMILY` navbar (done 2027-01-01 in the template and
      every family `conf.py`; intersphinx still open, §0) and the accent table of the template
      (`jilavsky-docs/templates/package-docs`) and sync every family `conf.py`, as the template
      says (the navbar block must stay identical everywhere); enable intersphinx where useful.

### 13.3 Review of 2026-11-15: reviewed and left unchanged

Reviewed and left unchanged, with the reason:

- *Revert restores the start value even when it lies outside the fit limits* (review item 9).
  Intended: Revert is an undo of the fit and must give back exactly what the user had. The fit
  itself starts from the start value clipped into the limits.
- *`mcp = FastMCP(...)` in `anisa/mcp/server.py` shadows the package name* (item 19). This is
  the FastMCP convention (the `mcp` CLI looks for a server object named `mcp`); the `mcp`
  package is imported before the assignment and not used afterwards.
- *`readme = {file = ..., content-type = ...}` in `pyproject.toml` is non-standard* (item 24).
  It is the table form that PEP 621 defines.
- *Error bars clipped at `I·1e-3` on the log plot* (item 34). A log axis cannot show a bar that
  reaches zero or below; clipping it is the usual way to draw it.
- *`.DS_Store` files in the repository* (item 37). They exist only in the working tree; they
  are ignored and not tracked.

---

## 14. Visualisation of the fitted microstructure (later, Phase 12)

Added 2026-11-05 at Jan's request. This is **not part of the model**, so it comes after the
testing release. It shows users what a fit means: for each population the particle shape, and
how its symmetry axis is distributed over orientations. Written down now so the core and GUI
keep the hooks it needs.

**1. Particle shape (3D).** For each population, a spheroid with radii R₀, R₀, βR₀ and its
symmetry axis along the sample z axis, so oblate (β<1) and prolate (β>1) shapes are obvious.
- Size distribution: show several semi-transparent shapes (e.g. the 10th, 50th and 90th
  percentile radius), or one shape plus a size-histogram inset.
- Population colour is shared with the I(Q) and orientation plots.
- Optional "ensemble" view: a few hundred particles drawn at random from p(α)·b(ω), scaled to
  the volume fraction. Illustrative only, not a simulation, and labelled as such.

**2. Orientation map.** The probability density of the symmetry axis over the unit sphere,
P(α,ω) = p(α)·b(ω):
- **Colour map on a sphere** (3D, rotatable). Axes are undirected, so the model covers the
  upper hemisphere (α ∈ 0…π/2) and the map is mirrored to the lower one.
- **Pole figure / stereographic projection** (2D, like a texture map), drawn in pyqtgraph. It
  needs no VTK, so it works everywhere, and it can go into Bernardyn exports and reports.
- The measured Q directions (α_Q, ω_Q) of all data sets can be drawn on top as arrows or
  markers, which shows at a glance which orientations the data actually probe.
- Axes of the sample frame (z = substrate normal) are drawn, as in the orientation tab.

**3. Where it lives.**
- `core` provides only data, with no VTK: shape parameters, the density P(α,ω) on a sphere
  grid (same normalised quadrature as the engine), and the percentile radii.
- `gui` builds the meshes: a "Microstructure" tab with a population selector, a shape view,
  and a map view with a 3D/pole-figure switch.
- **3D toolkit:** PyVista + pyvistaqt + VTK, as in pyIrena's SAXS Morph viewer
  (`pyirena/gui/saxs_morph_3d.py`: `Voxel3DViewer`, `make_popout_button`, `HAS_PYVISTA`).
  They are imported lazily. Without VTK the tab shows an install hint and the 2D pole
  figure, as pyIrena does.
- New optional extra `anisa[gui3d]`, mirroring `pyirena[gui3d]`
  (`pyvista>=0.45`, `pyvistaqt>=0.11`, `vtk>=9.3`). **Dependencies need Jan's OK before they
  are added**, and the pins must be checked against pyIrena's extra so the shared environment
  stays installable.
- **Reuse (policy §4.2):** the lazy-import wrapper and the popout helper in pyIrena are
  internal. Promote them to public pyIrena API instead of copying them.

**4. Decide when we get there**
- Does the map show density per solid angle (P(α,ω)) or per α (including sin α)? The first is
  the natural one for comparing with a pole figure.
- Colour scale: shared across populations, or normalised per population?
- Export: PNG of each view, the pole figure as a Bernardyn plot, and possibly a 3D scene file.
- Whether the ensemble view is worth including, given it can be over-read as a real structure.
