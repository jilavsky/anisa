# Changelog

All notable changes to Anisa are documented here. Versions follow
[PEP 440](https://peps.python.org/pep-0440/); the version in `pyproject.toml` is authoritative.

## [Unreleased]

## [0.1.0] - 2027-01-01

The first non-beta release: Phases 0–9 of the plan are complete and in use on real
measurements. Project files (schema 2) and results files (format 3) stay readable by every later
version; the Python API may still change before 1.0.

### Added
- **The fit covariance is saved in results files** (`/anisa/fit/covariance` with
  `covariance_parameters`, the parameter names of its rows and columns). `read_summary` returns
  it with the correlation matrix; `anisa.api.summary` and the MCP tool `anisa_read_results`
  report `covariance`, `correlation` and `covariance_parameters` (empty for files without them).
- **Regression values** (`tests/test_regression.py`, PLAN §9 item 6): Anisa's own output for
  every test system, formulas 4a/4b with refraction, every size-distribution type, table
  orientations and two anisotropy scans, stored with their models and compared at 1e-8.
- **`python -m anisa.benchmark`**: times a calculation, a fit and a Monte-Carlo run on any
  machine, each cold in a fresh process with its peak memory, and appends the machine to a
  Markdown table (`--append`); the repository collects them in `benchmarks/RESULTS.md`.
  `performance`-marked tests with generous limits run with `pytest -m performance` (deselected
  by default). Docs: *Speed and accuracy* says what computer Anisa needs.

### Changed
- **Results file format 3:** `/entry` is a plain NeXus container. It holds no SASdata, so it no
  longer carries `canSAS_class = SASentry` or `definition = NXsas`; the `dirNN` subentries remain
  the NXcanSAS entries and pyIrena still lists them. Files from 0.0.1 betas open unchanged.
- Status text (README, PLAN): Anisa is in use on real measurements. PLAN.md gathers every open
  item in one list (§0).
- Docs: Anisa added to the family navbar.

### Fixed
- **Cancelling or closing during a Monte-Carlo run no longer waits** for the refits already in
  progress (up to one whole fit per worker): `cancel` is polled every 0.2 s, the worker
  processes are terminated, and a serial refit stops within one model evaluation. Results of
  the finished runs are kept, in submission order as before.

## [0.0.1b4] - 2027-01-01

The remaining items of the code review of 2026-12-24 (G31–G34) and the documentation site.

### Added
- **Δρ and the size-distribution parameters are fittable** (review item G31), with Fit? / Min /
  Max / ± std like every other parameter: the contrast with formulas 4a and 4b (with 4c it
  only scales the intensity, exactly like the volume fraction, so its Fit? box is disabled),
  and the width, min size, σ(log) and Ardell m of the distribution types that use them.
- **The background of the selected direction has its own parameter row** under the directions
  table: Fit?, Min, Max and its fit error (G31). The table keeps its value and Fit bkg columns.
- **Copy results / Save report… / Results to graph**, as in pyIrena (G32): a Markdown report of
  the parameters with errors, limits and Igor names, the directions with their χ², and the
  fit quality (`anisa.core.report`); Ctrl/⌘-click on *Save report…* also saves the graph. The
  graph note disappears as soon as the model changes.
- **Data files** box (collapsed by default) with pyIrena's shared filter (regular expressions,
  e.g. `dir0[12]`): list a folder's data files and add the selected ones (G33).
- ▲ / ▼ buttons reorder the directions (G34).
- **Documentation site** in the family's Read the Docs layout (jilavsky-docs template):
  installation, quickstart, one page per tool (main window, anisotropy scans) with annotated
  screenshots, guides (scripting and agents, speed and accuracy), the model, and the reference
  (parameters and Igor names, saved files, Python API). *? Help* buttons and *Help* menu open
  it (`anisa/_docs.py`); `scripts/make_doc_screenshots.py` regenerates the screenshots; CI
  builds it strictly (`.github/workflows/docs.yml`). It goes live once the Read the Docs project
  is created.

### Changed
- **Project schema 2**: `delta_rho` and the size-distribution parameters are stored as
  `{"value", "fit", "min", "max"}` like every other fittable value (`docs/reference/parameters.md`).
  Projects and results files from earlier versions open unchanged; Anisa 0.0.1b3 and older
  cannot open files saved by this version. Results files carry schema version 2 too.

## [0.0.1b3] - 2026-12-30

Fixes from the code reviews of 2026-12-24 (all items: T1, H1–H5, M1–M9, L1–L14, and the
harmonisation with pyIrena, Bernardyn and Aida of sections 5–6) and of 2026-11-15 (the items
left open are in PLAN.md §13.1).

### Added
- **The control column works like pyIrena's** (review of 2026-12-24, sections 5–6; decisions
  of 2026-12-30): a red *? Help* button; *Fix limits?* (fit limits 0.2× … 5× the value, peak
  angles ± 45°, within the physical bounds) and *No limits?* (fit within the physical bounds
  only; hides Min / Max); a *Fit Results* box (χ², χ²/dof, DOF) and a coloured status under the
  graph that keeps the last fit's result with pyIrena's quality summary (σ scale, largest
  misfit) and the parameters that sit on a limit; *Store in File* (results HDF5), *Load Setup
  from File…*, *Save Project*, *Reset to Defaults* (populations and settings; the data stay);
  *Passes* and *cores* boxes beside *Calc. Uncertainty (MC)* instead of a dialog. While a fit
  or Monte-Carlo run is going, its button is a red *Cancel* (then *Cancelling…*).
- Fitted values that sit on a limit are marked (pyIrena's colour), and the uncertainty column
  is headed "± std" with "—" when there is none.
- Number fields nudge like pyIrena's (arrow keys, or the mouse wheel when the field has focus:
  1 %, Shift 10 %, Ctrl/Cmd 0.1 %), accept a decimal comma, and say why an entry was rejected.
- Exports: model curves are named ("<direction> model") and the data carry their
  uncertainties, so pyIrena's CSV / ITX export writes both; the orientation plots and the
  I(angle) plot have the export menu and keep the zoom; the polar plots have *Save image…* and
  *Copy image*; the directions table has pyIrena's copy / CSV menu. Graph exports open in the
  results folder.
- The Igor AnisoSAS name of every parameter (e.g. `Pop2_Beta`) is in its tooltip, in the fit
  report and in the API's fit report (`igor_name`).
- A log file, `~/.anisa/logs/anisa.log`, and exception hooks as in Bernardyn: on Windows the GUI
  has no console, so errors went nowhere. The About box names the log file.
- The last session comes back: the last project is reopened (as Bernardyn reopens its
  workspace), and *Update automatically*, *Show single populations*, *No limits?* and the
  active tab are remembered. The saved window layout is used only on a screen that still
  exists; hold Shift at start-up for the default layout.
- `fit(use_limits=False)`, `suggested_limits`, `FitResult.quality` (pyIrena's
  `fit_quality_metrics`), `model.HARD_LIMITS` and `model.PARAMETER_NAMES` / `igor_name` in the
  core.
- **Anisa has its own icon in the Dock, taskbar and window title bars.** The icon (tilted, nested ellipses: an anisotropic scattering pattern) is part of one family with pyIrena, Matilda, Anisa, Bernardyn and AIDA: the same tile shape and line weight, a colour per tool. Files: `anisa/gui/icon.py`, `anisa/gui/resources/app_icon.png`; the source SVG, `.icns` and `.ico` are in `icons/`.

### Changed
- **Python 3.11 or newer is required** (was 3.10), the same floor as pyIrena, Aida and Bernardyn. Python 3.10 reached end of life in October 2026, and current NumPy and SciPy need 3.11. `requires-python` no longer caps at 3.14; the conda environment still does.
- **The aspect ratio β is limited to 0.01–100** (`BETA_MIN`, `BETA_MAX`): flatter or longer
  spheroids are not meaningful systems for this model. The GUI already had this range; the
  engine accepted any β > 0, and below about 5e-6 the K grid exceeded its cap without notice
  (review item L10). `Population.validate` rejects β outside the range, and the fit limits of β
  are clipped to it.
  - Fit quality per direction is read in numeric order from 100 directions on (`dir100` came
    before `dir11`).
  - `null` in a project's data source means the default (`"variant": null` became the text
    "None"; `"error_fraction": null` raised). A results file from a newer Anisa warns, as a
    project does.
  - The MCP tools also refuse a project whose data files lie outside `ANISA_DATA_ROOT`.
  - The GUI state file is written through a temporary file and a rename, and
    `ANISA_STATE_DIR` may start with `~`.
- **The GUI uses pyIrena's names and conventions** (decisions of 2026-12-30): buttons *Graph
  Model*, *Revert back*, *Calc. Uncertainty (MC)* (were *Calculate*, *Revert fit*,
  *Uncertainty…*); *Update automatically* is off by default; the residual plot shows pyIrena's
  rescaled residuals r′ ("Residuals r' (rescaled)", the scatter compared with the data's own
  noise) instead of (I − model)/σ; labels stay descriptive ("Radius R (Å)", "Aspect ratio β"),
  with the Igor name in the tooltip. *Update automatically* and *Show single populations* sit
  above the buttons, no longer in the collapsed settings box. Dragging a cursor sets the Q
  range of the selected direction at once (the *Use cursors as Q range* button is gone), and a
  typed Q min / Q max moves the cursors. Multi-curve files use pyIrena's curve picker.
- Fit limits are always clipped to physical bounds (`HARD_LIMITS`: e.g. volume fraction ≤ 1,
  radius ≥ 1 Å), so a fit can no longer step to values the model rejects.
- Keyboard shortcuts are the platform's standard keys (`QKeySequence.StandardKey`) and Cmd/Ctrl+W
  closes the window, as in pyIrena; *Fit* no longer takes Ctrl+F (Find) and *Store in File* no
  longer Ctrl+E.
- Spin boxes recalculate when typing is finished, not after every digit, and the mouse wheel
  changes a spin or combo box only when it has focus (scrolling the population panel changed
  the size-distribution type).
- Adding several files at once redraws once, not once per file.
- Packaging and repository as in pyIrena, Bernardyn and Aida: `anisa-gui` is a GUI script (no
  console window on Windows); `scipy>=1.13` (the first SciPy for NumPy 2); CI actions `@v7`;
  `tests/__init__.py` and a shared `qapp` fixture; every test runs with private
  `ANISA_STATE_DIR` / `PYIRENA_STATE_DIR`; agent instructions in `AGENTS.md` (`CLAUDE.md` imports
  it); `PLAN.md` back at the repository root with `planning/` beside it; absolute README links
  (they work on PyPI). A documentation site like pyIrena's is planned (PLAN.md §13.4).
- **The GUI now looks like pyIrena.** It uses pyIrena's theme: Fusion style, a fixed light
  palette (the same whatever the desktop's light/dark setting is) and pyIrena's styling of
  check boxes, combo boxes, tabs and tables. Buttons are raised and coloured by what they do,
  with the same colours as in pyIrena: green *Fit*, mint *Graph Model*, orange *Revert back*,
  teal *Calc. Uncertainty (MC)*, red *Remove* and *Cancel*. Disabled
  buttons are flat grey. `PYIRENA_NATIVE_THEME=1` switches back to the platform look.
  Developers: colour a button with `anisa.gui.theme.set_button_role(btn, "<function>")`, never
  with a stylesheet. The look comes from `anisa/gui/raised_buttons.py`, a byte-identical
  copy of pyIrena's (do not edit it here; it is refreshed by
  `pyirena/scripts/sync_raised_buttons.py`).
- Saving a project warns (and the GUI shows a message) when a direction has data but no source
  file, e.g. after opening a results file of synthetic data: a project stores only file
  references, so those curves are not saved. Save a results file to keep them.
- CI also tests Python 3.12 on Linux.
- 27 more tests (374 in total), each against an independent reference: formulas 4a on binned K
  (padding nodes included) against a direct orientation sum, 4a at Q·R = 2e4 against the 4c
  limit, and one test per fix above.
- Docs: PLAN.md status and size-distribution text brought up to date, and the deliberate use of
  size distributions with formulas 4a/4b documented (§2.3); README states that `anisa[mcp]`
  does not include the GUI; `docs/parameters.md` explains Δρ for 4a/4b and the `pack` limit;
  CLAUDE.md records the rule that every resolution cap must warn.
- Removed an unused attribute (`_fit_snapshot`) from the main window.

### Fixed

**Review of 2026-12-24**

- **Accuracy warnings now reach the user** (H3). When a resolution cap binds (orientation grid,
  K grid, radius classes, formula 4a quadrature), the GUI writes the reason to the Log once and
  the status bar shows "Up to date, reduced accuracy (see Log)" in warning colour, with the
  messages as its tooltip. Before, the warning went to the console of a worker thread, and the
  capped curve looked converged. `ModelResult`, `FitResult` and `AnisotropyResult` carry a new
  `warnings` list; `anisa.api` (and so the MCP tools and the command line) returns
  `"warnings": [...]` from `calculate`, `fit` and `anisotropy`; the fit report lists them.
  A cached result keeps its warnings. There is one message per population and cause, for the
  worst case. New module `anisa/core/accuracy.py`.
- **Polydisperse spheres were wrong at high Q** (H4): up to 80 % at Q = 0.6 Å⁻¹ for
  R = 1500 Å, log-normal σ = 0.4, because the radius classes were capped at 400 (3800 needed).
  With formula 4c, spheres now get the classes they need, up to 20 000 (cheap there: one
  vectorised sum, about 10 ms for 5000 classes). With formulas 4a and 4b, where each class
  costs a full form-factor evaluation (400 classes of a β = 0.5 spheroid with 4b to
  Q = 0.1 Å⁻¹ take about 30 s), the engine still stops at 400 on its own. *Radius cells*
  (`n_bins`) above 400 are now used as entered (before, anything above 400 was silently
  reduced to 400), so speed against accuracy is your choice. The warning says how many
  classes full accuracy needs and up to which Q the result holds.
- **Monte-Carlo errors could be assigned to the wrong parameters** (H5). The refits varied the
  parameters flagged *now*, not those of the fit: ticking one more parameter shifted every
  error to its neighbour without notice; unticking one raised `IndexError`. The refits now vary
  exactly the parameters of the fit (new `parameters=` argument of `fit()`).
- **Cancel was greyed out during a fit or Monte-Carlo run** (H1): it sat in the panel that is
  disabled while a job runs. Only the editing boxes are disabled now.
- **Removing or duplicating a direction raised in the plot** (H2) when the directions had
  different numbers of points, and left a stale model on screen. With equal point counts each
  direction was drawn with its neighbour's curve until the recalculation. The old result is
  now dropped on every structure change, and a result is drawn only for the directions it was
  computed for.
- Fit errors and χ² were saved with the results after the model had changed (M1); the fit now
  counts as current only until an edit that changes the model result (fit flags and limits do
  not), and *Uncertainty…* is disabled after such an edit.
- Pressing Enter in an unchanged field rounded the value to the six digits shown (M2), which
  turned a fitted value into an edit, cleared the fit errors and blocked *Uncertainty…*. Same
  for the Q values of an anisotropy scan.
- Closing the window during a long job could destroy a running thread, and a late fit result
  started a calculation in the closing window (M3). Closing now waits for every job and drops
  late results. The close question names the Monte-Carlo run when that is what runs.
- `calculate()` used `QThread.isRunning()` as its busy test (M4), against the threading rules
  in CLAUDE.md.
- A result computed for the previous project (same numbers of directions and populations) could
  be shown for a newly opened one (M5); results now carry the model generation they belong to.
  Same for anisotropy scans.
- *Use cursors as Q range* worked during a fit, and accepted Q min = Q max (M6).
- Monte-Carlo worker processes now pin BLAS to one thread before they start, as pyIrena does
  (M7); the pool initializer ran too late, after numpy had loaded BLAS.
- Text data files ask for their Q unit (1/Å or 1/nm) and the uncertainty to assume
  when a file has none (M8), once per batch of files, remembering the last choice. A file in
  nm⁻¹ was loaded as Å⁻¹ without a word. The choice is stored with the direction's data source.
- The engine caches are limited by memory (256 MB each), not only by entry count (M9).
- Low-priority items (L1–L14), mostly behaviour after a change:
  - A rejected or unchanged edit in the directions table (e.g. "abc") no longer marks the
    project changed, recalculates and clears the fit errors.
  - During a fit or Monte-Carlo run, *Add data*, *Open*, *New*, *Save results*, the Bernardyn
    export, *Fit*, *Revert fit*, *Uncertainty…* and the demo / test-system entries say in the
    status bar why they do nothing. *Create demo data* no longer writes its files and then opens
    nothing.
  - A malformed project file (`"model"` not an object, a direction that is not an object) is
    reported as an invalid project (`ValueError`) instead of an internal error the GUI did not
    catch. `"model": null` opens an empty model.
  - Save dialogs ask before replacing a file that the dialog itself did not check: typing
    "sample" replaced `sample.anisa.json` without asking (the suffix is added after the
    dialog). *Save project* offers project files only, and a typed `x.anisa.h5` becomes
    `x.anisa.json`, not `x.anisa.h5.anisa.json`.
  - The cursors show a direction's saved Q range right after opening (they sat at the full
    range, and *Use cursors as Q range* then overwrote the saved range). A range with only Q
    min or only Q max is shown too.
  - A failed calculation takes the previous curves and χ² off the screen, and the status bar
    says "Calculation failed (see Log)".
  - Negative measured points (after background subtraction) are no longer drawn on the
    opposite side of the polar plot.
  - "calculation failed" no longer stays in the linear anisotropy view after a later success.
  - Changing the number of threads marks the project changed (it is saved in it).
  - The cap on log-space cells, which bound silently, now warns.
- CI failed on Windows only (T1): git checked out the vendored `raised_buttons.py` with CRLF,
  and the byte-for-byte check against pyIrena failed. A new `.gitattributes` checks out LF
  everywhere (data files and the Igor sources byte for byte), and the check ignores line
  endings.

**Review of 2026-11-15**

- `anisa fit --text` crashed with a `TypeError` when there were no more data points than fitted
  parameters (χ²/dof undefined); it now prints `chi2/dof = n/a`.
- The orientation-grid cap (`MAX_GRID_NODES`) did not apply when the user's own
  `n_alpha × n_omega` exceeded it (e.g. 4000 × 4000 = 16 M nodes, ~30 s and 600 MB per task),
  while still warning that it had. It now always applies.
- The interference factor `1 / (1 + pack · 3j₁(Qη)/(Qη))` gave negative or divergent
  intensities for `pack` above 11.605 (min 3j₁(x)/x = −0.0862). `pack` is now limited to
  0…11.6 (`PACK_MAX`) in the default fit limits, the GUI, and the fit (older projects store
  16 as the limit; it is clipped).
- Formula 4a was badly wrong above Q·R·K ≈ 1.2e4 (relative error 3.5e5 at R = 20 µm,
  Q = 0.1 Å⁻¹): its quadrature was capped at 6000 nodes. The cap is now 50 000 with a
  warning beyond it, the integral is chunked over K so memory stays bounded, and the
  Gauss–Legendre nodes come from `scipy.special.roots_legendre` (O(n), cached) instead of an
  O(n²) eigensolve, so a 10 000-node rule takes ~1 s instead of ~12 s.
- NaN or inf in a direction's Q values made *Calculate* fail (`ValueError`, `OverflowError`) or
  return NaN everywhere. The intensity is now NaN at those points only.
- Unphysical populations (`beta ≤ 0`, `radius ≤ 0`, negative volume fraction, non-finite
  contrast, `eta ≤ 0` or `pack` out of range with interference on) gave negative intensities or
  a `ZeroDivisionError`. New `Population.validate()`, called by the engine, raises a clear
  `ValueError`.
- `null` values in a project JSON (hand-edited or generated files) crashed the loader; they now
  mean "default", for every field.
- Per-direction fit quality in the results file counted the fitted backgrounds of the *other*
  directions as parameters; it now counts the population parameters plus its own background.
- The orientation, K-node and radius-class caps were partly silent (e.g. `n_bins = 2000` was
  used as 400 without a message). Every resolution cap now warns when it binds.
- The anisotropy overlay dropped a measured cut when an intensity next to the requested Q was
  ≤ 0 (log interpolation); it now interpolates linearly there.
- The directions table accepted Q min ≥ Q max (a fit range with no points); the edit is now
  rejected.
- Common spellings of 1/cm (`cm^{-1}`, `cm**-1`, `cm⁻¹`, …) no longer give a "not 1/cm"
  warning.
- `save_results` now refuses a calculated result on different Q values than the data
  (residuals would have been computed from mismatched arrays).
- `benchmarks/convergence.py` restores the engine's resolution constants after a run.

## [0.0.1b2] - 2026-11-13

### Changed
- `requires-python` is now `>=3.10,<3.14`: pip refuses Python 3.14 and newer with a clear message.
  (Aida and some dependencies do not support them yet.)
- README: step-by-step PyPI install for non-experts at the top, with the supported Python versions
  (3.10-3.13) stated prominently.

## [0.0.1b1] - 2026-11-06

First beta release (version number reset from the development placeholder 0.1.0.dev0).

### Added
- **Bernardyn export (Phase 9)**: File → Export Bernardyn package…, `anisa export-bernardyn FILE
  PACKAGE [--recipe raw_iq|guinier|porod|kratky…]` and the `anisa_export_bernardyn` MCP tool
  put data and model curves of all directions on one graph in a self-contained package.
  Bernardyn stays an optional import (public headless API only).
- **MCP server (Phase 8)**, `anisa-mcp` (`anisa[mcp]`, mcp 1.x): eight `anisa_` tools over
  `anisa.api` (list, describe, calculate, fit with Monte Carlo, anisotropy scan, read results,
  test systems). File access confined to `ANISA_DATA_ROOT`; requests capped. In-process and
  stdio round-trip tests.
- **`anisa.api` and the `anisa` command (Phase 7)**: `info`, `calc`, `fit` (`--mc N`,
  `--update-project`, results file written next to the project), `anisotropy` (saved or ad hoc
  scan, `--csv`) and `testdata`. JSON in and out, the same functions the MCP server will call.
- **Results file (Phase 6)**, `anisa.io.results` and File → Save results (HDF5)…: one
  `<name>.anisa.h5` with an NXcanSAS `SASentry` per direction (data, `I_model`, per-population
  curves, residuals, pyIrena fit-quality), shared parameters with limits and standard errors,
  derived quantities, orientation profiles and the full model (pyIrena setup envelope).
  pyIrena opens every direction; File → Open reads the file back with its data. 9 more tests.
- **Test systems with known truth**, `anisa.testsets` (`python -m anisa.testsets FOLDER`, and
  File → Create test system in the GUI): prolate, oblate, prolate + oblate with different
  alignment, dense prolate with interference, isotropic spheres, and a 12-direction case. Each
  writes data, a truth project, a perturbed start project and a `TRUTH.txt`. A fit from the start
  recovers every parameter within 5σ (a test).
- **Calculation indicator** in the status bar: a moving bar and "Calculating…" from the moment an
  edit is pending, then "Up to date (0.12 s)"; "model out of date" when auto-update is off.
- **Anisotropy view (Phase 5)**: `anisa.core.anisotropy` (scans of α_Q or ω_Q at any number of Q
  values, saved in the project; measured cuts that lie on a scan path are interpolated and
  overlaid) and an Anisotropy tab with polar and I(angle) views. 35 more tests (290 in total).
- **GUI (Phase 4)**, `anisa-gui`: main window with a directions table, population tabs (parameters
  with fit flags, limits and errors, size distribution, orientation tables, interference), I(Q)
  with residuals and fit-range cursors, orientation-distribution plots, fit log, project
  open/save/recent, drag-and-drop data, demo data generator, background calculation and fitting
  with progress and cancel, revert, Monte-Carlo uncertainty. 28 GUI tests (255 in total).
- **Fitting (Phase 3)**, `anisa.core.fitting`: `fit` (least squares, bounds, per-population
  flags, progress/cancel), `revert`, `goodness_of_fit`, covariance and `monte_carlo` uncertainties.
  The formula-4c sum over size classes is now one vectorised contraction (fit 1.75x faster).
- **Data I/O and project files (Phase 2)**:
  - `anisa.io.data`: `load_direction` / `reload_direction_data` through pyIrena's public reader
    (NXcanSAS, simple HDF5, text); content fingerprints; wavelength from file metadata.
  - `Direction.q_min` / `q_max` / `fit_mask()` and `DataSource` (data reference).
  - `anisa.io.project`: `save_project` / `load_project` (`*.anisa.json`, atomic, relative data
    paths with absolute fallback, no arrays in the file).
  - `anisa.demo` (`python -m anisa.demo FOLDER`): synthetic three-population, four-direction
    data with known parameters, plus a perturbed starting model.
  - 39 more tests (204 in total).
- **Core engine (Phase 1)**, `anisa.core`:
  - Sample-frame geometry (Allen eq. 1); orientation distributions p(α)·b(ω), parametric or
    table, normalised exactly on the integration grid.
  - Formulas 4c (closed form), 4a (integral) and 4b (series, with the `1/m!` that Allen's printed
    formula and the Igor code lack), all with refraction where applicable.
  - Irena size distributions (Gauss, log-normal, Schulz–Zimm, LSW, Ardell), volume or number
    weighted; interference; surface area, number density.
  - `Engine`: K binning, log-space convolution for 4c with size distributions, Q bands, caching,
    thread pool. No limit on the number of directions or populations.
  - Model dataclasses with JSON round trip (`to_dict` / `from_dict` with defaults).
  - 165 tests against independent references; `benchmarks/convergence.py` and
    `benchmarks/performance.py`; `docs/parameters.md` (Igor ↔ Anisa).
- Project initialised:
  - Packaging (`pyproject.toml`, setuptools, flat `anisa/` layout).
  - Conda environment `anisa` (`environment.yml`), compatible with the pyIrena and Bernardyn
    environments.
  - PySide6-only Qt shim (`anisa/gui/_qt.py`).
  - Package contract tests.
  - GitHub Actions workflows for tests and PyPI publishing.
- `PLAN.md`:
  - Analysis of the Igor AnisoSAS code and the list of its bugs, all to be fixed.
  - Performance strategy.
  - Architecture, GUI design, results format, phases and validation plan.
  - Research note on fitting slit-smeared anisotropic data.
  - Decisions of 2026-11-04.
  - Plan for 3D visualisation of the fitted microstructure (§14, Phase 12).
