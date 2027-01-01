# Anisa code review, 2026-12-24

End-of-year review of Anisa 0.0.1b2 plus the unreleased changes (`main` at `9a9d747`), to
leave a clean base before work continues along [PLAN.md](../PLAN.md). Review only: no package
code was changed and the test suite was not run. The only changes made with this review are
the move of `PLAN.md` into `planning/` and the three references to its path.

Work through this file top to bottom: section 1 is the broken CI, sections 2 to 4 are bugs,
sections 5 and 6 are the harmonisation with pyIrena, Bernardyn and Aida, section 7 lists the
decisions that are yours, and section 9 proposes an order.

## Scope and method

- Read in full: `anisa/core`, `anisa/io`, `anisa/api.py`, `anisa/cli.py`, `anisa/mcp`,
  `anisa/gui` (except the vendored `raised_buttons.py`), the packaging files, both CI
  workflows and the log of the failed CI run.
- Compared against pyIrena 1.3.1, Bernardyn 1.2.1 and Aida as checked out in `~/GitHub`:
  packaging, environment, CI, repository layout, and GUI behaviour.
- Not reviewed: the numerics of `tests/` themselves, `benchmarks/`, `anisa/demo.py`,
  `anisa/testsets.py`, and the Igor source. The accuracy of the engine against its
  references was reviewed on 2026-11-15 and is not repeated.
- Items still open from the review of 2026-11-15 (PLAN.md §13.1) are not repeated here.

Each finding has a label:

- **Reproduced**: a throwaway script showed the behaviour (`anisa` conda env, macOS,
  offscreen Qt). The scripts are `/tmp/anisa_review/check.py` and `check2.py`; they are not
  part of the repository.
- **Read**: the code is unambiguous, but it was not run.
- **Plausible**: likely from the code, but it depends on something not checked here (Windows,
  Qt event timing, the BLAS library).

Severity: **High** = a wrong result shown without notice, or a failure in normal use.
**Medium** = wrong or confusing behaviour in common situations. **Low** = edge cases.

## Summary

| ID | Finding | Label |
|---|---|---|
| T1 | CI fails on Windows: line endings in the vendored-file check | Read (CI log) |
| H1 | The Cancel button is disabled for the whole fit and Monte-Carlo run | Reproduced |
| H2 | Removing or duplicating a direction raises in the plot and skips the recalculation | Reproduced |
| H3 | Engine accuracy warnings never reach the GUI user or the MCP agent | Read |
| H4 | Polydisperse spheres are up to 6 % wrong above Q ≈ 0.15 Å⁻¹ at ordinary sizes | Reproduced |
| H5 | Monte-Carlo errors can be assigned to the wrong parameters | Read |

**Status 2026-12-30:** T1, H1–H5, M1–M9 and L1–L14 are fixed (branch `fix/review-2026-12-24`,
pull request #1). The harmonisation is done on branch `harmonise/pyirena-family`: P1–P7, P10,
S1–S6 and G1–G30, following the decisions of section 7 (recorded there). P8 and P9 (the
documentation site) are planned in PLAN.md §13.4; G31–G34 stay in the plan. S2: the CHANGELOG
is restructured. Both branches were merged (pull requests #1 and #2) and released as 0.0.1b3
on 2026-12-30. H4 was resolved differently from the fix proposed below, see the note there.

Then 9 medium and 14 low findings. Most fixes are one to twenty lines. The harmonisation
sections list about 20 trivial and 20 small items; the largest missing piece is the shared
documentation toolchain.

---

## 1. Fix the tests (do this first)

### T1. CI fails on Windows only — Read (CI log of run 46478973347)

- [x] **Failing test:** `tests/test_gui_theme.py::test_vendored_copy_matches_pyirena_of_same_version`,
  in both Windows jobs (`test` and `test-gui`). Everything else passes there (322 and 373
  tests). The last green run is `392a8f1`; the test arrived with `5cc4754`.
- **Cause:** the test compares `anisa/gui/raised_buttons.py` byte for byte with the copy in
  the installed pyIrena. On the Windows runner git checks Anisa out with CRLF line endings
  (`core.autocrlf`), while the pyIrena wheel from PyPI has LF. The log shows it directly:
  `b'"""\nraised...' == b'"""\r\nrais...'`, "At index 3 diff". The file content is identical
  (`sync_raised_buttons.py` reports `ok Anisa v0.5.0`).
- **Fix, two parts (both small):**
  1. Add `.gitattributes` at the repository root so every platform checks out LF:
     ```
     * text=auto eol=lf
     *.h5 binary
     *.png binary
     *.ico binary
     *.icns binary
     ```
     Then run `git add --renormalize .` once (expected to change nothing).
  2. Make the test independent of the checkout, for people who clone with their own git
     settings: compare `read_bytes().replace(b"\r\n", b"\n")` on both sides.
- **Why both:** part 1 removes the cause, and also keeps the SHA-256 content fingerprint of
  any text data file in `testdata/` the same on every platform. Part 2 keeps the test from
  failing for a reason that is not drift.
- None of the sibling repositories has a `.gitattributes`, and none has a byte-for-byte test
  against pyIrena, which is why only Anisa fails. The file is worth adding to them too.
- The two earlier fix attempts (`c4aaa40`, `9a9d747`) repaired other failures; this is the
  only one left.

---

## 2. High

### H1. The Cancel button is disabled while a fit or Monte-Carlo job runs — Reproduced

- [x] **Where:** `anisa/gui/main_window.py:487` (`self.left.setEnabled(not busy)`); the
  button is added to the same container at `:199-207`.
- **What happens:** press *Fit* or *Uncertainty…*. The Cancel button appears, greyed out,
  and cannot be clicked. Qt disables every child of a disabled parent. The only way to stop
  a long job is to close the window.
- **Why the tests miss it:** `tests/test_gui.py` calls `window._cancel_running()` directly.
- **Fix:** move the progress row out of `left`, or disable the three boxes and the button row
  instead of `left`. Add a test that asserts `cancel_button.isEnabled()` while busy.

### H2. Removing or duplicating a direction raises in the plot — Reproduced

- [x] **Where:** `anisa/gui/plots.py:156` and `:222`; `anisa/gui/main_window.py:428-435`.
- **What happens:** load three data files with different numbers of points and remove the
  first. `ValueError: operands could not be broadcast together with shapes (70,) (50,)`.
  The exception leaves `_on_structure_changed` before it schedules the recalculation, so the
  plot is half drawn, the model is stale and the indicator still says "Up to date". Every
  row selection raises again until *Calculate* is pressed.
- **With equal point counts** nothing raises, but each direction is drawn with its old
  neighbour's model curve until the recalculation finishes. The demo data hide this.
- **Cause:** `last_result` is kept after a structure change and paired with the directions by
  index.
- **Fix:** set `last_result = last_stats = None` in `_on_structure_changed`. In `update_plot`,
  use `calc` only when the result has as many directions as the model and
  `calc.q.shape == np.shape(direction.q)` (`statistics_from_result` already does this).

### H3. Engine accuracy warnings never reach the GUI user or the MCP agent — Read

- [x] **Where:** `anisa/gui/workers.py` (no warning handling); `anisa/gui/main_window.py`
  catches warnings only around file loading (`:855`, `:942`, `:992`); `anisa/api.py` returns
  no warnings.
- **What happens:** the repository rule is "every cap warns; a silent cap is a wrong result".
  The engine does warn (`RuntimeWarning`), but in the GUI the warning goes to stderr of a
  worker thread. A user who started `anisa-gui` from an icon never sees it, and the plot
  shows the capped result as if it were converged. The MCP server has the same gap: the
  agent receives the numbers without the warning. Only the command line shows it.
- **How often:** not rare. An oblate population with R = 1500 Å, β = 0.3, the size
  distribution of H4 and data to Q = 1 Å⁻¹ hits the orientation-grid cap; see H4 for the
  radius-class cap.
- **Fix:**
  - GUI: wrap the job in `warnings.catch_warnings(record=True)` inside `TaskThread.run`,
    send the distinct messages with the result, and show them in the Log tab and as a
    warning-coloured status. Mark the calculation indicator ("capped") while they apply.
  - API: collect the same way and return `"warnings": [...]` from `calculate`, `fit` and
    `anisotropy`.

### H4. Polydisperse spheres are inaccurate at high Q for ordinary sizes — Reproduced

- [x] **Where:** `anisa/core/engine.py:405` (`... and not spherical`) and `:421-430`
  (`MAX_RADIUS_CLASSES = 400`).
- **What happens:** a spherical population (β = 1) with a size distribution uses the direct
  sum over radius classes, capped at 400 classes. For R = 1500 Å, log-normal with
  `sdeviation` 0.4, and Q up to 1 Å⁻¹, 3820 classes are needed. Measured against the same
  calculation with the cap lifted: the error exceeds 1e-4 from Q = 0.15 Å⁻¹ and reaches
  6.3 % at Q = 0.63 Å⁻¹. The accuracy target is 1e-4. The engine warns, but see H3.
- **Why spheres:** spheroids with formula 4c go through the log-space convolution, which does
  not have this limit. Spheres are excluded from it, although a combined USAXS and SAXS range with
  polydisperse spheres is the most common case of all.
- **Fix to evaluate:** let β = 1 with formula 4c use the log-space path with a single K node
  (the orientation grid is not needed). By reading, `_bin_on_ln_k` handles β = 1, but this
  was not run. Confirm with `benchmarks/convergence.py` and add a test against scipy
  quadrature at high Q·R.
- **Remains after the fix:** formulas 4a and 4b with a size distribution still use the direct
  sum (needed 1146 classes in the same example at Q ≤ 0.3 Å⁻¹). Raise the cap there or
  document the limit.
- **Resolved (2026-12-30), not as proposed above.** Jan: 1e-4 is not a meaningful target for
  most real systems, about 1 % is acceptable; calculation time matters more, so keep a cap,
  tell the user, and let the user's *Radius cells* decide. Measured: the log-space path would
  need about 23 000 cells in this example (uniform in ln R), more than the direct sum, so it was
  not used. The direct sum for 4c spheres is one vectorised contraction, cheap even at
  thousands of classes (5000 classes, 200 Q points: under 10 ms), so for 4c the cap went from
  400 to 20 000 (`MAX_RADIUS_CLASSES`). With 4a and 4b each class costs a full form-factor
  evaluation (400 classes, β = 0.5, formula 4b, Q ≤ 0.1 Å⁻¹: 30 s), so the engine still stops
  at 400 on its own (`AUTO_RADIUS_CLASSES_REFRACTION`). A larger `n_bins` is used as entered,
  up to 20 000, and the warning (via H3) says how many classes are needed and up to which Q
  the result is accurate.

### H5. Monte-Carlo errors can be assigned to the wrong parameters — Read

- [x] **Where:** `anisa/core/fitting.py:550` (`fit(model)` inside `_monte_carlo_run`) and
  `:587`; `anisa/gui/main_window.py:1008-1013` (`_fit_is_current`) and `:754`.
- **What happens:** `monte_carlo` takes the parameter list from the fit result, but each run
  refits whatever is flagged in the model at that moment. The GUI check before
  *Uncertainty…* compares only the values of the fitted parameters.
  - Fit radius and β, untick β, press *Uncertainty…*: the result has one column,
    `_show_errors` raises `IndexError`, nothing is shown, and `last_fit.report()` raises from
    then on.
  - Tick one more parameter that sorts earlier: the standard deviations are shifted to the
    wrong parameters, on screen and in the Log, with no error.
- **Fix:** in `monte_carlo`, set the fit flags of each trial model to exactly
  `result.parameters`, or raise `ValueError` when `active_parameters(model)` differs from
  them. The docstring already promises that the result "fixes which parameters vary". See
  also M1.

---

## 3. Medium

### M1. Stale fit errors and statistics are saved after an edit — Read

- [x] **Where:** `anisa/gui/main_window.py:1008-1013`, used at `:1037`.
- **What happens:** fit the radius, then change β, Δρ, a Q range, a *Use* flag or the
  formula, then *Save results*. `params_std` and `/anisa/fit` (χ², number of points) in the
  file describe a model that no longer exists. The displayed errors are cleared, but
  `last_fit` and the *Uncertainty…* button stay active.
- **Fix:** keep `model.to_dict()` (or a revision counter) from the moment the fit finished
  and compare that in `_fit_is_current()`. This also closes the GUI side of H5.

### M2. Typing nothing rounds a fitted value to six digits — Reproduced

- [x] **Where:** `anisa/gui/widgets.py:34` and `:77-89`.
- **What happens:** after a fit the radius is 1234.56789 and the field shows `1234.57`.
  Click the field and press Enter. The model value becomes 1234.57, the project is marked
  changed, the fit errors are cleared and *Uncertainty…* answers "Model changed". The same
  applies to limits, Δρ, the wavelength and the size parameters.
- **Fix:** in `_commit`, treat `text == format_number(self._value)` as no change.
- `anisa/gui/anisotropy_tab.py:228` and `:305-312` have the same pattern with `{q:g}`.

### M3. Closing the window can leave a thread running — Read

- [x] **Where:** `anisa/gui/main_window.py:1155-1165`.
- **What happens:** `thread.wait(10_000)` ignores its return value. Calculation and
  anisotropy jobs never poll `cancelled`; a fit polls once per evaluation; Monte Carlo waits
  for the runs in flight (PLAN.md §13.1). A job longer than 10 s survives, and the `QThread`
  is destroyed while running. After the wait, `processEvents()` delivers a queued
  `_fit_done`, which starts a new calculation in the closing window.
- **Fix:** set a `_closing` flag that the done handlers and `calculate()` check, and loop on
  `wait()` until it returns True.
- The close dialog says "A fit is still running" for a Monte-Carlo job too.

### M4. `calculate()` uses `isRunning()` as its busy test — Read (rule violation)

- [x] **Where:** `anisa/gui/main_window.py:565`.
- **What happens:** this is the pattern CLAUDE.md forbids. Between the end of `run()` and the
  delivery of `finished`, a second thread can start; the first thread's handler then clears
  `_calc_thread`, and the indicator says "Up to date" while a calculation runs. The
  anisotropy path does it correctly (`is not None`).
- **Fix:** test `is not None`, and in `_calculation_finished` clear the reference only when
  `self.sender() is self._calc_thread`.

### M5. A result from the previous project can be shown for the new one — Read

- [x] **Where:** `anisa/gui/main_window.py:581-585`.
- **What happens:** the check for a stale result compares only the number of directions and
  populations. Open another project with the same counts while a calculation runs (demo
  truth, then demo start): the old curves and χ² are attached to the new model. With
  *Update automatically* off they stay.
- **Fix:** a generation counter, incremented on open, new and structure change, captured by
  the job and compared in `_calculation_done`. Same for the anisotropy result.

### M6. The Q range can be changed during a fit — Read

- [x] **Where:** `anisa/gui/main_window.py:455-463`.
- **What happens:** *Use cursors as Q range* has no busy guard and sits in the plot, which
  stays enabled. The fit result is then applied to a model with another range. The cursor
  path also accepts Q min = Q max, which the table rejects.
- **Fix:** return early when busy; reject `low >= high`.

### M7. Monte-Carlo workers are probably not pinned to one BLAS thread — Plausible

- [x] **Where:** `anisa/core/fitting.py:528-535` and `:610-614`.
- **What happens:** the thread variables are set in the pool *initializer*. To run it, the
  worker must first import `anisa.core.fitting`, which imports numpy, and the BLAS libraries
  read these variables when they load. pyIrena sets them in the parent before the pool
  starts (`pyirena/core/modeling.py:85-103`, `_limit_blas_threads`), for exactly this
  reason. The docstring here says "as in pyIrena's Modeling tool", which it is not.
- **Effect:** oversubscribed CPUs and slower Monte Carlo, not wrong numbers.
- **Fix:** copy pyIrena's context manager and wrap the pool in it.

### M8. Text data in other Q units load as Å⁻¹ without a question — Read

- [x] **Where:** `anisa/gui/main_window.py:857`.
- **What happens:** the GUI always calls `load_direction` with `q_unit="1/A"` and
  `error_fraction=0.05`. A `.dat` file in nm⁻¹ loads with Q wrong by a factor of 10 and no
  warning. The API has both arguments; the GUI offers neither.
- **Fix:** ask once per text file, and store the answer in the `DataSource`, which already
  has the fields.

### M9. The engine caches are limited by entry count, not by memory — Plausible

- [x] **Where:** `anisa/core/engine.py:347-351`.
- **What happens:** each of the four caches holds up to 256 entries. One entry of `_x` or
  `_weights` is an orientation grid of up to 4 000 000 doubles (32 MB). A 73-point
  anisotropy scan creates 73 geometries per Q band. At the grid cap that is several GB in
  the worst case; at the default grid (64 × 128) it is negligible.
- **Fix:** limit by bytes (sum of `nbytes`) with a budget of a few hundred MB. Check with
  `benchmarks/performance.py` that a fit keeps its cache hits.

---

## 4. Low

- [x] **L1. A rejected table edit still marks the project changed** — Read.
  `anisa/gui/directions_panel.py:251-254` restores the cell, but `_item_changed` still emits
  `changed`. Typing "abc" wipes the fit errors and starts a recalculation. Let
  `_edit_number` return a bool.
- [x] **L2. Busy guards return silently** — Read. *Add data*, *Open*, *New*, *Save results*
  and the Bernardyn export do nothing during a fit (`main_window.py:846`, `917`, `939`,
  `1017`, `1051`). "Create demo data" writes the files, logs "Opening the start; press Fit"
  and opens nothing. Show a status message or disable the actions.
- [x] **L3. `open_project` catches only `OSError` and `ValueError`** — Read.
  A project with `"model": null` raises `AttributeError` in `_resolve_sources`
  (`anisa/io/project.py:148-149`); the user sees no dialog. Validate in `load_project` and
  raise `ValueError`.
- [x] **L4. Save dialogs can overwrite without asking** — Plausible. The suffix is appended
  after the dialog's own overwrite check (`project.py:42`, `results.py:77`): typing "sample"
  replaces `sample.anisa.json` silently. The *Save project* filter also offers `*.anisa.h5`,
  which writes `x.anisa.h5.anisa.json`.
- [x] **L5. The saved Q range is not shown by the cursors on first load** — Read.
  `main_window.py:440-446` sets the cursors before they exist, so they sit at the full
  range; pressing *Use cursors…* then overwrites the saved range. `if d.q_min and d.q_max`
  also ignores a range with one limit.
- [x] **L6. A failed calculation leaves the old curve on screen** — Read.
  `main_window.py:595-598` writes to the Log and a label only. An invalid size parameter
  (for example the Ardell parameter outside 2 to 3, which the editor does not check) leaves
  the previous curves and χ² with no out-of-date mark.
- [x] **L7. Negative measured points appear on the opposite side of the polar plot** — Read.
  `anisotropy_tab.py:435`. After background subtraction a value can be negative; it is drawn
  at |r| and angle + 180°. Drop such points, as the linear view does.
- [x] **L8. The anisotropy message is never cleared in the linear view** — Read.
  `anisotropy_tab.py:388-393`. "calculation failed" stays after a later success.
- [x] **L9. Changing the thread count does not mark the project changed** — Read.
  `directions_panel.py:415-416`; `n_threads` is saved in the project.
- [x] **L10. The floor on the log-space cell width binds without a warning** — Reproduced.
  `engine.py:490`. In the one case tested (R = 20 000 Å, log-normal 0.6, β = 1.01, Q = 1 Å⁻¹)
  the effect was 3e-8, so this is a breach of the "every cap warns" rule, not a wrong
  result. Add the warning. `_bin_on_k` (`:313`) can likewise exceed `MAX_K_NODES` without a
  warning for β below about 5e-6.
- [x] **L11. Fit-quality entries are in the wrong order from 100 directions on** — Read.
  `anisa/io/results.py:428` sorts `dir100` before `dir11`. Sort by the number.
- [x] **L12. `null` in a hand-edited project is handled unevenly** — Read.
  `DataSource.from_dict` (`anisa/core/model.py:293-304`) turns `"variant": null` into the
  string `"None"` and raises on `"error_fraction": null`; every other reader uses `_get`.
  `load_results` gives no warning for a file with a newer `schema_version`; `load_project`
  does.
- [x] **L13. The MCP path guard does not cover data paths stored in a project** — Read.
  `anisa/mcp/tools.py` confines the tool arguments to `ANISA_DATA_ROOT`, but `load_project`
  follows `source.path` and `path_absolute` from the file. The tools cannot write such a
  project, so it needs a project that is already inside the root. Check the resolved
  sources against the root too.
- [x] **L14. `UserState.save` is not atomic and the override is not expanded** — Read.
  `anisa/gui/state.py:19-20` and `:65`. Bernardyn writes through a temporary file and
  `os.replace`; pyIrena applies `.expanduser()` to its override.

---

## 5. Harmonisation: packaging, environment, CI, repository

What already matches: `pyproject.toml` (build system, ruff, pytest settings, extras) follows
pyIrena almost line for line; ruff settings are exactly the house standard; `environment.yml`
follows the "conda for the numerical stack, pip for Qt" rule; `raised_buttons.py` is
byte-identical in all four repositories; `gui/icon.py` matches Bernardyn's; `.gitignore` is
clean and nothing unwanted is tracked.

| ID | Item | Anisa now | The others | Cost |
|---|---|---|---|---|
| P1 | CI action versions | `checkout@v4`, `setup-python@v5` (Node 20 deprecation notice in every run) | all three use `@v7` | trivial |
| P2 | SciPy floor | `scipy>=1.8` next to `numpy>=2.0` | pyIrena `>=1.13`, the first release built for NumPy 2 (already the real floor through the pyIrena dependency) | trivial |
| P3 | `tests/__init__.py` | absent | present in all three | trivial |
| P4 | `anisa-gui` entry point | `[project.scripts]`: opens a console window on Windows | Bernardyn and Aida use `[project.gui-scripts]` (pyIrena does not). `tests/test_package.py:100-101` must change with it | trivial |
| P5 | Test isolation | `tests/conftest.py` says GUI state never touches the home folder, but only two tests set `ANISA_STATE_DIR` | pyIrena: session-wide autouse fixture; Aida: `aida_home` fixture | small |
| P6 | `qapp` fixture | defined in `test_gui.py`; three other test files build their own `QApplication` | session-scoped in `conftest.py` (Bernardyn, Aida) | small |
| P7 | Log file and exception hook | none: `app.py` configures nothing, so on Windows a slot exception or a worker traceback goes nowhere | pyIrena `logging_setup.setup_logging()` → `~/.pyirena/logs/`; Bernardyn `configure_logging()` + `install_exception_hooks()`; Aida the same | small |
| P8 | Documentation toolchain | none; `docs/` holds two loose Markdown files; Help opens GitHub | all three carry the same set from `jilavsky-docs/templates/package-docs`: `.readthedocs.yaml`, `docs/conf.py`, `docs.yml`, `dependabot.yml`, `<pkg>/_docs.py`, `tests/test_help_targets.py`, `scripts/make_doc_screenshots.py` | medium |
| P9 | `Documentation` URL in `pyproject.toml` | absent | all three point to `jilavsky-docs.readthedocs.io/projects/<pkg>/` | trivial, after P8 |
| P10 | Agent instructions | all in `CLAUDE.md` | pyIrena and Aida keep the content in `AGENTS.md` with a pointer `CLAUDE.md`; Bernardyn has neither | small, optional |

Stale or wrong in the repository itself:

- [x] **S1.** `README.md` (uncommitted) links to `docs/files.md`, which is untracked: commit
  both together, with a CHANGELOG line.
- [x] **S2.** `CHANGELOG.md` `[Unreleased]` has two `### Changed` sections (lines 13 and 62),
  and holds five commits of fixes. The text calls them "0.0.1b3" while `pyproject.toml`
  says `0.0.1b2`. Release 0.0.1b3 once T1 and the High items are fixed.
- [x] **S3.** `README.md:139-140` lists 8 MCP tools; there are 9 (`export_bernardyn`).
- [x] **S4.** `README.md:84` and `:191` use relative links, which break on PyPI.
- [x] **S5.** CLAUDE.md "Layout" does not mention `planning/`. The global rule "every repo
  carries `PLAN.md`" is now met by `planning/PLAN.md`; the other three keep `PLAN.md` at the
  root with a `planning/` folder beside it.
- [x] **S6.** The local `anisa` conda env has pyIrena 1.2.1 from PyPI, not the 1.3.1
  checkout. That is inside the pin, but GUI reuse proposed below must be checked against the
  lowest pinned version.

Where the three siblings disagree, there is nothing to follow, so nothing is proposed: the
Python cap, the build backend (Aida uses hatchling), how `__version__` is defined, the
PySide6 pin, the publish workflow layout, README structure, and changelog heading style.

---

## 6. Harmonisation: GUI behaviour

What already matches: pyqtgraph on white through `make_sas_plot`, the pyIrena theme and
button roles, the raised buttons, the icon family, drag and drop through
`enable_file_drop`, JSON state under `~/.anisa/` (no `QSettings` anywhere in the family),
the Save / Discard / Cancel dialog, and a `QThread` job pattern like pyIrena's `FitWorker`.

### 6.1 Trivial (under ten lines each)

- [x] **G1. Model curves are missing from the legend and from CSV / ITX export.** Data
  curves have `name=`, model curves do not (`plots.py:198-203`), and pyIrena's export writes
  only named curves when any exist. Name them `"<label> model"`.
- [x] **G2. Exports lose the uncertainties.** Call `tag_curve_uncertainty(item, dI)`
  (`pyirena/gui/plot_export.py:226`) on the data curve.
- [x] **G3. Graph exports open in pyIrena's last folder.** Pass
  `export_folder=lambda: self.state.folder("results")` to `make_sas_plot`.
- [x] **G4. Orientation plots have no export menu and no zoom memory** (`plots.py:280-290`).
  `attach_plot_export` and `track_user_view`.
- [x] **G5. The directions table has no copy / CSV menu.** `attach_table_copy(table)`
  (`pyirena/gui/table_utils.py:467`); pyIrena does this for every table.
- [x] **G6. No visible Help button.** pyIrena has a red "? Help" at the top right of the
  control column; Bernardyn and Aida have "Documentation". Role `help`.
- [x] **G7. About dialog** has no `AboutRole` and no documentation link.
- [x] **G8. Shortcuts are string literals.** Ctrl+F is *Fit* (normally Find), Ctrl+E is *Save
  results* (Bernardyn: export image), there is no Ctrl+W. Use
  `QKeySequence.StandardKey` and `install_standard_shortcuts`.
- [x] **G9. Residual zero line** is solid grey; pyIrena uses black dashed (`plots.py:123`).
- [x] **G10. Uncertainty column** is headed "± σ" with an empty placeholder; pyIrena's Carbon
  tool and PLAN.md §5 use "± std" with "—". The limit fields are 64 px wide and clip
  `1.23457e-05`; pyIrena uses 80 to 90 px.
- [x] **G11. Cancelling** does not disable the Cancel button, and the next progress signal
  overwrites "Cancelling…". "Uncertainty failed" is not written to the Log, "Fit failed" is.
- [x] **G12. Log font:** `setFamily("Menlo, Consolas, monospace")` is read as one family
  name; use `setFamilies([...])`.
- [x] **G13. Use pyIrena's curve picker** `prompt_dataset_choice` in place of
  `CurveChooserDialog`, and its file-type table in place of the `DATA_FILTER` literal.

### 6.2 Small (one file, under about sixty lines)

- [x] **G14. Numbers cannot be nudged.** `NumberEdit` is type-only. pyIrena fields change
  with the mouse wheel and arrow keys (1 %, Shift 10 %, Ctrl 0.1 %). Subclass
  `pyirena.gui.nudge_field.NudgeField` and keep `_commit`. Do not use
  `ScrubbableLineEdit`: it clamps to ≥ 0, wrong for angles.
- [x] **G15. Invalid input reverts without a word.** Add a `rejected(str)` signal routed to
  the status bar, as `QRangeFields.message` does. A decimal comma ("0,5") is the common case.
- [x] **G16. No "Fix limits?" button and no "No limits?" checkbox.** pyIrena sets 0.2× to 5×
  of the value, clamped to the hard bounds (`modeling_panel.py:1206-1240`).
- [x] **G17. A fitted value that sits on its limit is not marked.** `ParameterResult` already
  has `at_lower` / `at_upper`; copy `mark_pinned` (`carbon_fit_panel.py:525-541`).
- [x] **G18. The number of Monte-Carlo runs is asked in a dialog.** pyIrena has a "Passes:"
  spin box beside the button, default 10.
- [x] **G19. Cancel is a separate button.** pyIrena turns the *Fit* button itself into a red
  *Cancel Fit* (`fit_worker.py:136-171`). Doing this also fixes H1.
- [x] **G20. No save or load buttons in the control column.** pyIrena has "Store in File",
  "Load Setup from File…", "Save / Load params to JSON" and "Reset to Defaults". The
  functions exist already; only File-menu entries call them.
- [x] **G21. "Update automatically" and "Show single populations" are hidden** in the
  collapsed settings box. pyIrena has them directly above the action buttons.
- [x] **G22. The fit result is a status-bar message that disappears after 8 s.** pyIrena
  keeps a coloured status label under the graph and a "Fit Results" group (χ², χ²/dof,
  DOF). Anisa's permanent label shows χ²/N while the fit message shows χ²/dof: two
  statistics with similar names.
- [x] **G23. No session restore.** Each start is an empty model. Bernardyn reopens the last
  workspace, pyIrena panels reload their state. Reopen the last project and remember the
  two check boxes and the active tab (PLAN.md §5 promises `save_state` / `load_state`).
- [x] **G24. Window geometry** uses raw `saveGeometry()`: no check that the screen still
  exists, no Shift-reset. pyIrena's `install_window_state` does all of it, but writes into
  `~/.pyirena/`. See decision D5.
- [x] **G25. Anisotropy linear view** is destroyed and rebuilt on every redraw, so the zoom
  is lost and there is no export menu (`anisotropy_tab.py:320-347`). Build it once.
- [x] **G26. Polar plots cannot be copied or saved** (context menu switched off). Add
  buttons that call `save_widget_image` (`plot_export.py:482`).
- [x] **G27. Typed Q min / Q max do not move the cursors**, and moving the cursors does
  nothing until the button is pressed. pyIrena couples them live (`q_range_ui.py`).
- [x] **G28. Tooltips are sparse** (31 in the whole GUI): none on Add / Duplicate / Remove,
  the size-distribution fields, Cancel or the scan buttons.
- [x] **G29. Spin boxes recalculate on every typed digit**; use `setKeyboardTracking(False)`.
  The mouse wheel over the population scroll area can change the size-distribution type.
- [x] **G30. Several full replots per added file**: `rebuild` emits `current_changed` twice
  and `append_direction` emits `structure_changed` per file. Batch them.

### 6.3 Medium and larger (plan, do not squeeze in) — done 2027-01-01

- [x] **G31.** Background, Δρ and the size-distribution parameters have no Fit? / limits / ± row
  (PLAN.md §5 lists the grid for every fittable parameter; Δρ is already in §13.1).
- [x] **G32.** Copy / Save Markdown report and "Results to graph", as in pyIrena
  (`make_report_buttons`, `add_plot_annotation`). Needs a report provider.
- [x] **G33.** A file-list browser with the shared filter, as in pyIrena and Bernardyn. Optional
  for a handful of directions.
- [x] **G34.** Up / Down reordering of directions (listed in PLAN.md §5).

### 6.4 Candidates to promote in pyIrena instead of copying (PLAN.md §13)

`sas_plot._draw_error_bars` (private; Anisa re-implements it as `error_segments`),
`plot_iq_data` with `brush=` and `reset_view=` parameters, the six-column parameter row of
the Carbon tool, and `install_window_state` / `setup_logging` with a configurable folder.

---

## 7. Decisions needed from Jan

**Decided 2026-12-30:** D1 descriptive labels, Igor names in tooltips and the fit report (the
AGENTS.md rule changed accordingly); D2 pyIrena's rescaled residuals r′; D3 pyIrena's button
names; D4 *Update automatically* off by default; D5 Anisa keeps its own `~/.anisa/` (log file
and exception hooks copied from Bernardyn, window-state checks done locally, no pyIrena change);
D6 the documentation site later (PLAN.md §13.4).

- **D1. GUI labels and the Igor names.** CLAUDE.md says labels keep "Radius, Volume Fract,
  Beta, Delta rho, P alpha par 1…". The GUI has "Radius R (Å)", "Volume fraction", "Aspect
  ratio β", "Contrast Δρ (cm⁻²)", "Peak α (°)", "Sharpness n", "Isotropic floor"
  (`population_editor.py:162-178`, `267-289`), and the fit report uses the JSON paths
  ("Pop 1: volume_fraction"). Either change the rule, or put the Igor names in the labels
  or at least in the tooltips and the report.
- **D2. Residuals.** Anisa plots `(I − model)/σ`. Every pyIrena tool plots the rescaled
  residual r′ with the label "Residuals r' (rescaled)" and adds a quality suffix (σ scale,
  largest misfit) to the fit message (`quality_display.py`). This changes what is shown,
  so it is your call.
- **D3. Button names.** *Calculate* / *Revert fit* / *Uncertainty…* against pyIrena's
  *Graph Model* / *Revert back* / *Calc. Uncertainty (MC)*. PLAN.md §5 chose "Revert fit"
  on purpose, after Igor's "Reverse fit". Tests match the text.
- **D4. Default of "Update automatically".** On in Anisa, off in pyIrena.
- **D5. Shared folders.** Reusing pyIrena's window-state and logging helpers as they are
  puts Anisa's geometry and log into `~/.pyirena/`. Accept that, or give the helpers a
  folder argument in pyIrena first.
- **D6. Documentation site** (P8): when to adopt the jilavsky-docs template. G6 and the
  Help menu depend on it.

---

## 8. Checked and found correct

So the next review need not repeat them:

- Qt is imported only through `anisa/gui/_qt.py`; no button background stylesheets; no
  PyQt6; no Qt or matplotlib in `core`, `io`, `api`, `cli` or `mcp`.
- Workers run on deep copies; `_threads` and `_reap_threads` follow the rule; worker
  exceptions reach `failed`; `finished` always clears the busy state.
- All h5py files are opened in `with` blocks. Project and results files are written through
  a temporary file and a rename.
- `_LRU` single-flight logic: a failed computation releases its waiters, which then retry.
- `_cubic_deposit` index bounds for `_bin_on_k` and `_bin_on_ln_k`, including β = 1.
- Formula 4b at Q = 0 with c up to 9.5: finite (suspected underflow did not occur).
- `fit_quality_metrics` with an empty fit mask returns a valid empty record.
- `fit()` restores the start values on any exception, and on cancel returns the best point.
- The MCP path guard for tool arguments (`..`, absolute paths, symlinks).
- `python -m anisa.gui` is safe with the `spawn` start method.
- No TODO, FIXME or XXX comments in the package.

---

## 9. Suggested order

1. **T1**, then confirm CI is green on all platforms.
2. **H1, H2, H5 + M1, M2**: GUI fixes of a few lines each, each with a regression test.
3. **H3**, then **H4**: surface the warnings first, then remove the commonest cause. Rerun
   `benchmarks/convergence.py` and `performance.py` after H4.
4. **M3 to M7**, and the Low items that are one-liners (L1, L9, L10, L11, L12, L14).
5. **P1 to P7** and **S1 to S5**, then release 0.0.1b3.
6. **G1 to G13** in one pass (all trivial), after checking each pyIrena helper exists in
   1.2.1 or raising the pin.
7. Decisions **D1 to D6**, then the small GUI items of 6.2 that depend on them.
8. **M8, M9**, the documentation toolchain (P8), and section 6.3 as part of the plan.
