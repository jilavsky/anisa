# AGENTS.md — Anisa

Instructions for coding agents (Claude Code reads them through `CLAUDE.md`). Anisa models SAS
from anisotropic spheroid populations, measured along several Q directions. It is the Python
successor of Igor AnisoSAS. Jan's cross-repo conventions are in `~/.claude/CLAUDE.md` and are
not repeated here.

## Read first
- **[PLAN.md](PLAN.md)** — the plan, phases, every open item in one list (§0), decisions (§12),
  to-do details (§13). Tick an item in §0 and in its section when it is done. §2 describes what
  the Igor code computes; §2.8 lists the Igor bugs and how Anisa fixes them.
- `planning/` — reviews and design notes beside the plan, e.g.
  [planning/code-review-2026-12-24.md](planning/code-review-2026-12-24.md) (bugs, house-rule
  gaps, GUI harmonisation with pyIrena / Bernardyn / Aida).
- `Igor source/ASAS_*.ipf` — the original Igor code. Files use CR line endings; read them
  with `tr '\r' '\n' < file`.
- `Igor source/Theory AnisoSAS.pdf` — Allen's theory notes. They are local only (gitignored,
  absent in fresh clones). Equation numbers (1)–(7) are used in docstrings.

## Layout
- `anisa/core` — numpy/scipy only (plus `pyirena.core.distributions` for size distributions).
  `engine.py` is the calculation engine (its module docstring explains the algorithms);
  `model.py` the dataclasses (project schema, `HARD_LIMITS`, `PARAMETER_NAMES` with the Igor
  names); `report.py` the Markdown report behind *Copy results* / *Save report…*. `anisa/io` — `data.py` (reads only through `pyirena.io`),
  `project.py` (`*.anisa.json`), `results.py` (`*.anisa.h5`, format in PLAN §6; group names are frozen). `anisa/demo.py` — synthetic data
  (`python -m anisa.demo`), also the fixture for fitting tests; `anisa/testsets.py` — catalogue of
  test systems with known truth (simple to complicated).
- `anisa/api.py` (JSON in/out functions) and `anisa/cli.py` (the `anisa` command) are the headless
  surface: no Qt, and the CLI and MCP server share the API; keep return values JSON-serialisable
  (test_cli checks this).
- `anisa/mcp/tools.py` — the MCP tools as plain functions (path guard to `ANISA_DATA_ROOT`, no
  `mcp` import); `anisa/mcp/server.py` only registers them with FastMCP (mcp 1.x, `anisa[mcp]`).
- `benchmarks/` — `convergence.py` (accuracy against an independent brute force) and
  `performance.py`. Re-run both after any change to the engine's numerics. `anisa/benchmark.py`
  (`python -m anisa.benchmark`) times calculation, fit and Monte Carlo cold with peak memory on
  any machine; results per machine go in `benchmarks/RESULTS.md`.
- `tests/test_regression.py` — Anisa's own output for fixed models, stored in
  `tests/data/regression_values.json` (1e-8). If an engine change moves it, it must be an
  explained fix: regenerate with `python -m tests.test_regression --write` and say why in the
  CHANGELOG.
- `docs/` — the documentation site (Read the Docs, jilavsky-docs template): `reference/parameters.md` is the Igor ↔ Anisa parameter mapping, `reference/files.md` what each saved
  file contains.
- `anisa/gui` — PySide6, imported only through `anisa/gui/_qt.py`. `app.py` is the entry point:
  log file `~/.anisa/logs/anisa.log` and exception hooks, as in Bernardyn. Per-user state
  (recent projects, folders, window layout) is JSON in `~/.anisa/` (`state.py`;
  `$ANISA_STATE_DIR` overrides it, and `tests/conftest.py` sets it for every test).
- `anisa/gui/theme.py` — pyIrena's theme plus Anisa's button role table. Colour buttons only with
  `set_button_role(btn, "<function>")` (shared roles: primary, graph, analysis, revert, stop, …),
  never with a button `background` in a stylesheet; take other colours from its tokens.
  `anisa/gui/raised_buttons.py` is vendored from pyIrena: never edit it here
  (`tests/test_gui_theme.py` checks all of this).
- Tests are in `tests/`. `tests/test_package.py` enforces the layering and the Qt-import rule.

## Rules specific to this repo
- **Anisa does not aim to match Igor AnisoSAS numerically** (Jan, 2026-11-04). This overrides
  the global "validated against Igor" rule for this repo only. Keep Igor's physics and parameter
  names, fix its bugs and ad hoc numerics (PLAN.md §2.8), and treat Igor results as a sanity
  check. Anisa's own analytic, convergence and regression tests (PLAN.md §9) are the reference:
  a change that moves them must be an explained fix.
- No hard limits on the number of directions, populations or Q values.
- **Grid sizes in `CalcSettings` are lower bounds.** The engine raises them to resolve the form
  factor and the orientation distribution. Weights are normalised on the grid, so an
  under-resolved sharp distribution does not fail, it silently gets broader: never remove the
  `required_nodes` floor, and test any new distribution type for it.
- **Every resolution has an upper cap, and every cap warns** when it binds:
  `MAX_GRID_NODES` (also on the user's own `n_alpha × n_omega`), `MAX_K_NODES`,
  `MAX_RADIUS_CLASSES` and `AUTO_RADIUS_CLASSES_REFRACTION` (4a/4b only; the user's `n_bins`
  raises it) in `engine.py`, `MAX_THETA_NODES` (formula 4a) in `formfactor.py`. A new cap must
  warn too; a silent cap is a wrong result. Warn through `anisa.core.accuracy.cap_warning`
  (with a `key`), never plain `warnings.warn`: the engine collects the messages per thread,
  caches them with the result, and returns them in `ModelResult.warnings`, which is how they
  reach the GUI Log, the API and the MCP agent.
- Tests compare against independent references (brute force, scipy quadrature, analytic
  limits), not against the engine's own output. Tolerances are tied to a stated accuracy target
  (1e-4 relative at the worst Q point); tighten the code, not the tolerance, if they fail.
- **Qt threading rules (each learned from a bug here).** Workers run on a deep copy of the model,
  never on the objects the GUI edits. Never drop the last Python reference to a `QThread` inside
  its own `finished` handler (the thread is still shutting down: "Destroyed while thread is
  running"); keep it in `_threads` and prune with `_reap_threads()`. "Busy" is explicit state set
  before `start()` and cleared in the job's `finished` handler, never `isRunning()`. Tests must
  never open a modal dialog (stub `_show_message`, `_confirm_discard`, `_confirm_overwrite`,
  `_ask_text_options`, as the `window` fixture in `tests/test_gui.py` does): offscreen it hangs
  forever.
- **The GUI is harmonised with pyIrena, Bernardyn and Aida** (review 2026-12-24, §5–6): same
  theme and button roles, pyIrena's plot, export, table and residual helpers, pyIrena's button
  names (*Graph Model*, *Revert back*, *Calc. Uncertainty (MC)*). Reuse a pyIrena helper before
  writing one; check it exists in the lowest pinned pyIrena (`pyproject.toml`).
- GUI labels are descriptive, in pyIrena's style ("Radius R (Å)", "Volume fraction", "Aspect
  ratio β"); the Igor name (Radius, Volume Fract, Beta, Delta rho, P alpha par 1…) is in each
  tooltip and in the fit report (Jan, 2026-12-30). JSON keys are snake_case; the mapping is in
  PLAN.md §4.1 and `docs/reference/parameters.md`.
- Reuse pyIrena (`pyirena.io`, `pyirena.gui.sas_plot`, `fit_metrics`, `setup_config`) before
  writing a parallel implementation.
- The environment architecture is: conda for Python and numpy/scipy/h5py, pip for Qt. Never
  add PyQt6.

## Commands
```bash
conda activate anisa
pytest                 # tests
ruff check anisa tests # lint
# documentation (jilavsky-docs template; keep everything outside PER-PACKAGE identical to it)
pip install -r docs/requirements.txt && sphinx-build -W --keep-going -b html docs docs/_build/html
python scripts/make_doc_screenshots.py   # regenerate the screenshots (GUI extras needed)
```
Help buttons link through `anisa/_docs.py` (`HELP_TARGETS`): never rename a page they point to.
