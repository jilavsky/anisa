(main-window)=
# The main window

:::{admonition} At a glance
:class: tip

**Launch:** `anisa-gui [project.anisa.json]`, or `python -m anisa.gui`. \
**Python:** {func}`anisa.api.fit`, {func}`anisa.api.calculate` \
**MCP:** `anisa_fit`, `anisa_calculate` \
**Igor equivalent:** the AnisoSAS panel of the Irena package (Igor Pro)
:::

Everything happens in one window: the measured directions, the populations of particles, the
calculation and the fit on the left; the graphs and the log on the right. The controls follow
pyIrena's layout, so the buttons mean the same as in pyIrena's Modeling tool.

(main-window-window)=
## The window

```{figure} img/main-window/main-window-01-window.png
:alt: The main window after a fit, with numbered callouts on the directions table, calculation
  settings, populations, the Graph Model button, the Fit Results box, the Monte-Carlo button,
  the I(Q) graph and the fit status line.
:width: 100%

The main window after fitting the `prolate` test system.
```

1. **Directions (data)**: one row per measured cut. *Use* includes it in the fit; α_Q, ω_Q are
   the direction of Q in the sample frame (degrees); *Background* is added to the model;
   *Q min / Q max* limit the fit range (or drag the cursors on the graph). Under the table, the
   background of the selected direction has its own *Fit?*, *Min*, *Max* and error. ▲ / ▼
   reorder the directions. The collapsed **Data files** box above lists a folder's data files,
   with pyIrena's filter.
2. **Calculation settings** (collapsed): the form-factor formula (4c, 4a or 4b), the wavelength
   (4a / 4b), the minimum integration grid and the number of threads.
3. **Populations**: one tab per population of spheroids. Each parameter has *Fit?*, *Min*,
   *Max* and, after a fit, its error; a value sitting on its limit is shaded.
4. **Graph Model** calculates the model; **Fit** fits the ticked parameters (and becomes
   *Cancel* while it runs); **Fix limits?** sets the limits to 0.2×–5× the current values;
   **No limits?** fits within the physical bounds only.
5. **Fit Results**: χ², χ²/dof and the degrees of freedom of the last fit.
6. **Calc. Uncertainty (MC)**: Monte-Carlo errors from *Passes* refits of re-drawn data.
7. **I(Q)** of every direction in its own colour, model lines, the selected population dashed,
   and pyIrena's rescaled residuals r′ below. Right-click for pyIrena's export menu.
8. The **status** of the last fit, with pyIrena's quality summary (σ-scale, largest misfit).

(main-window-workflow)=
## Typical workflow

1. **Add data…** (or drag files onto the table, or the *Data files* box): each file becomes a
   direction. Text files ask once for their Q unit (1/Å or 1/nm).
2. Enter α_Q and ω_Q of each direction.
3. Set up the populations: shape (radius R, aspect ratio β), volume fraction, contrast Δρ,
   size distribution, orientation distribution p(α) · b(ω), interference.
4. **Graph Model**, adjust, then tick *Fit?* for the parameters to vary and press **Fit**.
5. Check the residuals, the *Fit Results* and the **Anisotropy** tab.
6. **Calc. Uncertainty (MC)** for robust errors.
7. **Store in File** (results), **Save Project** (setup), **Copy results** / **Save report…**
   (Markdown), **Results to graph** (the fitted values as a note on the graph).

(main-window-controls)=
## Controls

| Control | Meaning | Default | Tips |
|---|---|---|---|
| Update automatically | Recalculate after every edit | off | Turn on for fast models |
| Show single populations | Dashed line of the selected population | on | |
| No limits? | Ignore *Min / Max* in the fit | off | Physical bounds (β 0.01–100, volume fraction ≤ 1, …) always apply |
| Passes / cores | Monte-Carlo refits and worker processes | 10 / auto | Each pass costs about one fit |
| Radius cells | Minimum radius classes of a size distribution | 100 | With 4a / 4b Anisa stops at 400 on its own: set more here if the Log reports reduced accuracy |
| Formula | 4c diffraction limit, 4a / 4b with refraction | 4c | 4a / 4b need the wavelength; Δρ is fittable only there |

(main-window-results)=
## Results and outputs

- **Store in File** writes `NAME.anisa.h5`: an NXcanSAS entry per direction (data and model),
  the parameters with errors, derived quantities and the full setup. pyIrena opens each
  direction; **Load Setup from File…** opens the whole model again. See {doc}`../reference/files`.
- **Save Project** writes `NAME.anisa.json`: the setup with references to the data files.
- **Copy results** / **Save report…**: a Markdown report (parameters, errors, limits, Igor
  names, χ² per direction, fit quality). Ctrl/⌘-click *Save report…* also saves the graph.
- The **Log** tab keeps every fit report and any *Reduced accuracy* warning: a resolution cap
  bound, so the result is less accurate there (see {doc}`../guides/accuracy`).

(main-window-scripting)=
## From Python or AIDA

::::{tab-set}
:::{tab-item} Command line
```bash
anisa fit project.anisa.json --mc 20 --text
```
:::
:::{tab-item} Python
```python
from anisa import api

report = api.fit("project.anisa.json", monte_carlo_runs=20)
print(report["reduced_chi_squared"], report["warnings"])
```
:::
:::{tab-item} AIDA / MCP
Ask AIDA to fit the project; it calls `anisa_fit` (and `anisa_describe`, `anisa_read_results`).
:::
::::

(main-window-method)=
## Method notes

The intensity of each direction is the orientation- and size-average of the spheroid cross
section, summed over the populations: {doc}`../methods/model`.

(main-window-references)=
## References

% CHECK(Jan): full citation of Allen's AnisoSAS theory notes (title, report number, if any).
- A. J. Allen, theory of AnisoSAS, NIST (2001): the equations (1)–(7) cited in Anisa's code.
- J. Ilavsky, P. R. Jemian, *Irena: tool suite for modeling and analysis of small-angle
  scattering*, J. Appl. Cryst. 42 (2009) 347–353.
