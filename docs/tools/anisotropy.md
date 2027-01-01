(anisotropy)=
# Anisotropy scans

:::{admonition} At a glance
:class: tip

**Launch:** the **Anisotropy** tab of the main window. \
**Python:** {func}`anisa.api.anisotropy` \
**MCP:** `anisa_anisotropy` \
**Igor equivalent:** the AnisoSAS anisotropy (azimuthal) tool
:::

The model at fixed |Q| as the direction of Q moves along a circle in the sample frame, for a few
Q values, with the measured directions that lie on that circle as points. It shows at a glance
whether the orientation distribution is right, which the I(Q) curves alone hide.

(anisotropy-window)=
## The window

```{figure} img/anisotropy/anisotropy-01-polar.png
:alt: The Anisotropy tab in the polar view: for three Q values, the model intensity as a
  function of the swept angle, with measured points.
:width: 100%

Polar view of the default scan of the fitted `prolate` test system.
```

- **Scan**: choose, add, duplicate or remove scans (they are saved in the project).
- **sweep ω_Q (α_Q fixed)**: a circle around the sample normal (α_Q = 90° is the sample plane).
  **sweep α_Q (ω_Q fixed)**: a circle through the sample normal.
- **points**, **Q (Å⁻¹)**: the angles and Q values of the scan.
- **View**: polar plots (one per Q) or I(angle) on a log axis; **Measured cuts** and
  **Populations** switch the overlays. *Save image…* / *Copy image* keep the polar plots; the
  I(angle) plot has pyIrena's export menu.

(anisotropy-workflow)=
## Typical workflow

1. Fit or set up the model in the main window.
2. Open the tab: the first scan is made for you (three Q values across the measured range).
3. Compare the measured points with the curves; change the sweep or the Q values as needed.

(anisotropy-scripting)=
## From Python or AIDA

```python
from anisa import api

scan = api.anisotropy("project.anisa.json", sweep="alpha", fixed=0.0, q_values=[0.01, 0.05])
```

(anisotropy-method)=
## Method notes

Each angle is a direction of Q; the model is evaluated there exactly as for a measured
direction ({doc}`../methods/model`). A measured direction is shown where it lies on the circle
(within a small tolerance), also for the opposite direction of Q, which scatters the same.
