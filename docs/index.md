# Anisa

Anisa models small-angle scattering (SAXS, USAXS, SANS) from **anisotropic samples**: populations
of spheroids (discs, cracks, pores, needles) whose axes follow an orientation distribution,
measured as several 1D cuts I(Q) along different directions of Q. It fits all directions at
once, in absolute units, and shows how the model changes as the direction of Q is swept. It is
the Python successor of the Igor Pro AnisoSAS macros (Irena package) and belongs to the same
family as pyIrena, Bernardyn and AIDA.

```{figure} img/index/index-01-main-window.png
:alt: The Anisa main window after a fit of the synthetic prolate test system: directions table,
  populations and fit controls on the left; the measured I(Q) of six directions with model
  curves and rescaled residuals on the right.
:width: 100%

The main window after fitting six directions of the synthetic `prolate` test system.
```

:::{admonition} Start here
:class: tip
New users: {doc}`getting-started/installation`, then {doc}`getting-started/quickstart`.
Igor AnisoSAS users: {doc}`reference/parameters` maps every Igor variable to Anisa.
:::

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} The main window
:link: tools/main-window
:link-type: doc
Directions, populations, fitting, uncertainty and saving results.
:::

:::{grid-item-card} Anisotropy scans
:link: tools/anisotropy
:link-type: doc
The model as the direction of Q is swept, with the measured cuts on top.
:::

:::{grid-item-card} The model
:link: methods/model
:link-type: doc
Geometry, orientation average, form factors 4a / 4b / 4c, size distributions.
:::

:::{grid-item-card} Scripting and agents
:link: guides/scripting
:link-type: doc
The `anisa` command, the Python API and the MCP server.
:::
::::

```{toctree}
:maxdepth: 2
:hidden:

getting-started/index
tools/index
guides/index
methods/index
reference/index
changelog
```
