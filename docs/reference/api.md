# Python API

The functions behind the command line and the MCP server (JSON in, JSON out):

```{eval-rst}
.. automodule:: anisa.api
   :members:
```

The model and the calculation engine:

```{eval-rst}
.. automodule:: anisa.core.model
   :members: AnisaModel, Population, Direction, CalcSettings, FitSpec

.. automodule:: anisa.core.engine
   :members: Engine, ModelResult, DirectionResult, calculate

.. automodule:: anisa.core.fitting
   :members: fit, monte_carlo, active_parameters, FitResult, FitParameter

.. automodule:: anisa.core.sizedist
   :members: SizeDistribution

.. automodule:: anisa.core.orientation
   :members: AngularDistribution
```
