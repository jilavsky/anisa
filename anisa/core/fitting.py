"""
Least-squares fitting of the model to the measured data of all directions at once.

The residual vector is ``(I_data - I_model) / sigma`` over every point inside the fit mask of
every direction that has data and is marked ``use``, concatenated (Igor: one long wave and
``FuncFit`` with weights 1/sigma). The optimiser is ``scipy.optimize.least_squares`` (trust-region
reflective, box constraints from each parameter's limits).

Which parameters vary is decided by each parameter's ``FitSpec.fit`` flag, per population and per
direction. (Igor's ``ASAS_FitCreateParametersWvs`` read population 1's "use parameters" flags for
every population; here each population uses its own.) A parameter that does not apply is skipped
rather than varied uselessly: orientation parameters of a population whose distribution is a
table, ``eta`` / ``pack`` of a population without interference, size-distribution parameters
its distribution type does not use, and ``delta_rho`` with formula 4c (degenerate with the
volume fraction there; it sets the refraction in 4a / 4b).

Finite differences use a **relative step of 1e-3**. The model is smooth, but its numerical
discretisation (grid sizes, K nodes) changes in integer steps, which leaves ~1e-6 relative noise;
scipy's default step (~1e-8) would be dominated by it. Only the population whose parameter moved
is recomputed (see ``anisa.core.engine``), so a Jacobian column is cheap.

Uncertainties:

* ``covariance`` from the Jacobian at the solution, ``(J^T J)^-1`` scaled by the reduced
  chi-squared (the usual correction when the absolute scale of the uncertainties is not fully
  trusted; for correct uncertainties the factor is about 1);
* :func:`monte_carlo`: refit data re-drawn within their uncertainties, which also captures
  non-linearity and correlated parameters.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace

import numpy as np
from pyirena.core.fit_metrics import fit_quality_metrics
from scipy.optimize import least_squares

from anisa.core.engine import Engine
from anisa.core.model import (
    HARD_LIMITS,
    PARAMETER_NAMES,
    SIZE_PARAMETERS,
    AnisaModel,
    Direction,
    Population,
    igor_name,
)
from anisa.core.sizedist import PARAMETER_DEFAULTS

__all__ = [
    "FitCancelled",
    "FitParameter",
    "FitResult",
    "FitStatistics",
    "MonteCarloResult",
    "ParameterResult",
    "active_parameters",
    "apply_values",
    "current_value",
    "fit",
    "goodness_of_fit",
    "monte_carlo",
    "revert",
    "statistics_from_result",
    "suggested_limits",
]

#: Relative finite-difference step (see the module docstring).
DIFF_STEP = 1.0e-3


class FitCancelled(Exception):
    """Raised inside the fit when the ``cancel`` callback returns True."""


@dataclass(frozen=True)
class FitParameter:
    """One value the fit may vary.

    Attributes:
        owner: ``"population"`` or ``"direction"``.
        index: index into ``model.populations`` or ``model.directions``.
        path: parameter path, e.g. ``"radius"``, ``"alpha_par2"``, ``"background"``.
        label: human-readable name, e.g. ``"Pop 2 (cracks): radius"``.
        value: current value.
        lower, upper: limits (``-inf`` / ``inf`` where unbounded).
    """

    owner: str
    index: int
    path: str
    label: str
    value: float
    lower: float
    upper: float

    @property
    def igor_name(self) -> str:
        """The Igor AnisoSAS name, e.g. ``Pop2_Beta`` (see ``model.PARAMETER_NAMES``)."""
        return igor_name(self.path, self.index + 1)


@dataclass
class ParameterResult:
    """A fitted parameter: ``std`` is ``nan`` when it could not be estimated."""

    parameter: FitParameter
    start: float
    value: float
    std: float = math.nan
    at_lower: bool = False
    at_upper: bool = False


@dataclass(frozen=True)
class FitStatistics:
    """Chi-squared of the current model against the data (Igor ``ASAS_CalcChiSquare``).

    ``direction_chi_squared[i]`` and ``direction_points[i]`` are ``None`` / 0 for directions
    without data or not in use. ``reduced`` is ``chi_squared / n_points`` as in Igor; the
    degrees-of-freedom version is in :class:`FitResult`.
    """

    chi_squared: float
    n_points: int
    direction_chi_squared: tuple[float | None, ...]
    direction_points: tuple[int, ...]

    @property
    def reduced(self) -> float:
        return self.chi_squared / self.n_points if self.n_points else math.nan

    def direction_reduced(self, index: int) -> float:
        n = self.direction_points[index]
        chi = self.direction_chi_squared[index]
        return chi / n if n and chi is not None else math.nan


@dataclass
class FitResult:
    """Outcome of :func:`fit`.

    ``chi_squared`` is the sum of squared weighted residuals; ``reduced_chi_squared`` divides by
    the degrees of freedom ``n_points - n_parameters``. ``covariance`` is scaled as described in
    the module docstring and ordered like ``parameters``. ``warnings`` are the accuracy warnings
    of the model at the fitted parameters (``ModelResult.warnings``). ``quality`` is
    pyIrena's ``fit_quality_metrics`` over all fitted points (robust sigma scale, largest
    fractional misfit, ...), the basis of the quality summary every pyIrena fit tool shows.
    """

    success: bool
    cancelled: bool
    message: str
    parameters: list[ParameterResult]
    chi_squared: float
    reduced_chi_squared: float
    n_points: int
    n_evaluations: int
    elapsed_seconds: float
    statistics: FitStatistics
    covariance: np.ndarray | None = None
    monte_carlo: MonteCarloResult | None = field(default=None, repr=False)
    warnings: list[str] = field(default_factory=list)
    quality: dict | None = field(default=None, repr=False)

    @property
    def n_parameters(self) -> int:
        return len(self.parameters)

    @property
    def degrees_of_freedom(self) -> int:
        return self.n_points - self.n_parameters

    def report(self, direction_labels: list[str] | None = None) -> str:
        """Plain-text summary: status, chi-squared, every parameter (start -> fit +- error) and
        chi-squared per direction. ``direction_labels`` names the directions (default Dir 1 ...)."""
        state = (
            "cancelled" if self.cancelled else ("converged" if self.success else "NOT converged")
        )
        lines = [
            f"Fit {state}: {self.message}",
            f"{self.n_points} points, {self.n_parameters} parameters, "
            f"{self.n_evaluations} evaluations, {self.elapsed_seconds:.1f} s",
            f"chi2 = {self.chi_squared:.6g}, chi2/dof = {self.reduced_chi_squared:.4g}",
            "",
        ]
        width = max((len(p.parameter.label) for p in self.parameters), default=0)
        igor_width = max((len(p.parameter.igor_name) for p in self.parameters), default=0)
        for p in self.parameters:
            error = f" +- {p.std:.3g}" if np.isfinite(p.std) else ""
            flag = (
                "  [at lower limit]" if p.at_lower else ("  [at upper limit]" if p.at_upper else "")
            )
            if self.monte_carlo is not None:
                k = self.parameters.index(p)
                if np.isfinite(self.monte_carlo.std[k]):
                    error += f"  (Monte Carlo +- {self.monte_carlo.std[k]:.3g})"
            lines.append(
                f"  {p.parameter.label:<{width}}  {p.parameter.igor_name:<{igor_width}}  "
                f"{p.start:.6g} -> {p.value:.6g}{error}{flag}"
            )
        if self.warnings:
            lines += ["", "Reduced accuracy (resolution caps):"]
            lines += [f"  {message}" for message in self.warnings]
        stats = self.statistics
        lines += ["", "chi2 per point by direction:"]
        for i, n in enumerate(stats.direction_points):
            if n:
                name = (
                    direction_labels[i]
                    if direction_labels and direction_labels[i]
                    else f"Dir {i + 1}"
                )
                lines.append(f"  {name}: {stats.direction_reduced(i):.4g}  ({n} points)")
        return "\n".join(lines)

    def start_values(self) -> list[float]:
        return [p.start for p in self.parameters]

    def values(self) -> list[float]:
        return [p.value for p in self.parameters]


@dataclass
class MonteCarloResult:
    """Parameter spread from refitting data re-drawn within their uncertainties.

    ``values`` has shape ``(n_runs, n_parameters)`` (only successful runs); ``std`` is its
    standard deviation per parameter (ddof = 1).
    """

    values: np.ndarray
    std: np.ndarray
    n_requested: int
    n_failed: int


# -- parameters -------------------------------------------------------------------------------


def _bound(value: float | None, default: float) -> float:
    return default if value is None else float(value)


def _population_label(index: int, pop: Population, path: str) -> str:
    name = f" ({pop.name})" if pop.name else ""
    return f"Pop {index + 1}{name}: {PARAMETER_NAMES.get(path, (path,))[0]}"


def _applies(pop: Population, path: str, formula: str = "4c") -> bool:
    """Whether ``path`` acts on the model as ``pop`` is configured. Delta rho only with the
    refraction formulas: with 4c it only scales the intensity (Delta rho squared) exactly like
    the volume fraction, and fitting both would be degenerate (PLAN.md 13.1). A size parameter
    only for the distribution types that use it."""
    if path == "delta_rho":
        return formula != "4c"
    if path in SIZE_PARAMETERS:
        return SIZE_PARAMETERS[path] in PARAMETER_DEFAULTS.get(pop.size_dist.type, {})
    if path.startswith("alpha_par"):
        return pop.alpha_dist.mode == "parametric"
    if path.startswith("omega_par"):
        return pop.omega_dist.mode == "parametric"
    if path in ("eta", "pack"):
        return pop.use_interference
    return True


def _limits(path: str, spec, use_limits: bool) -> tuple[float, float]:
    """Fit limits of one parameter: the user's (``use_limits``) or none, always within
    ``HARD_LIMITS``, so the fit never steps where ``Population.validate`` refuses."""
    hard_lo, hard_hi = HARD_LIMITS.get(path, (None, None))
    lower = _bound(spec.min, -math.inf) if use_limits else -math.inf
    upper = _bound(spec.max, math.inf) if use_limits else math.inf
    return max(lower, _bound(hard_lo, -math.inf)), min(upper, _bound(hard_hi, math.inf))


def suggested_limits(path: str, value: float) -> tuple[float, float] | None:
    """Fit limits around ``value`` for pyIrena's "Fix limits?" button: 0.2x to 5x the value
    (Irena's Unified Fit and pyIrena's Modeling do the same), clamped to ``HARD_LIMITS``.
    A peak angle gets +-45 deg instead. ``None`` when no sensible bracket exists (value 0)."""
    if path.endswith("_par1"):  # peak angle: a ratio means nothing
        lower, upper = value - 45.0, value + 45.0
    elif value == 0 or not math.isfinite(value):
        return None
    else:
        lower, upper = sorted((0.2 * value, 5.0 * value))
    hard_lo, hard_hi = HARD_LIMITS.get(path, (None, None))
    lower = max(lower, _bound(hard_lo, -math.inf))
    upper = min(upper, _bound(hard_hi, math.inf))
    return (lower, upper) if lower < upper else None


def active_parameters(model: AnisaModel, *, use_limits: bool = True) -> list[FitParameter]:
    """The parameters the fit will vary, in a fixed order (populations first, then directions).

    A parameter is active if its ``fit`` flag is set and it applies to the population as
    configured (see the module docstring). Its limits are the user's (``use_limits``; pyIrena's
    "No limits?" sets it False), always clipped to the physical ``HARD_LIMITS`` (e.g. ``pack``
    to ``PACK_MAX``, which projects written before 0.0.1b3 exceed, and ``beta`` to
    ``[BETA_MIN, BETA_MAX]``).
    """
    out: list[FitParameter] = []
    for i, pop in enumerate(model.populations):
        for path in pop.parameter_paths():
            spec = pop.fit_specs.get(path)
            if spec is None or not spec.fit or not _applies(pop, path, model.settings.formula):
                continue
            lower, upper = _limits(path, spec, use_limits)
            out.append(
                FitParameter(
                    "population",
                    i,
                    path,
                    _population_label(i, pop, path),
                    pop.get_parameter(path),
                    lower,
                    upper,
                )
            )
    for i, direction in enumerate(model.directions):
        spec = direction.fit_specs.get("background")
        if spec is not None and spec.fit:
            name = f" ({direction.label})" if direction.label else ""
            out.append(
                FitParameter(
                    "direction",
                    i,
                    "background",
                    f"Dir {i + 1}{name}: Background",
                    float(direction.background),
                    *_limits("background", spec, use_limits),
                )
            )
    return out


def apply_values(model: AnisaModel, parameters: list[FitParameter], values) -> None:
    """Write ``values`` (one per parameter) into ``model`` in place."""
    for parameter, value in zip(parameters, values, strict=True):
        if parameter.owner == "population":
            model.populations[parameter.index].set_parameter(parameter.path, float(value))
        else:
            model.directions[parameter.index].background = float(value)


def current_value(model: AnisaModel, parameter: FitParameter) -> float:
    """The value ``parameter`` has in ``model`` now."""
    if parameter.owner == "population":
        return float(model.populations[parameter.index].get_parameter(parameter.path))
    return float(model.directions[parameter.index].background)


def revert(model: AnisaModel, result: FitResult) -> None:
    """Restore the parameter values the fit started from (Igor "Reverse fit")."""
    apply_values(model, [p.parameter for p in result.parameters], result.start_values())


# -- residuals --------------------------------------------------------------------------------


def _fit_directions(model: AnisaModel) -> list[tuple[int, Direction, np.ndarray]]:
    """``(index, direction, mask)`` of every direction the fit uses."""
    used = []
    for i, direction in enumerate(model.directions):
        if not direction.use:
            continue
        mask = direction.fit_mask()
        if mask.any():
            used.append((i, direction, mask))
    return used


class _Problem:
    """Residuals of a model against its data, with cached masks and Q arrays."""

    def __init__(self, model: AnisaModel, engine: Engine):
        self.model = model
        self.engine = engine
        self.used = _fit_directions(model)
        if not self.used:
            raise ValueError("there are no data to fit: load data into at least one direction")
        self.q = [np.ascontiguousarray(d.q[m], dtype=float) for _, d, m in self.used]
        self.intensity = [np.asarray(d.intensity, dtype=float)[m] for _, d, m in self.used]
        sigma = []
        for _, d, m in self.used:
            if d.uncertainty is None:
                raise ValueError(f"direction {d.label or '?'} has no uncertainty")
            sigma.append(np.asarray(d.uncertainty, dtype=float)[m])
        self.sigma = sigma
        # a model made of the used directions only, sharing populations and settings
        self.sub = AnisaModel([d for _, d, _ in self.used], model.populations, model.settings)
        self.n_points = int(sum(q.size for q in self.q))
        self.warnings: list[str] = []  # of the last evaluation
        self.model_intensity: list[np.ndarray] = []  # of the last evaluation

    def per_direction(self) -> list[np.ndarray]:
        result = self.engine.evaluate(self.sub, self.q)
        self.warnings = list(result.warnings)
        self.model_intensity = [calc.intensity for calc in result.directions]
        return [
            (data - calc.intensity) / sigma
            for data, calc, sigma in zip(self.intensity, result.directions, self.sigma, strict=True)
        ]

    def residuals(self) -> np.ndarray:
        return np.concatenate(self.per_direction())


def _quality(problem: _Problem, n_params: int) -> dict | None:
    """pyIrena's fit-quality metrics over every fitted point of the last evaluation."""
    if not problem.model_intensity:
        return None
    try:
        return fit_quality_metrics(
            np.concatenate(problem.q),
            np.concatenate(problem.intensity),
            np.concatenate(problem.model_intensity),
            np.concatenate(problem.sigma),
            n_params=n_params,
        )
    except (ValueError, FloatingPointError):  # a summary only: never fail the fit for it
        return None


def goodness_of_fit(model: AnisaModel, engine: Engine | None = None) -> FitStatistics:
    """Chi-squared per direction and in total for the model as it stands."""
    problem = _Problem(model, engine or Engine())
    parts = problem.per_direction()
    chi = [None] * len(model.directions)
    points = [0] * len(model.directions)
    for (index, _, _), r in zip(problem.used, parts, strict=True):
        chi[index] = float(np.sum(r * r))
        points[index] = int(r.size)
    return FitStatistics(
        chi_squared=float(sum(c for c in chi if c is not None)),
        n_points=problem.n_points,
        direction_chi_squared=tuple(chi),
        direction_points=tuple(points),
    )


def statistics_from_result(model: AnisaModel, result) -> FitStatistics:
    """Chi-squared of an already evaluated model (``result`` from ``Engine.evaluate`` at each
    direction's own measured Q), without evaluating it again.

    Directions without data, not in use, or evaluated on a different Q grid are left out.
    """
    n = len(model.directions)
    chi: list[float | None] = [None] * n
    points = [0] * n
    for i, (direction, calc) in enumerate(zip(model.directions, result.directions, strict=False)):
        if not direction.use or direction.q is None or direction.intensity is None:
            continue
        if direction.uncertainty is None or calc.q.shape != np.shape(direction.q):
            continue
        mask = direction.fit_mask()
        if not mask.any():
            continue
        z = (np.asarray(direction.intensity)[mask] - calc.intensity[mask]) / np.asarray(
            direction.uncertainty
        )[mask]
        chi[i] = float(np.dot(z, z))
        points[i] = int(z.size)
    return FitStatistics(
        chi_squared=float(sum(c for c in chi if c is not None)),
        n_points=sum(points),
        direction_chi_squared=tuple(chi),
        direction_points=tuple(points),
    )


# -- the fit ----------------------------------------------------------------------------------


def fit(
    model: AnisaModel,
    *,
    engine: Engine | None = None,
    max_nfev: int | None = None,
    progress: Callable[[int, float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    apply: bool = True,
    parameters: Sequence[FitParameter] | None = None,
    use_limits: bool = True,
) -> FitResult:
    """Fit the parameters whose ``fit`` flag is set to the data of all directions.

    Args:
        model: model with data. Modified in place: on return it holds the best parameters found
            (``apply=True``), or the start values (``apply=False``).
        engine: engine to evaluate with (keep one across calls to reuse its cache).
        max_nfev: limit on model evaluations (default ``100 * n_parameters``).
        progress: ``progress(n_evaluations, reduced_chi_squared)`` after every evaluation. Called
            from the fitting thread.
        cancel: polled after every evaluation; if it returns True the fit stops and returns the
            best parameters found so far with ``cancelled=True``.
        apply: write the result into ``model`` (default).
        parameters: vary exactly these parameters (with their limits), whatever the ``fit``
            flags in ``model`` say; the start values are read from ``model``. Used by
            :func:`monte_carlo`, whose refits must vary the parameters of the original fit.
            Default: ``active_parameters(model, use_limits=use_limits)``.
        use_limits: respect the user's fit limits (default); False fits within the physical
            ``HARD_LIMITS`` only (pyIrena's "No limits?").

    Raises:
        ValueError: nothing to fit (no data, or no parameter marked for fitting), or a parameter
            with ``min >= max``.
    """
    engine = engine or Engine()
    if parameters is None:
        parameters = active_parameters(model, use_limits=use_limits)
    else:
        parameters = [replace(p, value=current_value(model, p)) for p in parameters]
    if not parameters:
        raise ValueError("no parameter is marked for fitting")
    for p in parameters:
        if not p.lower < p.upper:
            raise ValueError(f"{p.label}: lower limit {p.lower} is not below upper limit {p.upper}")
    problem = _Problem(model, engine)
    n_params = len(parameters)

    lower = np.array([p.lower for p in parameters])
    upper = np.array([p.upper for p in parameters])
    start = np.array([p.value for p in parameters], dtype=float)
    # the trust-region method needs a strictly feasible start
    margin = 1e-9 * np.maximum(1.0, np.abs(start))
    x0 = np.clip(start, lower + margin, upper - margin)

    state = {"nfev": 0, "best_chi": math.inf, "best_x": x0.copy()}
    started = time.perf_counter()

    def residuals(x: np.ndarray) -> np.ndarray:
        apply_values(model, parameters, x)
        r = problem.residuals()
        chi = float(np.dot(r, r))
        state["nfev"] += 1
        if chi < state["best_chi"]:
            state["best_chi"], state["best_x"] = chi, x.copy()
        if progress is not None:
            progress(state["nfev"], chi / max(problem.n_points - n_params, 1))
        if cancel is not None and cancel():
            raise FitCancelled
        return r

    cancelled = False
    solution = None
    message = ""
    try:
        solution = least_squares(
            residuals,
            x0,
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            diff_step=DIFF_STEP,
            max_nfev=max_nfev or 100 * n_params,
        )
        best = solution.x
        message = solution.message
        success = bool(solution.success)
    except FitCancelled:
        cancelled, success = True, False
        best, message = state["best_x"], "cancelled by the user"
    except BaseException:
        apply_values(model, parameters, start)  # never leave the model half-fitted
        raise

    apply_values(model, parameters, best)
    residual = problem.residuals()
    chi = float(np.dot(residual, residual))
    dof = problem.n_points - n_params
    reduced = chi / dof if dof > 0 else math.nan

    covariance = None
    std = np.full(n_params, math.nan)
    if solution is not None and dof > 0:
        jac = solution.jac
        try:
            covariance = np.linalg.pinv(jac.T @ jac) * reduced
            # pinv of an ill-conditioned matrix is only symmetric to rounding noise
            covariance = 0.5 * (covariance + covariance.T)
            std = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
        except np.linalg.LinAlgError:
            covariance = None

    results = []
    for k, p in enumerate(parameters):
        tol = 1e-8 * max(1.0, abs(best[k]))
        results.append(
            ParameterResult(
                parameter=p,
                start=p.value,
                value=float(best[k]),
                std=float(std[k]),
                at_lower=bool(best[k] - p.lower <= tol),
                at_upper=bool(p.upper - best[k] <= tol),
            )
        )
    statistics = goodness_of_fit(model, engine)
    outcome = FitResult(
        success=success,
        cancelled=cancelled,
        message=str(message),
        parameters=results,
        chi_squared=chi,
        reduced_chi_squared=reduced,
        n_points=problem.n_points,
        n_evaluations=state["nfev"],
        elapsed_seconds=time.perf_counter() - started,
        statistics=statistics,
        covariance=covariance,
        warnings=problem.warnings,
        quality=_quality(problem, n_params),
    )
    if not apply:
        apply_values(model, parameters, start)
    return outcome


# -- Monte-Carlo uncertainty ------------------------------------------------------------------


#: Thread-count variables of the common BLAS / OpenMP backends (macOS Accelerate reads
#: VECLIB_MAXIMUM_THREADS), as in pyIrena's ``modeling._limit_blas_threads``.
_BLAS_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@contextlib.contextmanager
def _limit_blas_threads(n: int = 1):
    """Pin the BLAS / OpenMP thread counts while worker processes start (restored after).

    The variables must be set in the parent *before* the workers start: a spawned worker
    imports numpy (and loads BLAS, which reads them once) before a pool initializer could run.
    Copied from pyIrena (``pyirena.core.modeling._limit_blas_threads``).
    """
    saved = {name: os.environ.get(name) for name in _BLAS_THREAD_ENV}
    try:
        for name in _BLAS_THREAD_ENV:
            os.environ[name] = str(n)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _monte_carlo_run(
    args, cancel: Callable[[], bool] | None = None
) -> tuple[list[float] | None, str]:
    """One refit of re-drawn data. Top-level so worker processes can import it.

    ``cancel`` (serial runs only; a callable cannot cross into a worker process) stops the
    refit; a cancelled run returns ``(None, "cancelled")`` and is dropped, not counted as failed.
    """
    model, seed, parameters = args
    rng = np.random.default_rng(seed)
    for direction in model.directions:
        if direction.intensity is not None and direction.uncertainty is not None:
            sigma = np.asarray(direction.uncertainty, dtype=float)
            direction.intensity = np.asarray(direction.intensity, dtype=float) + np.where(
                np.isfinite(sigma), sigma, 0.0
            ) * rng.standard_normal(sigma.shape)
    model.settings.n_threads = 1  # the parallelism is over runs
    try:
        result = fit(model, parameters=parameters, cancel=cancel)
    except Exception as error:  # a failed run is reported, not fatal
        return None, str(error)
    if result.cancelled:
        return None, _CANCELLED
    return [p.value for p in result.parameters], result.message


_CANCELLED = "cancelled"
#: Seconds between polls of ``cancel`` while Monte-Carlo worker processes run.
_CANCEL_POLL_SECONDS = 0.2


def _stop_pool(pool: ProcessPoolExecutor) -> None:
    """Stop a pool now: drop the queued runs and terminate the workers mid-fit.

    ``shutdown(wait=True)`` (what leaving a ``with`` block does) waits for every run already
    started, up to one whole fit per worker, which is what made closing the window during a
    Monte-Carlo job slow (review 2026-11-15). Python 3.14 has ``terminate_workers()``; before
    that the worker processes are only reachable through the private ``_processes`` map.
    """
    terminate = getattr(pool, "terminate_workers", None)
    if terminate is not None:
        with contextlib.suppress(Exception):
            terminate()
        return
    # collected first: shutdown() sets _processes to None
    processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        with contextlib.suppress(Exception):
            process.terminate()
    for process in processes:
        with contextlib.suppress(Exception):
            process.join(timeout=5)


def monte_carlo(
    model: AnisaModel,
    result: FitResult,
    n_runs: int = 10,
    *,
    seed: int = 0,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> MonteCarloResult:
    """Parameter uncertainty by refitting data re-drawn within their uncertainties.

    Each run adds ``sigma * N(0, 1)`` to the measured intensities and refits from the best-fit
    values in ``result``. ``model`` is not modified. The runs vary exactly the parameters of
    ``result`` (with the limits of that fit), even if the ``fit`` flags in ``model`` were
    changed since, so ``MonteCarloResult.std[k]`` always belongs to ``result.parameters[k]``.

    Args:
        model: the fitted model (with data).
        result: the :class:`FitResult` of the fit that produced it; fixes which parameters vary.
        n_runs: number of refits.
        seed: seed of the random generator (each run gets its own child seed).
        workers: worker processes (``None``: one per CPU up to ``n_runs``; ``1``: in this
            process). Processes use the ``spawn`` start method with BLAS pinned to one thread, as
            in pyIrena's Modeling tool, and fall back to serial if they cannot start.
        progress: ``progress(runs_done, n_runs)``.
        cancel: polled between runs, and every 0.2 s while worker processes run; returns what
            finished so far. A cancelled job does not wait for the runs in progress: serial
            runs stop within one model evaluation, worker processes are terminated.

    Raises:
        ValueError: ``n_runs < 2``.
    """
    if n_runs < 2:
        raise ValueError("a Monte-Carlo estimate needs at least 2 runs")
    parameters = [p.parameter for p in result.parameters]
    seeds = np.random.SeedSequence(seed).generate_state(n_runs)
    jobs = []
    for s in seeds:
        trial = copy.deepcopy(model)
        apply_values(trial, parameters, result.values())
        jobs.append((trial, int(s), parameters))

    n_workers = workers if workers is not None else min(os.cpu_count() or 1, n_runs)
    outputs: list[tuple[list[float] | None, str]] = []

    def cancelled() -> bool:
        return cancel is not None and bool(cancel())

    def run_serial(items):
        for job in items:
            if cancelled():
                break
            output = _monte_carlo_run(job, cancel)
            if output[1] == _CANCELLED and output[0] is None:
                break
            outputs.append(output)
            if progress is not None:
                progress(len(outputs), n_runs)

    if n_workers > 1:
        import multiprocessing

        try:
            # workers start on submit, inside this block, and inherit the pinned variables
            with _limit_blas_threads(1):
                pool = ProcessPoolExecutor(
                    max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
                )
                try:
                    futures = [pool.submit(_monte_carlo_run, job) for job in jobs]
                except BaseException:
                    _stop_pool(pool)
                    raise
            finished: dict[int, tuple[list[float] | None, str]] = {}
            index_of = {future: k for k, future in enumerate(futures)}
            pending = set(futures)
            stopped = False
            try:
                while pending:
                    if cancelled():
                        stopped = True
                        break
                    done, pending = wait(
                        pending, timeout=_CANCEL_POLL_SECONDS, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        finished[index_of[future]] = future.result()
                        if progress is not None:
                            progress(len(finished), n_runs)
            except BaseException:
                stopped = True
                raise
            finally:
                if stopped:
                    _stop_pool(pool)
                else:
                    pool.shutdown(wait=True)
            # submission order, so the result does not depend on which worker finished first
            outputs.extend(finished[k] for k in sorted(finished))
        except (OSError, RuntimeError):
            outputs.clear()
            run_serial(jobs)
    else:
        run_serial(jobs)

    good = [values for values, _ in outputs if values is not None]
    failed = len(outputs) - len(good)
    if len(good) >= 2:
        values = np.array(good)
        std = values.std(axis=0, ddof=1)
    else:
        values = np.array(good).reshape(len(good), len(parameters))
        std = np.full(len(parameters), math.nan)
    return MonteCarloResult(values=values, std=std, n_requested=n_runs, n_failed=failed)
