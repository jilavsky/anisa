"""
Markdown report of a model and its fit, for pyIrena-style *Copy results* / *Save report…*
(review G32) and the short *Results to graph* annotation.

pyIrena's ``pyirena.core.reporting.build_report`` knows only pyIrena's own tools, so Anisa writes
the same kind of document itself: a header, the calculation settings, one table per population
(value, error, fit flag, limits, Igor name) and one for the directions (angles, background,
chi-squared), then the fit summary with pyIrena's quality metrics and any accuracy warnings.

Plain text only: no Qt, no numpy beyond what the inputs carry.
"""

from __future__ import annotations

import math
from datetime import datetime

import anisa
from anisa.core.model import PARAMETER_NAMES, AnisaModel, igor_name

__all__ = ["graph_annotation", "markdown_report"]


def _num(value: float | None, digits: int = 6) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}g}"


def _errors(fit) -> dict[tuple[str, int, str], float]:
    """(owner, index, path) -> standard deviation (Monte Carlo if it was run)."""
    if fit is None:
        return {}
    out = {}
    for k, p in enumerate(fit.parameters):
        std = p.std
        if fit.monte_carlo is not None and math.isfinite(fit.monte_carlo.std[k]):
            std = float(fit.monte_carlo.std[k])
        out[(p.parameter.owner, p.parameter.index, p.parameter.path)] = std
    return out


def markdown_report(
    model: AnisaModel,
    *,
    fit=None,
    statistics=None,
    warnings: list[str] | None = None,
    title: str = "",
) -> str:
    """The report as Markdown.

    Args:
        model: the model as it is now (parameter values).
        fit: the :class:`~anisa.core.fitting.FitResult` of the last fit, if it still describes
            ``model`` (the caller decides); its errors, quality metrics and Monte-Carlo spread
            are reported.
        statistics: :class:`~anisa.core.fitting.FitStatistics` of the current model (chi-squared
            per direction), if calculated.
        warnings: accuracy warnings of the current result (``ModelResult.warnings``).
        title: project or file name for the header.
    """
    errors = _errors(fit)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Anisa results{f': {title}' if title else ''}",
        "",
        f"Anisa {anisa.__version__}, {stamp}. Formula {model.settings.formula}"
        + (
            f", wavelength {model.settings.wavelength:g} Å"
            if model.settings.formula != "4c"
            else ""
        )
        + ".",
        "",
    ]
    for i, pop in enumerate(model.populations):
        lines += [
            f"## Population {i + 1}{f': {pop.name}' if pop.name else ''}",
            "",
            "| Parameter | Value | ± std | Fit | Min | Max | Igor |",
            "|---|---|---|---|---|---|---|",
        ]
        for path in pop.parameter_paths():
            if path.startswith("size_") and path.removeprefix("size_") not in (
                pop.size_dist.full_params() if pop.size_dist.type != "none" else {}
            ):
                continue
            if path in ("eta", "pack") and not pop.use_interference:
                continue
            if path.startswith("alpha_par") and pop.alpha_dist.mode != "parametric":
                continue
            if path.startswith("omega_par") and pop.omega_dist.mode != "parametric":
                continue
            spec = pop.fit_specs.get(path)
            flag = "yes" if spec is not None and spec.fit else ""
            lo, hi = (spec.min, spec.max) if spec is not None else (None, None)
            lines.append(
                f"| {PARAMETER_NAMES.get(path, (path,))[0]} | {_num(pop.get_parameter(path))} | "
                f"{_num(errors.get(('population', i, path)), 3)} | {flag} | {_num(lo)} | "
                f"{_num(hi)} | {igor_name(path, i + 1) or '—'} |"
            )
        lines += [
            "",
            f"Size distribution: {pop.size_dist.type}"
            + (f" ({pop.size_dist.weighting}-weighted)" if pop.size_dist.type != "none" else "")
            + f". Orientation: p(α) {pop.alpha_dist.mode}, b(ω) {pop.omega_dist.mode}."
            + (" Interference on." if pop.use_interference else ""),
            "",
        ]
    if model.directions:
        lines += [
            "## Directions",
            "",
            "| # | Label | α_Q (°) | ω_Q (°) | Background (cm⁻¹) | ± std | Points | χ²/N |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for i, d in enumerate(model.directions):
            n = statistics.direction_points[i] if statistics is not None else 0
            chi = statistics.direction_reduced(i) if statistics is not None and n else None
            lines.append(
                f"| {i + 1} | {d.label or '—'} | {_num(d.alpha_q)} | {_num(d.omega_q)} | "
                f"{_num(d.background)} | {_num(errors.get(('direction', i, 'background')), 3)} | "
                f"{n or '—'} | {_num(chi, 4)} |"
            )
        lines.append("")
    if fit is not None:
        state = "cancelled" if fit.cancelled else ("converged" if fit.success else "NOT converged")
        lines += [
            "## Fit",
            "",
            f"- Status: {state} ({fit.message})",
            f"- χ² = {_num(fit.chi_squared)}, χ²/dof = {_num(fit.reduced_chi_squared, 4)}, "
            f"{fit.n_points} points, {fit.n_parameters} parameters, DOF = {fit.degrees_of_freedom}",
        ]
        quality = fit.quality or {}
        if quality.get("robust_scale_s") is not None:
            lines.append(f"- σ-scale (robust): {_num(quality['robust_scale_s'], 3)}×")
        if quality.get("max_abs_frac_misfit") is not None:
            lines.append(f"- max |(I − M)/I|: {100 * quality['max_abs_frac_misfit']:.1f} %")
        pinned = [p.parameter.label for p in fit.parameters if p.at_lower or p.at_upper]
        if pinned:
            lines.append(f"- At a limit (set by the bound, not the data): {', '.join(pinned)}")
        if fit.monte_carlo is not None:
            mc = fit.monte_carlo
            lines.append(
                f"- Errors from Monte Carlo: {mc.values.shape[0]} of {mc.n_requested} refits"
            )
        else:
            lines.append("- Errors from the fit covariance")
        lines.append("")
    if warnings:
        lines += ["## Reduced accuracy", ""] + [f"- {w}" for w in warnings] + [""]
    return "\n".join(lines).rstrip() + "\n"


def graph_annotation(fit) -> str:
    """Short text for *Results to graph*: chi-squared and the fitted parameters with errors."""
    errors = _errors(fit)
    lines = [f"χ²/dof = {_num(fit.reduced_chi_squared, 4)}"]
    for p in fit.parameters:
        key = (p.parameter.owner, p.parameter.index, p.parameter.path)
        std = errors.get(key)
        error = f" ± {_num(std, 3)}" if std is not None and math.isfinite(std) else ""
        lines.append(f"{p.parameter.label} = {_num(p.value)}{error}")
    return "\n".join(lines)
