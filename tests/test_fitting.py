"""Least-squares fitting: parameter selection, recovery of known parameters, bounds, revert,
cancel, uncertainties."""

from __future__ import annotations

import copy
import math
import os
import warnings

import numpy as np
import pytest

from anisa import demo
from anisa.core.engine import Engine
from anisa.core.fitting import (
    active_parameters,
    apply_values,
    fit,
    goodness_of_fit,
    monte_carlo,
    revert,
)
from anisa.core.model import AnisaModel, Population
from anisa.core.orientation import AngularDistribution


@pytest.fixture(scope="module")
def truth():
    return demo.synthesize(demo.demo_model(), seed=0)


@pytest.fixture(scope="module")
def fitted(truth):
    """The demo fit from a perturbed start, done once and shared (it takes about two seconds)."""
    model = demo.perturb_model(truth, seed=1, fraction=0.25)
    result = fit(model)
    return model, result


# -- which parameters vary --------------------------------------------------------------------


def test_active_parameters_follow_the_flags_in_a_fixed_order():
    model = demo.demo_model()
    assert active_parameters(model) == []
    model.populations[1].fit_spec("radius").fit = True
    model.populations[0].fit_spec("beta").fit = True
    model.directions[2].fit_spec().fit = True
    params = active_parameters(model)
    assert [(p.owner, p.index, p.path) for p in params] == [
        ("population", 0, "beta"),
        ("population", 1, "radius"),
        ("direction", 2, "background"),
    ]
    assert params[1].label == "Pop 2 (interlamellar pores): Radius"
    assert params[1].igor_name == "Pop2_Radius"  # the Igor name is kept for Igor users
    assert params[2].label == "Dir 3 (in plane, y): Background"
    assert params[2].igor_name == "Dir3_Background"
    assert params[1].value == model.populations[1].radius


def test_limits_default_to_the_table_and_none_means_infinite():
    model = demo.demo_model()
    pop = model.populations[0]
    pop.fit_spec("radius").fit = True
    pop.fit_spec("volume_fraction").fit = True
    pop.fit_spec("volume_fraction").max = None
    radius, vf = active_parameters(model)
    assert (radius.lower, radius.upper) == (10.0, 1.0e7)
    assert vf.lower == 1e-6 and vf.upper == 1.0  # no user limit: the physical bound remains
    model.directions[0].fit_spec().fit = True
    assert active_parameters(model)[-1].lower == -math.inf


def test_no_limits_fits_within_the_physical_bounds_only():
    """pyIrena's "No limits?": the user's limits are ignored, HARD_LIMITS never are."""
    model = demo.demo_model()
    pop = model.populations[0]
    for path in ("radius", "beta"):
        pop.fit_spec(path).fit = True
        pop.fit_spec(path).min, pop.fit_spec(path).max = 100.0, 200.0
    radius, beta = active_parameters(model, use_limits=False)
    assert (radius.lower, radius.upper) == (1.0, math.inf)
    assert (beta.lower, beta.upper) == (0.01, 100.0)


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        ("radius", 500.0, (100.0, 2500.0)),
        ("volume_fraction", 0.5, (0.1, 1.0)),  # clamped to the physical bound
        ("beta", 50.0, (10.0, 100.0)),
        ("background", -2.0, (-10.0, -0.4)),
        ("alpha_par1", 30.0, (-15.0, 75.0)),  # angle: +-45 deg
        ("pack", 0.0, None),  # no bracket around zero
    ],
)
def test_fix_limits_brackets_the_value(path, value, expected):
    from anisa.core.fitting import suggested_limits

    got = suggested_limits(path, value)
    assert got == (pytest.approx(expected) if expected else None)


def test_fit_reports_pyirena_quality_metrics(fitted):
    _, result = fitted
    assert result.quality is not None and result.quality["n_valid"] == result.n_points
    assert 0.5 < result.quality["robust_scale_s"] < 2.0  # demo noise matches its sigma


def test_parameters_that_do_not_apply_are_skipped():
    pop = Population(
        alpha_dist=AngularDistribution(mode="table", table=(1.0, 2.0, 1.0)), use_interference=False
    )
    for path in ("alpha_par1", "alpha_par2", "omega_par2", "eta", "pack", "radius"):
        pop.fit_spec(path).fit = True
    names = [p.path for p in active_parameters(AnisaModel([], [pop]))]
    assert names == ["radius", "omega_par2"]  # table alpha and no interference are skipped
    pop.use_interference = True
    assert {"eta", "pack"} <= {p.path for p in active_parameters(AnisaModel([], [pop]))}


def test_each_population_uses_its_own_orientation_mode():
    """Igor read population 1's 'use parameters' flags for every population (a bug)."""
    parametric = Population(alpha_dist=AngularDistribution(par1=0.0, par2=10.0))
    table = Population(alpha_dist=AngularDistribution(mode="table", table=(1.0, 3.0, 1.0)))
    for pop in (parametric, table):
        pop.fit_spec("alpha_par2").fit = True
    params = active_parameters(AnisaModel([], [parametric, table]))
    assert [(p.index, p.path) for p in params] == [(0, "alpha_par2")]
    # and in the opposite order the answer follows the population, not its position
    params = active_parameters(AnisaModel([], [table, parametric]))
    assert [(p.index, p.path) for p in params] == [(1, "alpha_par2")]


# -- recovering known parameters --------------------------------------------------------------


def test_fit_recovers_the_true_parameters_from_a_perturbed_start(truth, fitted):
    model, result = fitted
    assert result.success and not result.cancelled
    assert result.n_parameters == 8 and result.n_points == 480
    # data noise equals the stored uncertainty, so a correct fit has chi^2 per dof ~ 1
    assert 0.85 < result.reduced_chi_squared < 1.2
    for p in result.parameters:
        true_value = truth.populations[p.parameter.index].get_parameter(p.parameter.path)
        assert p.std > 0 and np.isfinite(p.std)
        assert abs(p.value - true_value) < 3.5 * p.std, p.parameter.label
        assert abs(p.value / true_value - 1.0) < 0.1, p.parameter.label
        assert not p.at_lower and not p.at_upper
    # the model itself carries the result
    assert model.populations[1].radius == pytest.approx(result.parameters[3].value)
    assert result.statistics.reduced < 1.2


def test_fit_improves_chi_squared_enormously(truth, fitted):
    _, result = fitted
    start = demo.perturb_model(truth, seed=1, fraction=0.25)
    assert goodness_of_fit(start).chi_squared > 50 * result.chi_squared


def test_fit_recovers_the_background(truth):
    model = copy.deepcopy(truth)
    for direction in model.directions:
        direction.fit_spec().fit = True
        direction.background = 0.4  # truth is 0.05
    result = fit(model)
    assert result.success
    for direction, p in zip(model.directions, result.parameters, strict=True):
        assert abs(direction.background - 0.05) < 4 * p.std
        assert p.parameter.path == "background"
    assert 0.85 < result.reduced_chi_squared < 1.2


def test_per_direction_statistics_add_up(fitted):
    model, result = fitted
    stats = result.statistics
    assert sum(c for c in stats.direction_chi_squared if c is not None) == pytest.approx(
        stats.chi_squared
    )
    assert sum(stats.direction_points) == stats.n_points == result.n_points
    assert all(0.7 < stats.direction_reduced(i) < 1.4 for i in range(4))
    assert stats.chi_squared == pytest.approx(result.chi_squared)


def test_directions_not_in_use_or_without_data_are_left_out(truth):
    model = copy.deepcopy(truth)
    model.directions[1].use = False
    model.directions[3].q = model.directions[3].intensity = model.directions[3].uncertainty = None
    stats = goodness_of_fit(model)
    assert stats.direction_chi_squared[1] is None and stats.direction_chi_squared[3] is None
    assert stats.direction_points == (120, 0, 120, 0)
    assert stats.n_points == 240


# -- bounds, revert, cancel -------------------------------------------------------------------


def test_limits_are_respected_and_reported(truth):
    model = copy.deepcopy(truth)
    pop = model.populations[1]
    pop.radius = 3500.0
    spec = pop.fit_spec("radius")
    spec.fit, spec.min, spec.max = True, 3000.0, 3800.0  # the truth, 4000, is out of reach
    result = fit(model)
    (p,) = result.parameters
    assert p.at_upper and not p.at_lower
    assert 3000.0 <= pop.radius <= 3800.0 + 1e-6
    assert pop.radius == pytest.approx(3800.0)


def test_a_start_outside_the_limits_is_pulled_inside(truth):
    model = copy.deepcopy(truth)
    pop = model.populations[0]
    spec = pop.fit_spec("volume_fraction")
    spec.fit, spec.min, spec.max = True, 0.005, 0.02
    pop.volume_fraction = 0.5  # far outside
    result = fit(model)
    assert 0.005 <= pop.volume_fraction <= 0.02 and result.n_evaluations > 1


def test_revert_restores_the_start_values(truth):
    model = demo.perturb_model(truth, seed=2, fraction=0.2)
    before = model.to_dict()
    result = fit(model)
    assert model.to_dict() != before
    revert(model, result)
    assert model.to_dict() == before


def test_apply_false_leaves_the_model_untouched(truth):
    model = demo.perturb_model(truth, seed=2, fraction=0.2)
    before = model.to_dict()
    result = fit(model, apply=False)
    assert model.to_dict() == before
    assert result.reduced_chi_squared < 2  # but the fit itself ran
    apply_values(model, [p.parameter for p in result.parameters], result.values())
    assert goodness_of_fit(model).reduced < 2


def test_cancel_returns_the_best_parameters_found_so_far(truth):
    model = demo.perturb_model(truth, seed=1, fraction=0.25)
    start_chi = goodness_of_fit(model).chi_squared
    seen = []

    def cancel():
        return len(seen) >= 25

    result = fit(model, progress=lambda n, chi: seen.append((n, chi)), cancel=cancel)
    assert result.cancelled and not result.success
    assert result.n_evaluations == 25
    assert [n for n, _ in seen] == list(range(1, 26))  # progress after every evaluation
    assert result.chi_squared < start_chi  # best so far, not the last trial
    assert goodness_of_fit(model).chi_squared == pytest.approx(result.chi_squared)
    assert result.covariance is None


def test_max_nfev_limits_the_work(truth):
    model = demo.perturb_model(truth, seed=1, fraction=0.25)
    result = fit(model, max_nfev=6)
    assert result.n_evaluations <= 6 * (1 + result.n_parameters)  # jacobian columns add calls
    assert not result.success


def test_problems_are_reported_clearly(truth):
    with pytest.raises(ValueError, match="no parameter is marked"):
        fit(copy.deepcopy(truth))
    flagged = copy.deepcopy(truth)
    flagged.populations[0].fit_spec("radius").fit = True
    for d in flagged.directions:
        d.q = d.intensity = d.uncertainty = None
    with pytest.raises(ValueError, match="no data"):
        fit(flagged)
    bad = copy.deepcopy(truth)
    spec = bad.populations[0].fit_spec("radius")
    spec.fit, spec.min, spec.max = True, 500.0, 500.0
    with pytest.raises(ValueError, match="not below"):
        fit(bad)


def test_a_failure_leaves_the_model_at_its_start_values(truth, monkeypatch):
    model = demo.perturb_model(truth, seed=1, fraction=0.25)
    before = model.to_dict()
    calls = {"n": 0}
    original = Engine.evaluate

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 12:
            raise RuntimeError("boom")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Engine, "evaluate", flaky)
    with pytest.raises(RuntimeError):
        fit(model)
    assert model.to_dict() == before


# -- uncertainties ----------------------------------------------------------------------------


def test_covariance_is_consistent_with_the_reported_errors(fitted):
    _, result = fitted
    cov = result.covariance
    assert cov.shape == (8, 8)
    np.testing.assert_allclose(cov, cov.T, rtol=1e-8, atol=0)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-12 * np.abs(cov).max())
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), [p.std for p in result.parameters])


def test_errors_do_not_depend_on_the_absolute_scale_of_the_uncertainties(truth):
    """Scaling sigma changes chi^2 but must not change the parameter errors (the covariance is
    scaled by the reduced chi^2), so a pessimistic or optimistic sigma is harmless."""
    a = demo.perturb_model(truth, seed=3, fraction=0.1)
    b = copy.deepcopy(a)
    for d in b.directions:
        d.uncertainty = 3.0 * d.uncertainty
    ra, rb = fit(a), fit(b)
    assert rb.reduced_chi_squared == pytest.approx(ra.reduced_chi_squared / 9.0, rel=1e-2)
    for pa, pb in zip(ra.parameters, rb.parameters, strict=True):
        assert pb.std == pytest.approx(pa.std, rel=2e-2)
        assert pb.value == pytest.approx(pa.value, rel=1e-3)


def test_monte_carlo_agrees_with_the_covariance(fitted):
    model, result = fitted
    before = model.to_dict()
    mc = monte_carlo(model, result, n_runs=8, seed=5, workers=1)
    assert model.to_dict() == before  # the model is not modified
    assert mc.values.shape == (8, 8) and mc.n_failed == 0
    ratio = mc.std / np.array([p.std for p in result.parameters])
    # eight runs estimate a standard deviation to ~25 %: this only catches gross disagreement
    assert np.all((ratio > 0.25) & (ratio < 4.0)), ratio


def test_monte_carlo_is_reproducible_for_a_seed(fitted):
    model, result = fitted
    a = monte_carlo(model, result, n_runs=2, seed=5, workers=1)
    b = monte_carlo(model, result, n_runs=2, seed=5, workers=1)
    c = monte_carlo(model, result, n_runs=2, seed=6, workers=1)
    np.testing.assert_array_equal(a.values, b.values)
    assert not np.array_equal(a.values, c.values)


def test_monte_carlo_in_worker_processes(fitted):
    model, result = fitted
    mc = monte_carlo(model, result, n_runs=2, seed=1, workers=2)
    assert mc.values.shape == (2, 8) and mc.n_failed == 0
    serial = monte_carlo(model, result, n_runs=2, seed=1, workers=1)
    np.testing.assert_allclose(mc.values, serial.values, rtol=1e-6)  # same seeds, same answers


def test_monte_carlo_progress_cancel_and_validation(fitted):
    model, result = fitted
    done = []
    monte_carlo(
        model, result, n_runs=3, workers=1, progress=lambda n, total: done.append((n, total))
    )
    assert done == [(1, 3), (2, 3), (3, 3)]
    partial = monte_carlo(model, result, n_runs=4, workers=1, cancel=lambda: True)
    assert partial.values.shape[0] == 0 and np.all(np.isnan(partial.std))
    with pytest.raises(ValueError, match="at least 2"):
        monte_carlo(model, result, n_runs=1)


def test_monte_carlo_serial_cancel_stops_inside_a_refit(fitted):
    """Cancel is passed into each serial refit: it stops within one evaluation, and the
    interrupted run is dropped, not counted as failed."""
    model, result = fitted
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 3  # the 1st call is between runs, the next ones inside the refit

    mc = monte_carlo(model, result, n_runs=4, workers=1, cancel=cancel)
    assert mc.values.shape == (0, len(result.parameters)) and mc.n_failed == 0
    assert len(calls) == 4  # nothing polled, and nothing run, after the first True


def test_monte_carlo_cancel_terminates_worker_processes_without_waiting(fitted):
    """Closing the window during a Monte-Carlo job must not wait for the refits in progress
    (review 2026-11-15): the pool is shut down at once and its workers are terminated."""
    import multiprocessing
    import time

    model, result = fitted
    slow = copy.deepcopy(model)  # a fine grid: one refit takes ~10 s on an M5 Max, longer on CI
    slow.settings.n_alpha, slow.settings.n_omega, slow.settings.points_per_period = 512, 1024, 96
    started = time.perf_counter()
    flipped = []

    def cancel():
        if time.perf_counter() - started > 3.0:  # the workers are busy refitting by then
            flipped.append(time.perf_counter())
            return True
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # resolution-cap warnings of the fine grid
        mc = monte_carlo(slow, result, n_runs=4, workers=2, cancel=cancel)
    returned = time.perf_counter()
    assert flipped, "cancel was never polled"
    # waiting for the two refits in progress (the old behaviour) takes many seconds more
    assert returned - flipped[0] < 3.0
    assert mc.values.shape[0] == 0 and mc.n_requested == 4
    # the workers are terminated; the pool's manager thread may still be reaping them, and a
    # waitpid race between two threads makes is_alive() briefly report a dead child as alive
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline and any(
        p.is_alive() for p in multiprocessing.active_children()
    ):
        time.sleep(0.05)
    assert not [p for p in multiprocessing.active_children() if p.is_alive()]


@pytest.mark.parametrize("change", ["untick", "tick"])
def test_monte_carlo_varies_the_parameters_of_the_fit_not_the_current_flags(fitted, change):
    """Review 2026-12-24 H5: the flags changed after the fit. Unticking a fitted parameter gave
    too few columns; ticking one that sorts earlier shifted every error to the wrong parameter."""
    model, result = fitted
    edited = copy.deepcopy(model)
    fitted_paths = {(p.parameter.index, p.parameter.path) for p in result.parameters}
    if change == "untick":
        first = result.parameters[0].parameter
        edited.populations[first.index].fit_spec(first.path).fit = False
    else:  # tick a parameter of population 1 that is not fitted (it sorts before the others)
        path = next(
            path
            for path in edited.populations[0].parameter_paths()
            if (0, path) not in fitted_paths and path in ("radius", "beta", "volume_fraction")
        )
        edited.populations[0].fit_spec(path).fit = True
    assert [p.label for p in active_parameters(edited)] != [
        p.parameter.label for p in result.parameters
    ]
    reference = monte_carlo(model, result, n_runs=2, seed=3, workers=1)
    mc = monte_carlo(edited, result, n_runs=2, seed=3, workers=1)
    assert mc.values.shape == (2, len(result.parameters)) and mc.n_failed == 0
    np.testing.assert_allclose(mc.values, reference.values, rtol=1e-6)


def test_fit_with_explicit_parameters_ignores_the_flags(truth):
    model = demo.perturb_model(truth, seed=1, fraction=0.25)
    chosen = active_parameters(model)[:2]
    for pop in model.populations:
        for spec in pop.fit_specs.values():
            spec.fit = False
    result = fit(model, parameters=chosen, max_nfev=5)
    assert [p.parameter.label for p in result.parameters] == [p.label for p in chosen]


def test_blas_threads_are_pinned_while_workers_start_and_restored_after(monkeypatch):
    """Review 2026-12-24, M7: a spawned worker loads BLAS on import, before any pool
    initializer runs, so the variables must be set in the parent around the pool."""
    from anisa.core import fitting

    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("VECLIB_MAXIMUM_THREADS", raising=False)
    with fitting._limit_blas_threads(1):
        assert all(os.environ[name] == "1" for name in fitting._BLAS_THREAD_ENV)
    assert os.environ["OMP_NUM_THREADS"] == "7" and "VECLIB_MAXIMUM_THREADS" not in os.environ


def test_beta_fit_limits_are_clipped_to_the_allowed_range():
    from anisa.core.model import BETA_MAX, BETA_MIN, FitSpec

    pop = Population(beta=2.0)
    pop.fit_specs["beta"] = FitSpec(fit=True, min=0.0, max=None)
    (parameter,) = active_parameters(AnisaModel([], [pop]))
    assert (parameter.lower, parameter.upper) == (BETA_MIN, BETA_MAX)


def test_pack_upper_limit_is_clipped_for_old_projects():
    """Projects written before 0.0.1b3 store the old default pack limit of 16, past the point
    where the interference factor turns negative."""
    from anisa.core.model import PACK_MAX, FitSpec

    pop = Population(use_interference=True, pack=2.0)
    pop.fit_specs["pack"] = FitSpec(fit=True, min=0.0, max=16.0)
    (parameter,) = active_parameters(AnisaModel([], [pop]))
    assert parameter.upper == PACK_MAX


# -- review G31: contrast and size-distribution parameters are fittable -----------------------


def test_contrast_is_fitted_only_with_the_refraction_formulas():
    """With 4c, Delta rho scales the intensity exactly like the volume fraction (degenerate)."""
    pop = Population()
    pop.fit_spec("delta_rho").fit = True
    model = AnisaModel([], [pop])
    assert active_parameters(model) == []
    model.settings.formula = "4a"
    (parameter,) = active_parameters(model)
    assert parameter.path == "delta_rho" and parameter.igor_name == "Pop1_DeltaRho"


def test_size_parameters_apply_only_to_their_distribution_type():
    from anisa.core.sizedist import SizeDistribution

    pop = Population(size_dist=SizeDistribution("lognormal", {"min_size": 10.0, "sdeviation": 0.3}))
    for path in ("size_width", "size_min_size", "size_sdeviation", "size_parameter"):
        pop.fit_spec(path).fit = True
    paths = [p.path for p in active_parameters(AnisaModel([], [pop]))]
    assert paths == ["size_min_size", "size_sdeviation"]


def test_fit_recovers_a_size_distribution_width():
    """Spheres (formula 4c) with a Gauss distribution: the width comes back from a fit."""
    from anisa.core.engine import Engine
    from anisa.core.model import Direction
    from anisa.core.sizedist import SizeDistribution

    truth = Population(
        radius=300.0,
        volume_fraction=0.02,
        delta_rho=1e11,
        size_dist=SizeDistribution("gauss", {"width": 45.0}),
    )
    q = np.geomspace(3e-3, 0.08, 120)
    intensity = Engine().evaluate(AnisaModel([Direction()], [truth]), [q]).directions[0].intensity
    rng = np.random.default_rng(4)
    sigma = 0.01 * intensity
    data = Direction(
        q=q, intensity=intensity + sigma * rng.standard_normal(q.size), uncertainty=sigma
    )
    start = copy.deepcopy(truth)
    start.set_parameter("size_width", 70.0)
    start.fit_spec("size_width").fit = True
    model = AnisaModel([data], [start])
    result = fit(model)
    (width,) = result.parameters
    assert width.parameter.path == "size_width"
    assert abs(width.value - 45.0) < 4 * width.std and abs(width.value - 45.0) < 2.0
    assert model.populations[0].size_dist.params["width"] == pytest.approx(width.value)
