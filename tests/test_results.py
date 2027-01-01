"""Results file: round trip, standard errors, and readability by pyIrena's NXcanSAS readers."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from pyirena.io import discover_scattering, load_scattering

from anisa import testsets
from anisa.core.engine import Engine
from anisa.core.fitting import fit
from anisa.io.project import load_project
from anisa.io.results import (
    RESULTS_SUFFIX,
    load_results,
    parameter_name,
    read_summary,
    save_results,
)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("results")
    truth = testsets.write_test_system("prolate_oblate", folder, "dat")
    model = load_project(truth.with_name("prolate_oblate_start.anisa.json"))
    result = fit(model, engine=Engine())
    return model, result, folder


def test_suffix_is_appended_and_file_written_atomically(fitted, tmp_path):
    model, _, _ = fitted
    path = save_results(model, tmp_path / "out")
    assert path.name == "out" + RESULTS_SUFFIX and path.is_file()
    assert not list(tmp_path.glob(".*.tmp"))
    assert save_results(model, tmp_path / "plain.h5").name == "plain.h5"


def test_round_trip_restores_model_and_data_without_the_source_files(fitted, tmp_path):
    model, result, folder = fitted
    path = save_results(model, tmp_path / "r", fit=result)
    back = load_results(path)
    assert back.to_dict() == model.to_dict()
    for a, b in zip(model.directions, back.directions, strict=True):
        np.testing.assert_array_equal(a.q, b.q)
        np.testing.assert_array_equal(a.intensity, b.intensity)
        np.testing.assert_array_equal(a.uncertainty, b.uncertainty)
        assert b.source is not None and b.source.fingerprint == a.source.fingerprint


def test_file_has_one_sasentry_per_direction_readable_by_pyirena(fitted, tmp_path):
    model, result, _ = fitted
    path = save_results(model, tmp_path / "r", fit=result)
    locations = discover_scattering(path)
    assert len(locations) == len(model.directions)
    for location, direction in zip(locations, model.directions, strict=True):
        record = load_scattering(location)
        np.testing.assert_allclose(record.q, direction.q)
        np.testing.assert_allclose(record.intensity, direction.intensity)


def test_model_curves_are_stored_and_consistent(fitted, tmp_path):
    model, result, _ = fitted
    path = save_results(model, tmp_path / "r", fit=result)
    expected = Engine().evaluate(model, [d.q for d in model.directions])
    with h5py.File(path, "r") as f:
        for i, calculated in enumerate(expected.directions, start=1):
            process = f[f"entry/dir{i:02d}/anisa_results"]
            np.testing.assert_allclose(process["I_model"][()], calculated.intensity)
            np.testing.assert_allclose(
                process["I_populations"][()].sum(axis=0) + process["background"][()],
                process["I_model"][()],
                rtol=1e-12,
            )
            assert process.attrs["alpha_q_deg"] == model.directions[i - 1].alpha_q
            assert "fit_quality" in process
            residuals = process["residuals"][()]
            assert 0.7 < np.sqrt(np.mean(residuals**2)) < 1.4  # a good fit: chi ~ 1


def test_summary_has_values_errors_limits_and_derived_quantities(fitted, tmp_path):
    model, result, _ = fitted
    summary = read_summary(save_results(model, tmp_path / "r", fit=result))
    name = parameter_name("population", 1, "radius")
    entry = summary.parameters[name]
    assert entry["value"] == pytest.approx(model.populations[1].radius)
    assert (
        entry["fit"]
        and entry["std"] > 0
        and entry["limit_low"] < entry["value"] < entry["limit_high"]
    )
    assert np.isnan(summary.parameters[parameter_name("population", 1, "beta")]["std"])
    assert summary.fit["reduced_chi_squared"] == pytest.approx(result.reduced_chi_squared)
    assert summary.derived["surface_area"].shape == (2,)
    assert summary.derived["total_surface_area"] == pytest.approx(
        summary.derived["surface_area"].sum()
    )
    assert len(summary.direction_quality) == len(model.directions)
    assert summary.direction_quality[0]["n_valid"] > 0


def test_directions_without_data_are_kept(tmp_path):
    model = testsets.make_system("spheres").model  # no data attached
    path = save_results(model, tmp_path / "nodata")
    back = load_results(path)
    assert len(back.directions) == 6 and all(d.q is None for d in back.directions)


def test_rejects_files_that_are_not_results(tmp_path):
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f.create_group("entry")
    with pytest.raises(ValueError, match="not an Anisa results file"):
        load_results(other)
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / "missing.h5")
    with pytest.raises(ValueError, match="not an Anisa results file"):
        read_summary(other)


def test_mismatched_result_is_refused(fitted, tmp_path):
    model, _, _ = fitted
    many = testsets.make_system("many").model  # twelve directions against the model's six
    q = np.geomspace(1e-3, 0.3, 10)
    other = Engine().evaluate(many, [q] * len(many.directions))
    with pytest.raises(ValueError, match="does not match"):
        save_results(model, tmp_path / "x", result=other)


def test_per_direction_fit_quality_counts_only_the_parameters_acting_on_it(fitted, tmp_path):
    """Shared (population) parameters act on every direction, a background only on its own."""
    from anisa.core.fitting import active_parameters

    model, result, _ = fitted
    path = save_results(model, tmp_path / "quality", fit=result)
    active = active_parameters(model)
    n_shared = sum(p.owner == "population" for p in active)
    for index, quality in enumerate(read_summary(path).direction_quality):
        own = sum(p.owner == "direction" and p.index == index for p in active)
        assert quality["dof"] == quality["n_valid"] - n_shared - own


def test_a_result_on_other_q_values_than_the_data_is_rejected(fitted, tmp_path):
    model, _, _ = fitted
    other = Engine().evaluate(model, [np.geomspace(1e-3, 0.1, 7) for _ in model.directions])
    with pytest.raises(ValueError, match="does not match"):
        save_results(model, tmp_path / "mismatch", result=other)


def test_directions_are_read_in_numeric_order():
    """Review 2026-12-24, L11: ``dir100`` sorted before ``dir11`` as text."""
    from anisa.io.results import _direction_keys

    names = ["dir100", "dir11", "dir02", "sasdata", "dir99", "dir01"]
    assert _direction_keys(names) == ["dir01", "dir02", "dir11", "dir99", "dir100"]


def test_a_results_file_from_a_newer_anisa_warns(tmp_path):
    """Review 2026-12-24, L12: as load_project does."""
    model = testsets.make_system("spheres").model
    path = save_results(model, tmp_path / "newer")
    with h5py.File(path, "a") as f:
        f.attrs["schema_version"] = 99
    with pytest.warns(UserWarning, match="newer Anisa"):
        load_results(path)
    with pytest.warns(UserWarning, match="newer Anisa"):
        read_summary(path)


def test_markdown_report_lists_parameters_errors_and_fit(fitted):
    """Review G32: the text behind Copy results / Save report."""
    from anisa.core.report import graph_annotation, markdown_report

    model, result, _ = fitted
    text = markdown_report(model, fit=result, statistics=result.statistics, warnings=["cap"])
    assert text.startswith("# Anisa results")
    assert text.count("## Population") == len(model.populations)
    assert "Pop1_Radius" in text and "± std" in text and "## Fit" in text
    assert "## Reduced accuracy" in text and "- cap" in text
    note = graph_annotation(result)
    assert note.splitlines()[0].startswith("χ²/dof") and len(note.splitlines()) == 1 + len(
        result.parameters
    )


# -- file format 3 (0.1.0): plain /entry container, covariance ---------------------------------


def test_entry_is_a_plain_container_and_only_directions_are_sas_entries(fitted, tmp_path):
    """/entry holds no SASdata, so it must not claim to be a SASentry or carry a definition."""
    model, result, _ = fitted
    path = save_results(model, tmp_path / "r", fit=result)
    with h5py.File(path, "r") as f:
        entry = f["entry"]
        assert entry.attrs["NX_class"] == "NXentry"
        assert "canSAS_class" not in entry.attrs and "definition" not in entry
        assert entry.attrs["default"] == "dir01"
        for i in range(1, len(model.directions) + 1):
            sub = entry[f"dir{i:02d}"]
            assert sub.attrs["canSAS_class"] == "SASentry"
            assert sub["definition"][()].decode() == "NXcanSAS"
            assert sub["sasdata"].attrs["canSAS_class"] == "SASdata"


def test_covariance_is_stored_with_its_parameter_names(fitted, tmp_path):
    model, result, _ = fitted
    summary = read_summary(save_results(model, tmp_path / "r", fit=result))
    names = [
        parameter_name(r.parameter.owner, r.parameter.index, r.parameter.path)
        for r in result.parameters
    ]
    assert summary.covariance_parameters == names
    np.testing.assert_array_equal(summary.covariance, result.covariance)
    # the stored errors are the square roots of its diagonal
    for name, variance in zip(names, np.diag(summary.covariance), strict=True):
        assert summary.parameters[name]["std"] == pytest.approx(np.sqrt(variance), rel=1e-12)
    correlation = summary.correlation
    np.testing.assert_allclose(np.diag(correlation), 1.0, rtol=1e-12)
    assert np.all(np.abs(correlation) <= 1.0 + 1e-9)
    assert "covariance" not in summary.fit and "covariance_parameters" not in summary.fit


def test_results_without_a_fit_have_no_covariance(fitted, tmp_path):
    model, _, _ = fitted
    summary = read_summary(save_results(model, tmp_path / "nofit"))
    assert summary.covariance is None and summary.correlation is None
    assert summary.covariance_parameters == [] and summary.fit == {}


def test_files_of_format_2_still_open(fitted, tmp_path):
    """A 0.0.1b4 file: /entry claimed SASentry with definition NXsas, no covariance."""
    model, result, _ = fitted
    path = save_results(model, tmp_path / "old", fit=result)
    with h5py.File(path, "r+") as f:
        f.attrs["schema_version"] = 2
        f["entry"].attrs["canSAS_class"] = "SASentry"
        del f["entry"].attrs["default"]
        f["entry"].create_dataset("definition", data="NXsas")
        del f["anisa/fit/covariance"], f["anisa/fit/covariance_parameters"]
    back = load_results(path)
    assert back.to_dict() == model.to_dict()
    summary = read_summary(path)
    assert summary.covariance is None
    assert summary.fit["reduced_chi_squared"] == pytest.approx(result.reduced_chi_squared)
    assert len(discover_scattering(path)) == len(model.directions)


def test_api_summary_reports_the_correlations_as_json(fitted, tmp_path):
    import json

    from anisa import api

    model, result, _ = fitted
    data = api.summary(save_results(model, tmp_path / "r", fit=result))
    json.dumps(data, allow_nan=False)
    n = len(result.parameters)
    assert len(data["covariance_parameters"]) == n
    assert len(data["correlation"]) == n and len(data["correlation"][0]) == n
    assert data["correlation"][0][0] == pytest.approx(1.0)
