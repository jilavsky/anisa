"""Regression values: Anisa's own output for fixed models, stored in the repository (PLAN.md §9
item 6).

The other tests compare the engine with independent references to the accuracy target (1e-4).
These compare it with *itself*, far more tightly (``RTOL``), so any change that moves a
number is noticed, even one well inside the accuracy target. A failure is not automatically a
bug, but it must be explained: if the change is an intended fix, regenerate the values and say
why in CHANGELOG.md::

    python -m tests.test_regression --write

Each case stores the full model (``AnisaModel.to_dict()``), so later edits to ``anisa.testsets``
do not move the references; only the engine (and the ``from_dict`` defaults) can.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from anisa.core.anisotropy import AnisotropyScan, calculate_scan
from anisa.core.engine import Engine
from anisa.core.model import AnisaModel, Population
from anisa.core.orientation import AngularDistribution
from anisa.core.sizedist import SizeDistribution

REFERENCE_FILE = Path(__file__).parent / "data" / "regression_values.json"
#: Far below the accuracy target (1e-4), far above rounding noise between platforms, BLAS
#: builds and thread counts (~1e-13 seen): a change that moves a value by more is a real one.
RTOL = 1e-8
#: Absolute floor for values that are essentially zero (I in 1/cm).
ATOL = 1e-30
Q = np.geomspace(1e-3, 0.5, 48)


# -- the cases ---------------------------------------------------------------------------------


def _distributions_model() -> AnisaModel:
    """Every size-distribution type and a table orientation, not used by the test systems."""
    from anisa import testsets

    directions = testsets.make_system("prolate").model.directions
    table = (0.2, 0.5, 1.0, 2.0, 3.0, 2.0, 1.0, 0.5, 0.3)

    def pop(name, size, alpha, omega=None, beta=2.0, **kw):
        return Population(
            name=name,
            radius=kw.pop("radius", 200.0),
            beta=beta,
            volume_fraction=0.004,
            delta_rho=1.0e11,
            size_dist=size,
            alpha_dist=alpha,
            omega_dist=omega or AngularDistribution(),
            **kw,
        )

    return AnisaModel(
        directions=copy.deepcopy(directions),
        populations=[
            pop(
                "gauss, parametric with floor",
                SizeDistribution("gauss", {"width": 40.0}, n_bins=40),
                AngularDistribution(par1=20.0, par2=6.0, par3=0.2),
            ),
            pop(
                "schulz-zimm, number weighted",
                SizeDistribution("schulz_zimm", {"width": 60.0}, n_bins=40, weighting="number"),
                AngularDistribution(par1=70.0, par2=2.0),
                AngularDistribution(par1=30.0, par2=4.0),
                beta=0.4,
            ),
            pop(
                "lsw, table in alpha",
                SizeDistribution("lsw", n_bins=40),
                AngularDistribution(mode="table", table=table),
                radius=150.0,
            ),
            pop(
                "ardell, table in omega",
                SizeDistribution("ardell", {"parameter": 2.5}, n_bins=40),
                AngularDistribution(par1=45.0, par2=3.0),
                AngularDistribution(mode="table", table=table),
                beta=0.6,
                radius=120.0,
            ),
        ],
    )


def build_cases() -> dict[str, AnisaModel]:
    """The models whose output is frozen: every test system, formulas 4a and 4b (refraction),
    and the distribution types the test systems do not use."""
    from anisa import testsets

    cases = {name: testsets.make_system(name).model for name in testsets.list_systems()}
    cases.pop("many")  # the prolate_oblate populations again, only more directions
    for formula in ("4a", "4b"):
        # strong contrast and a long wavelength, so the refraction term really matters
        model = testsets.make_system("prolate_oblate").model
        model.settings.formula = formula
        model.settings.wavelength = 1.5
        for population in model.populations:
            population.delta_rho *= 5.0
        cases[f"prolate_oblate_{formula}"] = model
    cases["distributions"] = _distributions_model()
    return cases


#: One azimuthal and one polar scan, on the prolate_oblate populations.
SCANS = (
    AnisotropyScan(
        label="omega at alpha 90", sweep="omega", fixed=90.0, q_values=(0.003, 0.03), n_points=37
    ),
    AnisotropyScan(
        label="alpha at omega 0", sweep="alpha", fixed=0.0, q_values=(0.003, 0.03), n_points=37
    ),
)


# -- calculating and storing -------------------------------------------------------------------


def calculate(model: AnisaModel, engine: Engine, q=Q) -> dict:
    """Everything stored for one model: I(Q) and each population per direction, derived values.

    The tests pass the Q values stored in the reference: ``np.geomspace`` differs in the last
    bit between platforms (libm), and the comparison must not depend on that.
    """
    q = np.asarray(q, dtype=float)
    result = engine.evaluate(model, [q] * len(model.directions))
    return {
        "intensity": [d.intensity.tolist() for d in result.directions],
        "populations": [d.populations.tolist() for d in result.directions],
        "surface_areas": np.asarray(result.surface_areas).tolist(),
        "number_densities": np.asarray(result.number_densities).tolist(),
    }


def calculate_scans(model: AnisaModel, engine: Engine) -> list[dict]:
    return [
        {
            "scan": scan.to_dict(),
            "intensity": calculate_scan(model, scan, engine).intensity.tolist(),
        }
        for scan in SCANS
    ]


def write_reference() -> Path:
    import anisa

    engine = Engine()
    cases = build_cases()
    data = {
        "_about": (
            "Anisa regression values (tests/test_regression.py). Regenerate only for an "
            "explained change: python -m tests.test_regression --write"
        ),
        "anisa_version": anisa.__version__,
        "written": date.today().isoformat(),
        "q": Q.tolist(),
        "cases": {
            name: {"model": model.to_dict(), **calculate(model, engine)}
            for name, model in cases.items()
        },
        "scans": {
            "model": cases["prolate_oblate"].to_dict(),
            "results": calculate_scans(cases["prolate_oblate"], engine),
        },
    }
    REFERENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_FILE.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return REFERENCE_FILE


# -- the tests ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine()


def _compare(actual, expected, what: str) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=RTOL,
        atol=ATOL,
        err_msg=f"{what} moved. If this is an intended fix, regenerate with "
        "`python -m tests.test_regression --write` and explain it in CHANGELOG.md.",
    )


def test_reference_covers_every_case(reference):
    assert sorted(reference["cases"]) == sorted(build_cases())
    np.testing.assert_allclose(reference["q"], Q, rtol=1e-12)  # last-bit differences by platform


@pytest.mark.parametrize("name", sorted(build_cases()))
def test_model_output_is_unchanged(reference, engine, name):
    case = reference["cases"][name]
    model = AnisaModel.from_dict(case["model"])
    assert model.to_dict() == case["model"], "the stored model no longer round-trips"
    actual = calculate(model, engine, reference["q"])
    for key in ("intensity", "populations", "surface_areas", "number_densities"):
        _compare(actual[key], case[key], f"{name}: {key}")


def test_anisotropy_scans_are_unchanged(reference, engine):
    model = AnisaModel.from_dict(reference["scans"]["model"])
    for actual, expected in zip(
        calculate_scans(model, engine), reference["scans"]["results"], strict=True
    ):
        assert actual["scan"] == expected["scan"]
        _compare(actual["intensity"], expected["intensity"], f"scan {expected['scan']['label']}")


def test_reference_values_are_finite_and_positive(reference):
    for name, case in reference["cases"].items():
        intensity = np.asarray(case["intensity"])
        assert np.all(np.isfinite(intensity)) and np.all(intensity > 0), name
        assert all(math.isfinite(v) and v > 0 for v in case["surface_areas"]), name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="regenerate the reference file")
    args = parser.parse_args(argv)
    if not args.write:
        parser.print_help()
        return 1
    print(f"wrote {write_reference()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
