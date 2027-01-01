"""The benchmark module (``python -m anisa.benchmark``) and the performance targets of PLAN.md §3.

The ``performance`` tests time the engine against generous limits; they are deselected by
default (``addopts`` in pyproject.toml) and run with ``pytest -m performance``.
"""

from __future__ import annotations

import math

import pytest

from anisa import benchmark


def test_a_scenario_reports_its_time_and_peak_memory():
    out = benchmark.run_scenario("calc_1x1")
    assert out["seconds"] > 0
    assert math.isnan(out["peak_mb"]) or out["peak_mb"] > 10


def test_a_scenario_in_a_fresh_process():
    out = benchmark._run_in_child("import", timeout=120)
    assert "error" not in out and out["process_seconds"] > 0


def test_machine_info_is_complete():
    info = benchmark.machine_info("test")
    for key in ("cpu", "cores", "ram_gb", "os", "python", "numpy", "scipy", "anisa", "date"):
        assert info[key] not in (None, ""), key


def test_rows_are_appended_to_both_tables_and_numbered(tmp_path):
    machine = benchmark.machine_info("first")
    results = {
        "import": {"peak_mb": 118.0},
        "calc_1x1": {"seconds": 0.0023, "peak_mb": 119.0},
        "calc_large": {"error": "timed out after 1800 s"},
        "fit": {"seconds": 0.81, "evaluations": 66, "peak_mb": 190.0},
    }
    path = tmp_path / "RESULTS.md"
    assert benchmark.append_to_table(path, machine, results) == 1
    assert benchmark.append_to_table(path, benchmark.machine_info("second"), results) == 2
    text = path.read_text(encoding="utf-8")
    machines = text.split("## Results")[0]
    table = text.split("## Results")[1]
    assert "| 1 | first |" in machines and "| 2 | second |" in machines
    row = next(line for line in table.splitlines() if line.startswith("| 2 |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    header = next(line for line in table.splitlines() if line.startswith("| # |"))
    assert len(cells) == len(header.strip("|").split("|"))
    assert cells[1] == "118" and cells[2] == "2.3 ms" and cells[7] == "failed"
    assert cells[11] == "810 ms (66)" and cells[-1] == "190"


def test_the_repository_results_file_has_the_markers():
    from pathlib import Path

    text = (Path(__file__).parents[1] / "benchmarks" / "RESULTS.md").read_text(encoding="utf-8")
    assert benchmark.MACHINES_END in text and benchmark.RESULTS_END in text


# -- performance targets (PLAN.md §3), generous limits: CI runners are slow and shared ----------


@pytest.mark.performance
def test_one_direction_one_population_is_fast():
    # target 10 ms on a laptop
    assert benchmark.run_scenario("calc_1x1")["seconds"] < 0.1


@pytest.mark.performance
def test_fifteen_directions_five_populations_stay_interactive():
    # target < 1 s on a laptop, 0.3 s on the development Mac
    assert benchmark.run_scenario("calc_15x5")["seconds"] < 5.0


@pytest.mark.performance
def test_a_typical_fit_takes_seconds_not_minutes():
    # 0.8 s on the development Mac
    assert benchmark.run_scenario("fit")["seconds"] < 30.0
