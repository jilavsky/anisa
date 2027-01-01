"""
How fast Anisa runs on this computer, and how much memory it needs.

Run it on any machine where Anisa is installed (no repository needed)::

    python -m anisa.benchmark                                  # print the results
    python -m anisa.benchmark --label "office PC" --append RESULTS.md

``--append`` adds this machine as a new row to the two tables of a results file (the
repository keeps one in ``benchmarks/RESULTS.md``; a missing file is created). ``--json`` saves
the raw numbers. ``--quick`` skips the slow scenarios.

Each scenario runs in a fresh Python process, so its time is the *cold* time a user sees the
first time (nothing cached) and its memory is that scenario's own peak (resident set size),
including the ~100-200 MB of Python, NumPy and SciPy themselves (the ``import`` scenario).

Scenarios (formula 4c and default grids unless stated; 300 Q points per direction):

=================  ================================================================================
``import``         start Python and import Anisa: the memory floor
``calc_1x1``       1 direction x 1 population, monodisperse (target <= 10 ms)
``calc_6x3``       6 directions x 3 populations, Gauss size distribution, R 200-520 A, and the
                   cached re-evaluation after one volume fraction changes (what a fit step costs)
``calc_15x5``      15 x 5, Gauss, R 200-720 A, all threads (target < 1 s), and on 1 thread
``calc_large``     15 x 5, Gauss, R up to 2100 A at Q to 0.1 (orientation grids of ~1.4 M nodes):
                   the hard case, where memory peaks; all threads and 1 thread
``calc_4a``        the ``prolate_oblate`` test system with formula 4a (refraction), 6 x 2
``fit``            fit of the ``prolate_oblate`` test system (6 directions, 2 populations, 120 Q
                   points each, 6 parameters) from its perturbed start
``monte_carlo``    10 Monte-Carlo refits of that fit on all cores (worker processes; their
                   memory is not in this process's peak)
=================  ================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import date
from pathlib import Path

__all__ = ["SCENARIOS", "engine_model", "machine_info", "main", "run_all", "run_scenario"]

Q_POINTS = 300


# -- memory ------------------------------------------------------------------------------------


def peak_memory_mb() -> float:
    """Peak resident memory of this process in MB (NaN where it cannot be read)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        try:
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            )
        except (AttributeError, OSError):
            return float("nan")
        return counters.PeakWorkingSetSize / 2**20 if ok else float("nan")
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KB else


# -- the scenarios (each runs in its own process) ----------------------------------------------


def engine_model(n_dir: int, n_pop: int, size_dist: str, radius_scale: float, **settings):
    """The synthetic engine benchmark model (also used by ``benchmarks/performance.py``).

    ``radius_scale`` 0.4 gives R = 200-720 A (phase span <= ~300 at Q = 0.1); 1.0 gives R up to
    2100 A, a deliberately harsh case.
    """
    import numpy as np

    from anisa.core.model import AnisaModel, CalcSettings, Direction, Population
    from anisa.core.orientation import AngularDistribution
    from anisa.core.sizedist import SizeDistribution

    rng = np.random.default_rng(1)
    populations = []
    for i in range(n_pop):
        radius = radius_scale * (500.0 + 400.0 * i)
        dist = (
            SizeDistribution("gauss", {"width": 0.15 * radius})
            if size_dist == "gauss"
            else SizeDistribution()
        )
        populations.append(
            Population(
                radius=radius,
                beta=[0.15, 0.4, 2.5, 5.0, 0.8][i % 5],
                volume_fraction=0.02,
                size_dist=dist,
                alpha_dist=AngularDistribution(par1=rng.uniform(0, 90), par2=rng.uniform(2, 20)),
                omega_dist=AngularDistribution(par1=rng.uniform(0, 360), par2=rng.uniform(0, 6)),
            )
        )
    directions = [
        Direction(alpha_q=a, omega_q=o)
        for a, o in zip(np.linspace(0, 90, n_dir), np.linspace(0, 330, n_dir), strict=True)
    ]
    return AnisaModel(directions, populations, CalcSettings(**settings))


def _q():
    import numpy as np

    return np.geomspace(1e-4, 0.1, Q_POINTS)


def _cold(model) -> float:
    from anisa.core.engine import Engine

    q = _q()
    t0 = time.perf_counter()
    Engine().evaluate(model, [q] * len(model.directions))
    return time.perf_counter() - t0


def _fit_problem():
    """The ``prolate_oblate`` test system with noisy data and its perturbed start."""
    import numpy as np

    from anisa import demo, testsets

    system = testsets.make_system("prolate_oblate")
    q = np.geomspace(system.q_min, system.q_max, 120)
    data = demo.synthesize(system.model, q, relative_noise=0.02, seed=0)
    return demo.perturb_model(data, seed=1, paths=system.fit_paths)


def _scenario_import() -> dict:
    import anisa.core.engine  # noqa: F401
    import anisa.core.fitting  # noqa: F401

    return {}


def _scenario_calc_1x1() -> dict:
    return {"seconds": _cold(engine_model(1, 1, "none", 1.0))}


def _scenario_calc_6x3() -> dict:
    from anisa.core.engine import Engine

    model = engine_model(6, 3, "gauss", 0.4)
    engine = Engine()
    q = [_q()] * len(model.directions)
    t0 = time.perf_counter()
    engine.evaluate(model, q)
    cold = time.perf_counter() - t0
    model.populations[0].volume_fraction *= 1.1
    t0 = time.perf_counter()
    engine.evaluate(model, q)
    return {"seconds": cold, "cached_seconds": time.perf_counter() - t0}


def _scenario_calc_15x5() -> dict:
    return {"seconds": _cold(engine_model(15, 5, "gauss", 0.4))}


def _scenario_calc_15x5_1thread() -> dict:
    return {"seconds": _cold(engine_model(15, 5, "gauss", 0.4, n_threads=1))}


def _scenario_calc_large() -> dict:
    return {"seconds": _cold(engine_model(15, 5, "gauss", 1.0))}


def _scenario_calc_large_1thread() -> dict:
    return {"seconds": _cold(engine_model(15, 5, "gauss", 1.0, n_threads=1))}


def _scenario_calc_4a() -> dict:
    from anisa import testsets

    model = testsets.make_system("prolate_oblate").model
    model.settings.formula = "4a"
    model.settings.wavelength = 1.5
    for population in model.populations:
        population.delta_rho *= 5.0
    return {"seconds": _cold(model)}


def _scenario_fit() -> dict:
    from anisa.core.fitting import fit

    model = _fit_problem()
    t0 = time.perf_counter()
    result = fit(model)
    return {
        "seconds": time.perf_counter() - t0,
        "evaluations": result.n_evaluations,
        "parameters": result.n_parameters,
        "reduced_chi_squared": result.reduced_chi_squared,
    }


def _scenario_monte_carlo() -> dict:
    from anisa.core.fitting import fit, monte_carlo

    model = _fit_problem()
    result = fit(model)
    runs = 10
    workers = min(os.cpu_count() or 1, runs)
    t0 = time.perf_counter()
    mc = monte_carlo(model, result, runs, seed=0, workers=workers)
    return {
        "seconds": time.perf_counter() - t0,
        "runs": runs,
        "workers": workers,
        "failed": mc.n_failed,
    }


#: name -> (function, slow?). ``--quick`` skips the slow ones.
SCENARIOS = {
    "import": (_scenario_import, False),
    "calc_1x1": (_scenario_calc_1x1, False),
    "calc_6x3": (_scenario_calc_6x3, False),
    "calc_15x5": (_scenario_calc_15x5, False),
    "calc_15x5_1thread": (_scenario_calc_15x5_1thread, False),
    "calc_large": (_scenario_calc_large, True),
    "calc_large_1thread": (_scenario_calc_large_1thread, True),
    "calc_4a": (_scenario_calc_4a, False),
    "fit": (_scenario_fit, False),
    "monte_carlo": (_scenario_monte_carlo, True),
}


def run_scenario(name: str) -> dict:
    """Run one scenario in this process; returns its numbers plus ``peak_mb``."""
    function, _ = SCENARIOS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # resolution-cap warnings are expected in calc_large
        out = function()
    out["peak_mb"] = peak_memory_mb()
    return out


def _run_in_child(name: str, timeout: float) -> dict:
    """Run one scenario in a fresh interpreter, so nothing is cached or already in memory."""
    t0 = time.perf_counter()
    try:
        done = subprocess.run(
            [sys.executable, "-m", "anisa.benchmark", "--child", name],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout:.0f} s"}
    wall = time.perf_counter() - t0
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        return {"error": tail[0]}
    out = json.loads(done.stdout.strip().splitlines()[-1])
    out["process_seconds"] = wall
    return out


def run_all(quick: bool = False, timeout: float = 1800.0, echo=print) -> dict:
    """Every scenario, each in its own process. Returns ``name -> numbers``."""
    results = {}
    for name, (_, slow) in SCENARIOS.items():
        if quick and slow:
            continue
        echo(f"  {name:<20} ...", end="", flush=True)
        results[name] = out = _run_in_child(name, timeout)
        if "error" in out:
            echo(f" FAILED: {out['error']}")
        elif "seconds" in out:
            echo(f" {_fmt_time(out['seconds'])}, peak {out['peak_mb']:.0f} MB")
        else:
            echo(f" peak {out['peak_mb']:.0f} MB")
    return results


# -- the machine -------------------------------------------------------------------------------


def _run(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu_name() -> str:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            return platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _cores() -> str:
    """Physical cores (performance + efficiency where the OS says) and logical CPUs."""
    logical = os.cpu_count() or 0
    if sys.platform == "darwin":
        perf = _run(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
        eff = _run(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
        if perf and eff:
            return f"{perf}P + {eff}E ({logical} logical)"
        physical = _run(["sysctl", "-n", "hw.physicalcpu"])
        return f"{physical} ({logical} logical)" if physical else str(logical)
    if sys.platform.startswith("linux"):
        try:
            pairs = set()
            core = package = ""
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("physical id"):
                    package = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                    pairs.add((package, core))
            if pairs:
                return f"{len(pairs)} ({logical} logical)"
        except OSError:
            pass
    if sys.platform == "win32":
        out = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum",
            ]
        )
        if out.isdigit():
            return f"{out} ({logical} logical)"
    return f"{logical} logical"


def _ram_gb() -> float:
    try:
        if sys.platform == "darwin":
            return int(_run(["sysctl", "-n", "hw.memsize"])) / 2**30
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = Status()
            status.dwLength = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 2**30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 2**20
    except (OSError, ValueError, AttributeError):
        pass
    return float("nan")


def _blas() -> str:
    try:
        import numpy as np

        config = np.show_config(mode="dicts")
        blas = config["Build Dependencies"]["blas"]
        return f"{blas.get('name', '?')} {blas.get('version', '')}".strip()
    except Exception:
        return "?"


def _os_name() -> str:
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}"
    if sys.platform == "win32":
        return f"Windows {platform.release()} ({platform.version()})"
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}"


def machine_info(label: str = "") -> dict:
    """What the results depend on: CPU, cores, memory, OS and the numerical stack."""
    import numpy as np
    import scipy

    import anisa

    return {
        "label": label,
        "cpu": _cpu_name(),
        "cores": _cores(),
        "ram_gb": round(_ram_gb(), 1),
        "os": _os_name(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blas": _blas(),
        "anisa": anisa.__version__,
        "date": date.today().isoformat(),
    }


# -- reporting ---------------------------------------------------------------------------------


def _fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 1e-3:
        return f"{seconds * 1e3:.2f} ms"
    if seconds < 1.0:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds:.3g} s"


def _cell(results: dict, name: str, key: str = "seconds") -> str:
    out = results.get(name)
    if out is None:
        return "—"
    if "error" in out:
        return "failed"
    value = out.get(key)
    return _fmt_time(value) if value is not None else "—"


def _peak(results: dict) -> str:
    peaks = [out["peak_mb"] for out in results.values() if "peak_mb" in out]
    return f"{max(peaks):.0f}" if peaks else "—"


MACHINE_HEADER = (
    "| # | Label | CPU | Cores | RAM (GB) | OS | Python / NumPy / SciPy / BLAS | Anisa | Date |\n"
    "|---|---|---|---|---|---|---|---|---|"
)
RESULTS_HEADER = (
    "| # | Import (MB) | 1×1 | 6×3 | 6×3 cached | 15×5 | 15×5, 1 thread | Large | "
    "Large, 1 thread | Large peak (MB) | 4a | Fit (evals) | Monte Carlo 10 | Peak (MB) |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)
MACHINES_END = "<!-- machines-end -->"
RESULTS_END = "<!-- results-end -->"


def table_rows(number: int, machine: dict, results: dict) -> tuple[str, str]:
    """The two Markdown rows of one machine: its description and its numbers."""
    stack = f"{machine['python']} / {machine['numpy']} / {machine['scipy']} / {machine['blas']}"
    machine_row = (
        f"| {number} | {machine['label'] or '—'} | {machine['cpu']} | {machine['cores']} | "
        f"{machine['ram_gb']:g} | {machine['os']} | {stack} | {machine['anisa']} | "
        f"{machine['date']} |"
    )
    fit = results.get("fit", {})
    fit_cell = _cell(results, "fit")
    if "evaluations" in fit:
        fit_cell += f" ({fit['evaluations']})"
    mc = results.get("monte_carlo", {})
    mc_cell = _cell(results, "monte_carlo")
    if "workers" in mc:
        mc_cell += f" ({mc['workers']} proc.)"
    imported = results.get("import", {})
    large = results.get("calc_large", {})
    import_mb = f"{imported['peak_mb']:.0f}" if "peak_mb" in imported else "—"
    large_mb = f"{large['peak_mb']:.0f}" if "peak_mb" in large else "—"
    cells = [
        str(number),
        import_mb,
        _cell(results, "calc_1x1"),
        _cell(results, "calc_6x3"),
        _cell(results, "calc_6x3", "cached_seconds"),
        _cell(results, "calc_15x5"),
        _cell(results, "calc_15x5_1thread"),
        _cell(results, "calc_large"),
        _cell(results, "calc_large_1thread"),
        large_mb,
        _cell(results, "calc_4a"),
        fit_cell,
        mc_cell,
        _peak(results),
    ]
    results_row = "| " + " | ".join(cells) + " |"
    return machine_row, results_row


def append_to_table(path: Path, machine: dict, results: dict) -> int:
    """Add this machine to the results file (created from a template if missing); returns its
    number."""
    if not path.is_file():
        path.write_text(
            "# Anisa performance\n\n## Machines\n\n"
            f"{MACHINE_HEADER}\n{MACHINES_END}\n\n## Results\n\n{RESULTS_HEADER}\n{RESULTS_END}\n",
            encoding="utf-8",
        )
    text = path.read_text(encoding="utf-8")
    if MACHINES_END not in text or RESULTS_END not in text:
        raise ValueError(f"{path} has no {MACHINES_END} / {RESULTS_END} markers")
    before = text.split(MACHINES_END, 1)[0]
    number = 1 + sum(
        1
        for line in before.splitlines()
        if line.startswith("| ") and line.split("|")[1].strip().isdigit()
    )
    machine_row, results_row = table_rows(number, machine, results)
    text = text.replace(MACHINES_END, f"{machine_row}\n{MACHINES_END}", 1)
    text = text.replace(RESULTS_END, f"{results_row}\n{RESULTS_END}", 1)
    path.write_text(text, encoding="utf-8")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m anisa.benchmark",
        description="Time Anisa on this computer (each scenario in a fresh process).",
    )
    parser.add_argument("--label", default="", help="short name of this machine for the table")
    parser.add_argument("--append", type=Path, help="add the results to this Markdown file")
    parser.add_argument("--json", type=Path, help="save the raw numbers as JSON")
    parser.add_argument("--quick", action="store_true", help="skip the slow scenarios")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per scenario")
    parser.add_argument("--child", help=argparse.SUPPRESS)  # internal: run one scenario
    args = parser.parse_args(argv)

    if args.child:
        print(json.dumps(run_scenario(args.child)))
        return 0

    machine = machine_info(args.label)
    print(
        f"Anisa {machine['anisa']} on {machine['cpu']}, {machine['cores']}, "
        f"{machine['ram_gb']:g} GB, {machine['os']}"
    )
    print(
        f"Python {machine['python']}, NumPy {machine['numpy']} ({machine['blas']}), "
        f"SciPy {machine['scipy']}\n"
    )
    results = run_all(quick=args.quick, timeout=args.timeout)
    machine_row, results_row = table_rows(0, machine, results)
    print(f"\n{MACHINE_HEADER}\n{machine_row}\n\n{RESULTS_HEADER}\n{results_row}")
    if args.json is not None:
        args.json.write_text(
            json.dumps({"machine": machine, "results": results}, indent=1), encoding="utf-8"
        )
        print(f"\nraw numbers: {args.json}")
    if args.append is not None:
        number = append_to_table(args.append, machine, results)
        print(f"\nadded as machine {number} to {args.append}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
