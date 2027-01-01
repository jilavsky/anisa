# Anisa

Small-angle scattering (SAXS / USAXS / SANS) modelling of **anisotropic particle populations**.

Anisa fits populations of spheroids with orientation distributions to several 1D cuts I(Q),
each measured along a different direction of Q in the sample frame. It is the Python successor
of the Igor Pro AnisoSAS macros (theory: A. J. Allen, NIST 2001). Compared with the Igor
version it is faster, uses multiple cores, and has no fixed limit on the number of directions
or populations.

> **Status: 0.x, in use on real measurements.** The engine, data input, fitting, GUI, results
> files, command line, MCP server and Bernardyn export are complete and tested against
> independent references (analytic limits, brute-force sums, quadrature) and synthetic data with
> known answers. Project and results files stay readable by every later version; the Python API
> may still change before 1.0. Anisa models desmeared (pinhole-like) 1D cuts; slit-smeared data
> and 2D detector images are research items. See
> [PLAN.md](https://github.com/jilavsky/anisa/blob/main/PLAN.md) for the plan and progress.

**Documentation:** <https://jilavsky-docs.readthedocs.io/projects/anisa/> (installation,
quickstart, every control, the model, scripting, parameters and files).

## Quick install (from PyPI)

<!-- docs-install-start -->

> **You need Python 3.11, 3.12 or 3.13 (3.12 recommended). Newer versions (3.14, 3.15, ...)
> do not work yet**, because some of the libraries Anisa depends on are not available for them.
> If your Python is newer, install 3.12 from [python.org/downloads](https://www.python.org/downloads/)
> (older releases are listed there too) alongside it; do not remove the newer one.

Check which Python you have:

```bash
python --version        # macOS / Linux: try python3 --version.  Windows: try py --version
```

Then, in a terminal (Windows: *Command Prompt* or *PowerShell*), create a private environment for
Anisa, install it with the GUI, and start it:

**Windows**
```bat
py -3.12 -m venv anisa-env
anisa-env\Scripts\activate
python -m pip install --upgrade pip
pip install "anisa[gui]"
anisa-gui
```

**macOS / Linux**
```bash
python3.12 -m venv anisa-env
source anisa-env/bin/activate
python -m pip install --upgrade pip
pip install "anisa[gui]"
anisa-gui
```

(Use `3.11` or `3.13` in place of `3.12` if that is what you have installed.) The first
line creates the environment, the second switches into it (your prompt then starts with
`(anisa-env)`), the last starts the program. **Next time, only repeat the activate line and
`anisa-gui`.** To update later: `pip install --upgrade "anisa[gui]"`.

**Try it without your own data:** in the program choose *File → Create test system*, pick any
system, and press **Fit**. It writes synthetic data with known parameters and shows the fit
recovering them.

What the install options give you:

| Command | Installs |
|---|---|
| `pip install anisa` | calculation, command line `anisa`, no window (no Qt) |
| `pip install "anisa[gui]"` | the above plus the graphical program `anisa-gui` |
| `pip install "anisa[mcp]"` | calculation and command line plus the `anisa-mcp` server for AI agents (no window; combine as `"anisa[gui,mcp]"`) |

Problems? `pip install` says *No matching distribution* or *requires a different Python*: your
Python is too new or too old (see the box above). `anisa-gui` is not found: the environment is
not activated. Already using pyIrena or Bernardyn? Install Anisa into the same environment
(`pip install "anisa[gui]"`); it does not change their Qt version.

### Alternative: conda, from the GitHub source

Download or clone [github.com/jilavsky/anisa](https://github.com/jilavsky/anisa), then in that
folder:

```bash
conda env create -f environment.yml     # creates the "anisa" environment
conda activate anisa
anisa-gui
```

For developers: `pip install -e ".[gui,dev]"` in a checkout. The GUI uses PySide6 (never PyQt6).
The repository also has ready-made synthetic data in [testdata/](https://github.com/jilavsky/anisa/tree/main/testdata).

Anisa is part of the pyIrena family:
- **[pyIrena](https://github.com/jilavsky/pyirena)** — data input (NXcanSAS HDF5 and ASCII) and
  shared GUI pieces.
- **[Bernardyn](https://github.com/jilavsky/Bernardyn)** — publication plots.
- **Aida** — agent workbench, which will use the Anisa MCP server.

All of them install into the same Python environment.

<!-- docs-install-end -->

## Using the GUI

```bash
anisa-gui                      # or: python -m anisa.gui (after activating the environment)
```

1. *File → Create test system* writes a synthetic data set with known parameters (prolate,
   oblate, both with different alignment, interference, spheres, 12 directions; `TRUTH.txt`
   lists the answer) and opens it with perturbed starting values; press **Fit** to see it
   recover them. *Create demo data…* does the same for the three-population coating example. (Or *Add data…* /
   drag files onto the directions table to load your own: NXcanSAS HDF5 or text.)
2. Give each direction its angles α_Q (from the sample normal) and ω_Q (azimuth) in the table.
3. Set the particle parameters of each population, tick **Fit?** for those to vary, and press
   **Fit** (press *Graph Model* to see the model first; tick *Update automatically* to
   recalculate after every edit). The errors appear next to the fitted values; *Calc.
   Uncertainty (MC)* refits re-drawn data for a Monte-Carlo estimate; *Revert back* returns to
   the values before the fit. The buttons, plots and exports work as in pyIrena.
4. The **Anisotropy** tab shows the model as a function of the direction of Q (polar plots, or
   I(angle)) with your measured cuts on top, which is the quickest check that the orientation
   distributions make sense.

After a fit, *Store in File* (or *File → Store results in file (HDF5)…*) writes one `NAME.anisa.h5` with the data, model
curves, parameters and errors of all directions (an NXcanSAS entry per direction, so pyIrena
opens each); *Load Setup from File…* reads it back.

## Command line

<!-- docs-cli-start -->

```bash
anisa testdata folder --system prolate_oblate        # synthetic data with known truth
anisa info    folder/prolate_oblate/prolate_oblate_start.anisa.json
anisa fit     folder/prolate_oblate/prolate_oblate_start.anisa.json --mc 20 --text
anisa calc    project.anisa.json --results out.anisa.h5
anisa export-bernardyn project.anisa.json plot     # needs Bernardyn installed
anisa anisotropy project.anisa.json --sweep alpha --fixed 0 --q 0.01 0.05 --csv scan.csv
```

The project file is the one the GUI saves; every command prints JSON (`anisa.api` has the same
functions for Python).

<!-- docs-cli-end -->

## MCP server (agents)

<!-- docs-mcp-start -->

```bash
pip install "anisa[mcp]"
ANISA_DATA_ROOT=/path/to/data anisa-mcp          # stdio server
aida mcp server add anisa --command anisa-mcp    # register with Aida
```

Tools (`anisa_` prefix): `list_files`, `describe`, `calculate`, `fit`, `anisotropy`,
`read_results`, `export_bernardyn`, `list_test_systems`, `write_test_system`. They are the
`anisa.api` functions; file access is confined to `ANISA_DATA_ROOT` (default: the working
directory), including the data files a project refers to. `calculate`, `fit` and `anisotropy`
return `warnings`: the resolution caps that bound, where the result is less accurate.

<!-- docs-mcp-end -->

## Example

<!-- docs-example-start -->

```python
import numpy as np
from anisa.core import AnisaModel, Direction, Population, Engine
from anisa.core.orientation import AngularDistribution

# oblate disks (beta = 0.2) with their axes along the sample z axis
pop = Population(radius=800.0, beta=0.2, volume_fraction=0.03, delta_rho=2e11,
                 alpha_dist=AngularDistribution(par1=0.0, par2=12.0))
model = AnisaModel([Direction(alpha_q=0.0), Direction(alpha_q=90.0)], [pop])

q = np.geomspace(1e-4, 0.1, 200)
result = Engine().evaluate(model, [q, q])
along_z, across_z = (d.intensity for d in result.directions)   # I(Q) in 1/cm
```

Any number of directions and populations is allowed. Parameters and their Igor names:
[Parameters](https://jilavsky-docs.readthedocs.io/projects/anisa/en/latest/reference/parameters.html).
What each saved file contains, and how to move a project or share it with its data:
[Saved files](https://jilavsky-docs.readthedocs.io/projects/anisa/en/latest/reference/files.html).

Synthetic multi-direction data with known parameters, for trying things out:

```bash
python -m anisa.demo demo_data            # NXcanSAS files + demo.anisa.json (the truth)
```

```python
from anisa.core import fit
from anisa.io.project import load_project

model = load_project("demo_data/demo_start.anisa.json")   # perturbed start, fit flags set
result = fit(model)                                        # model now holds the best parameters
for p in result.parameters:
    print(p.parameter.label, p.value, "+-", p.std)
```

<!-- docs-example-end -->

## Units

- Q in Å⁻¹.
- Intensity in cm⁻¹ (absolute).
- Radii in Å.
- Scattering contrast Δρ in cm⁻² (Δρ, not Δρ²).
- Angles in degrees.

## License

MIT — see [LICENSE](https://github.com/jilavsky/anisa/blob/main/LICENSE).
