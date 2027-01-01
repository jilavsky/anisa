# Files: projects, data and results — what is stored where, and how to move things

Anisa keeps three kinds of files, and the distinction matters when you save, share or move a
session:

| File | Written by | Contains | Data arrays? |
|---|---|---|---|
| `NAME.anisa.json` — **project** | `save_project`, the GUI's *Save project*, `anisa fit/calc` input | settings, directions (angles, Q range, background, fit flags), populations, scans, and a *reference* to each direction's data file | **No** |
| `NAME_dirNN.h5` / `.dat` — **data** | the instrument, or `anisa testdata` / `python -m anisa.demo` | the measured Q, I, Idev of one direction | Yes, one direction each |
| `NAME.anisa.h5` — **results** | `save_results`, `anisa fit`, `anisa calc --results` | data **and** model curves, fitted parameters ± σ, derived quantities, fit quality, the whole model config | **Yes, everything** |

The project is the working file: small, human-readable, meant to be edited and re-fit. The
results file is the record: one self-contained file you can archive, email, or hand to another
program. The measured data have a single home — the data file — so a project never duplicates
them.

## 1. The project file (`*.anisa.json`)

Layout: `{"_anisa_project": {format, schema_version, saved_by, saved_at}, "model": …}`, where
`model` is the model exactly as {meth}`AnisaModel.to_dict() <anisa.core.model.AnisaModel.to_dict>` writes it (see
[parameters.md](parameters.md) for the keys).

Each direction carries a `source` block that points at its data:

```json
"source": {
  "path": "prolate_dir01.h5",               // relative to the project file when possible
  "internal_path": "entry/dir01/sasdata",   // which curve inside an HDF5 file
  "variant": "default",                     // default | slit-smeared | text | simple-hdf5
  "fingerprint": "1450295640c0796f…",       // SHA-256 of the file *content*
  "q_unit": "1/A",                          // Q unit of a text file
  "error_fraction": 0.05                    // assumed relative uncertainty when the file has none
}
```

- `internal_path` and `variant` matter because one HDF5 file can hold several curves; a file
  without an uncertainty column gets `error_fraction × I`.
- The angles (`alpha_q`, `omega_q`), Q range and background live in the **project**, not in the
  data files — the data files do not know the sample orientation.
- On save, `save_project` also writes `path_absolute` (the absolute path) next to the relative
  one, as a fallback. On load, `_resolve_sources` tries `project folder / path` first and only
  falls back to `path_absolute` when that file is missing.

### What happens when you move things

| Scenario | Result |
|---|---|
| Move or copy the **whole folder** (project + its data files) | **Works.** The relative name is re-resolved against the new project folder. This is the intended way to share a session. |
| Move **only the `.anisa.json`**, data stay where they were | Works on the same machine (via `path_absolute`); on another computer the fallback path does not exist, so the direction opens empty with a `data file not found` warning. |
| Move a data file elsewhere, project untouched | Works only while the old absolute fallback still exists on that machine. |
| **Rename** data files | **Breaks.** Nothing is looked up by fingerprint; the fingerprint is a consistency check, not a search key. Re-point the direction (GUI: add the file again) or re-save. |
| Move the project to a new folder and **re-save it there** | The relative paths are re-derived from the file's new home, so the project becomes portable again. |

A caveat worth knowing: because loading resolves `source.path` to an absolute path in memory,
saving a project into a *new* folder while its data still live in the *old* one produces a
relative path that climbs out of the project directory, e.g.
`../../../../../../Users/you/data/prolate_dir01.h5`. That file is valid on that machine but is
not portable. The remedy is behavioural: **re-save the project after you move it**.

A direction whose data were set directly — synthetic data from `demo.synthesize`, or a model
opened from a results file whose data had no source file — has nothing to reference. `save_project`
warns and those arrays are **not saved**; save a results file to keep them.

### Fingerprint

The fingerprint is a SHA-256 of the file **content** (not path + size + mtime, which changes on
copy), so a moved or copied file still matches, and an edited one is detected: the direction
loads with a `changed since the project was saved` warning. A missing file warns and the project
still opens, with that direction empty; the `source` record is kept so a later reload can find it
once the file is back.

### Versioning

Older and newer project files load: missing fields get defaults, and a file written by a newer
Anisa warns that unknown settings are ignored. Files are written atomically (temp file + rename)
with the user's umask permissions.

## 2. The results file (`*.anisa.h5`)

A self-contained HDF5 file with one NXcanSAS entry per direction. An NXcanSAS reader that
looks into subentries (pyIrena does) opens each direction's data; Anisa itself restores the
whole session from it with `load_results`. The file is not meant for generic SAS analysis
packages as a whole: the top-level `/entry` is a plain NeXus container with no data of its own,
so it deliberately carries no `canSAS_class` and no `definition` (file format 3, Anisa 0.1.0).

```
/                              attrs: creator, anisa_version, format=anisa_results,
                               schema_version, file_name, file_time, default=entry
/entry                         NXentry, a plain container (default=dir01)
    dir01 … dirNN              NXsubentry / SASentry, definition=NXcanSAS, one per direction
        title, default=sasdata
        source_path            absolute path of the original data file (provenance only)
        source_internal_path   curve inside it
        source_sha256          its content fingerprint
        sasdata                NXdata: Q (1/Å), I (1/cm), Idev; I carries uncertainties="Idev"
        anisa_results          NXprocess: Q, I_model, I_populations (per population),
                               background, fit_mask, residuals ((I−model)/dI), fit_quality;
                               attrs alpha_q_deg, omega_q_deg, label, population_names
/anisa                         NXentry: the shared results
    params/<popNN_radius, dirNN_background, …>   value; attrs label, units, fit,
                                                 limit_low, limit_high
    params_std/<same names>    standard error (NaN when not fitted)
    derived/                   surface_area, number_density, mean_volume per population,
                               total_surface_area
    orientation/popNN/         alpha_deg, p_alpha, omega_deg, b_omega (for plotting)
    fit/                       chi_squared, reduced_chi_squared, n_points, n_evaluations,
                               elapsed_seconds; attrs success, message, monte_carlo_runs
        covariance             N × N covariance of the fitted parameters, (JᵀJ)⁻¹ scaled by
                               the reduced χ²
        covariance_parameters  the N parameter names (as in params/) of its rows and columns
    attr _pyirena_config       the complete model as JSON (pyIrena setup envelope, tool "anisa")
```

Units are fixed and documented in the file: Q 1/Å, I 1/cm, radius Å, Δρ cm⁻², angles degrees.

**Versions.** `schema_version` 3 (Anisa 0.1.0) dropped `canSAS_class` and `definition` from
`/entry` and added the covariance; earlier files (0.0.1b1–b4, where `/entry` still claimed to
be a SAS entry) open unchanged. `read_summary` / `anisa_read_results` return the covariance and
the correlation matrix, or empty values for files without them.

**Portability.** The arrays are in the file, so the original data files are **not needed** to
load it; `source_path`/`source_sha256` are records, not dependencies. Group and dataset names
are frozen once released, and readers supply defaults for anything absent.

**When to use which.** Save a project for everyday work. Save results when you want one file
that carries everything — after a fit, to archive, or to give another program the data and the
model curves together. `anisa fit FILE` writes `NAME.anisa.h5` automatically; `anisa calc
FILE --results out.anisa.h5` does the same without fitting.

## 3. GUI state

Recent projects and last-used folders are per-user, stored as absolute paths in
`~/.anisa/state.json` (`$ANISA_STATE_DIR` overrides the folder). They do not travel with a
project and never stop the GUI when missing.