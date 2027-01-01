"""Per-package part of the documentation screenshot machinery.

Copied from jilavsky-docs/templates/package-docs; **this is the only file in
scripts/doc_shots/ that differs between packages** (like the PER-PACKAGE
block of docs/conf.py). The example values are pyIrena's.

``isolate_settings`` runs before anything imports Qt or the package, and
again before every shot, so each shot starts from the coded defaults and
nothing is written to the user's real settings.
"""

from __future__ import annotations

import os
from pathlib import Path

from ._common import REPO

#: Default folder for Context.dataset(): tracked input files for the shots (the synthetic test
#: systems with known truth, anisa.testsets).
DATA_ROOT: Path = REPO / "testdata"

#: Callout circles: an orange that reads on white and on plots.
CALLOUT_FILL = "#c2410c"
CALLOUT_RADIUS = 12


def isolate_settings(scratch: Path) -> None:
    """Point every settings/state location of Anisa into *scratch*.

    Anisa keeps its state (recent projects, folders, window layout, session choices) and its
    log in ``$ANISA_STATE_DIR`` (default ``~/.anisa``); the pyIrena helpers it embeds (graph
    export folder, ...) use ``$PYIRENA_STATE_DIR``. ``HOME`` too, for anything that falls back
    to it. Anisa uses no ``QSettings``.
    """
    os.environ["ANISA_STATE_DIR"] = str(scratch / "anisa-state")
    os.environ["PYIRENA_STATE_DIR"] = str(scratch / "pyirena-state")
    os.environ["HOME"] = os.environ["USERPROFILE"] = str(scratch / "home")
    (scratch / "home").mkdir(parents=True, exist_ok=True)


def make_app():
    """Create the offscreen QApplication as ``anisa-gui`` sets it up (pyIrena's theme)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.pop("PYIRENA_NATIVE_THEME", None)
    from anisa.gui._qt import QApplication
    from anisa.gui.theme import apply_theme

    from ._common import refuse_message_boxes

    app = QApplication.instance() or QApplication(["make_doc_screenshots"])
    app.setApplicationName("Anisa")
    app.setOrganizationName("anisa")
    apply_theme(app)
    refuse_message_boxes()
    return app


def open_fitted_window(ctx, size=(1480, 940), system: str = "prolate"):
    """The main window on a scratch copy of a test system, after a fit (shared by shots)."""
    from anisa.gui.main_window import MainWindow

    folder = Path(ctx.dataset(system))
    window = MainWindow()
    window._show_message = lambda *args, **kwargs: None
    window._confirm_discard = lambda: True
    ctx.show(window, size)
    window.open_project(folder / f"{system}_start.anisa.json")
    ctx.wait_until(lambda: window.last_stats is not None and window._calc_thread is None)
    window.start_fit()
    ctx.wait_until(
        lambda: window.last_fit is not None and not window._busy() and window._calc_thread is None,
        timeout=300,
    )
    return window
