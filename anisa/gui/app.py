"""Entry point of the Anisa GUI: ``anisa-gui [project.anisa.json]``.

Logging and the exception hooks follow Bernardyn (``bernardyn/app.py``): a rotating log file in
``~/.anisa/logs/anisa.log`` (in ``$ANISA_STATE_DIR`` when set) and a hook that logs every
uncaught exception and shows it. ``anisa-gui`` is a GUI script, so on Windows it has no console:
without these, a traceback from a slot or a worker thread went nowhere.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

__all__ = ["configure_logging", "install_exception_hooks", "main"]

#: Log folder inside :func:`anisa.gui.state.state_dir`, and the file in it.
LOG_FOLDER_NAME = "logs"
LOG_FILE_NAME = "anisa.log"
log = logging.getLogger("anisa")


def configure_logging(level: str = "INFO", directory: Path | None = None) -> Path | None:
    """Log to stderr (when there is one) and to a rotating file.

    Returns the log file path, or ``None`` when it cannot be created (read-only home).
    Idempotent: calling it again adds no second handler.
    """
    from anisa.gui.state import state_dir

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    if sys.stderr is not None and not any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in root.handlers
    ):
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(stream)
    folder = directory or state_dir() / LOG_FOLDER_NAME
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / LOG_FILE_NAME
        if not any(
            isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == path
            for handler in root.handlers
        ):
            handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            handler.setFormatter(formatter)
            root.addHandler(handler)
        logging.captureWarnings(True)  # accuracy and data warnings end up in the file too
        return path
    except OSError:
        log.warning("could not create the log file in %s", folder, exc_info=True)
        return None


def install_exception_hooks(log_path: Path | None) -> None:
    """Log every uncaught exception and show it, instead of losing it.

    PySide routes exceptions raised in slots through ``sys.excepthook``; without a hook they are
    printed to a console a Windows GUI process does not have. Worker-thread exceptions are
    logged only (no dialogs off the GUI thread).
    """
    showing = False

    def report(kind, value, traceback) -> None:
        nonlocal showing
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, traceback)
            return
        log.critical("Uncaught exception", exc_info=(kind, value, traceback))
        from anisa.gui._qt import QApplication

        app = QApplication.instance()
        if app is None or showing or threading.current_thread() is not threading.main_thread():
            return
        showing = True
        try:
            from anisa.gui._qt import QMessageBox

            details = f"\n\nDetails were written to {log_path}." if log_path else ""
            QMessageBox.critical(
                None,
                "Anisa error",
                f"An unexpected error occurred:\n\n{kind.__name__}: {value}{details}\n\n"
                "Your work has not been saved automatically; consider saving under a new name.",
            )
        finally:
            showing = False

    def report_thread(arguments: threading.ExceptHookArgs) -> None:
        log.critical(
            "Uncaught exception in thread %s",
            getattr(arguments.thread, "name", "?"),
            exc_info=(arguments.exc_type, arguments.exc_value, arguments.exc_traceback),
        )

    sys.excepthook = report
    threading.excepthook = report_thread


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="anisa-gui", description="Anisa: anisotropic SAS modelling."
    )
    parser.add_argument("project", nargs="?", help="project file (*.anisa.json) to open")
    args, qt_args = parser.parse_known_args(argv)
    import anisa

    # ANISA_LOG_LEVEL=DEBUG for more detail in the log file.
    log_path = configure_logging(os.environ.get("ANISA_LOG_LEVEL", "INFO"))
    install_exception_hooks(log_path)
    log.info("Anisa %s starting", anisa.__version__)

    from anisa.gui._qt import QApplication
    from anisa.gui.icon import set_app_icon
    from anisa.gui.main_window import MainWindow
    from anisa.gui.theme import apply_theme

    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("Anisa")
    app.setApplicationVersion(anisa.__version__)
    app.setOrganizationName("anisa")
    apply_theme(app)
    set_app_icon(app)  # Dock / taskbar / title-bar icon
    window = MainWindow(project=args.project)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
