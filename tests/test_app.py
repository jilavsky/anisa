"""The GUI entry point's log file and exception hooks (as Bernardyn's)."""

from __future__ import annotations

import logging
import sys
import threading

import pytest

pytest.importorskip("PySide6")

from anisa.gui import app  # noqa: E402


@pytest.fixture
def clean_root_logger():
    root = logging.getLogger()
    before = list(root.handlers)
    level = root.level
    yield root
    for handler in root.handlers:
        if handler not in before:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)
    logging.captureWarnings(False)


def test_log_file_is_created_once_and_receives_messages(tmp_path, clean_root_logger):
    path = app.configure_logging("INFO", tmp_path)
    again = app.configure_logging("INFO", tmp_path)
    assert path == again == tmp_path / app.LOG_FILE_NAME
    files = [h for h in clean_root_logger.handlers if getattr(h, "baseFilename", None)]
    assert len([h for h in files if h.baseFilename == str(path)]) == 1
    logging.getLogger("anisa.test").warning("written to the file")
    for handler in files:
        handler.flush()
    assert "written to the file" in path.read_text(encoding="utf-8")


def test_log_folder_defaults_to_the_anisa_state_folder(tmp_path, monkeypatch, clean_root_logger):
    monkeypatch.setenv("ANISA_STATE_DIR", str(tmp_path))
    assert app.configure_logging() == tmp_path / app.LOG_FOLDER_NAME / app.LOG_FILE_NAME


def test_worker_thread_exceptions_are_logged(tmp_path, clean_root_logger, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    path = app.configure_logging("INFO", tmp_path)
    app.install_exception_hooks(path)

    def fail():
        raise RuntimeError("lost in a worker")

    worker = threading.Thread(target=fail)
    worker.start()
    worker.join()
    for handler in clean_root_logger.handlers:
        handler.flush()
    assert "lost in a worker" in path.read_text(encoding="utf-8")
