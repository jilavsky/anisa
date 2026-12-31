"""Test configuration: Qt runs offscreen, and nothing touches the user's home folder.

``ANISA_STATE_DIR`` (Anisa's state, window layout and logs) and ``PYIRENA_STATE_DIR`` (pyIrena
helpers the GUI reuses, e.g. the graph-export folder) point at a throwaway folder for the whole
session, as in pyIrena's and Bernardyn's ``conftest.py``: a test that forgets to set them
cannot rewrite the developer's real settings. Tests that need their own folder still set the
variable themselves (monkeypatch).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Must be set before anything imports PySide6.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ISOLATED = ("ANISA_STATE_DIR", "PYIRENA_STATE_DIR")


@pytest.fixture(scope="session", autouse=True)
def isolated_user_folders():
    """Redirect every per-user Anisa and pyIrena file into a temporary folder."""
    previous = {name: os.environ.get(name) for name in _ISOLATED}
    with tempfile.TemporaryDirectory(prefix="anisa-test-home-") as tmp:
        for name in _ISOLATED:
            folder = Path(tmp) / name.lower()
            folder.mkdir()
            os.environ[name] = str(folder)
        try:
            yield Path(tmp)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for the whole session (skips without PySide6)."""
    pytest.importorskip("PySide6")
    from anisa.gui._qt import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()
