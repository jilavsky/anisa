"""Buttons are coloured by function through one table, as in pyIrena — keep it that way.

The look comes from ``anisa.gui.theme`` (pyIrena's palette and baseline stylesheet, plus the
vendored ``raised_buttons``). A per-widget stylesheet with a button ``background`` brings the
flat rectangle back, and a typo in a role silently draws a neutral button.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import anisa

GUI_DIR = Path(anisa.__file__).resolve().parent / "gui"
_DEFINERS = {"theme.py", "raised_buttons.py"}

#: A button selector followed, within the same rule, by a background.
_BUTTON_BG = re.compile(
    r"Q(?:Push|Tool)Button[^{}\"']*\{[^}]*?(?<![-\w])background(?:-color)?\s*:", re.S
)
#: set_button_role(<widget>, "<role>"
_ROLE_CALL = re.compile(r"set_button_role\(\s*[^,()]+,\s*['\"]([^'\"]+)['\"]")


def _gui_sources():
    for path in sorted(GUI_DIR.rglob("*.py")):
        if path.name not in _DEFINERS:
            yield path.relative_to(GUI_DIR).as_posix(), path.read_text(encoding="utf-8")


def test_no_inline_button_background():
    offenders = [
        f"{rel}:{text.count(chr(10), 0, m.start()) + 1}"
        for rel, text in _gui_sources()
        for m in _BUTTON_BG.finditer(text)
    ]
    assert not offenders, f"use set_button_role instead of a button background: {offenders}"


def test_no_direct_set_role():
    """Panels go through theme.set_button_role, which rejects unknown roles."""
    offenders = [rel for rel, text in _gui_sources() if "raised_buttons" in text]
    assert not offenders, offenders


def test_every_role_used_exists():
    # PySide6 first: without Qt, pyIrena's _qt shim raises a plain ImportError, which
    # importorskip (pytest >= 9) does not treat as a skip.
    pytest.importorskip("PySide6")
    pytest.importorskip("pyirena.gui.theme")
    from anisa.gui.theme import BUTTON_ROLES

    used = {m.group(1) for _, text in _gui_sources() for m in _ROLE_CALL.finditer(text)}
    assert used, "no set_button_role calls found: the pattern is out of date"
    assert used <= set(BUTTON_ROLES), sorted(used - set(BUTTON_ROLES))


def test_vendored_copy_has_no_qt_import():
    text = (GUI_DIR / "raised_buttons.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+(PySide6|PyQt|anisa\.gui\._qt)", text, re.M)


def test_vendored_copy_matches_pyirena_of_same_version():
    """Drift check: same ``__version__`` as the installed pyIrena's copy means same bytes."""
    try:
        from pyirena.gui import raised_buttons as upstream
    except ImportError:
        pytest.skip("installed pyIrena predates raised_buttons")
    from anisa.gui import raised_buttons as ours

    if upstream.__version__ != ours.__version__:
        pytest.skip(f"pyIrena has v{upstream.__version__}, Anisa v{ours.__version__}")

    # Line endings are normalised: a CRLF checkout (git on Windows without .gitattributes, or
    # a clone with its own core.autocrlf) is not drift.
    def content(path: str) -> bytes:
        return Path(path).read_bytes().replace(b"\r\n", b"\n")

    assert content(upstream.__file__) == content(ours.__file__), (
        "edit pyIrena's copy and run pyirena/scripts/sync_raised_buttons.py --write"
    )


def test_apply_theme_installs_raised_buttons(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.delenv("PYIRENA_NATIVE_THEME", raising=False)
    from anisa.gui._qt import QApplication, QPushButton
    from anisa.gui.theme import apply_theme, button_role, set_button_role

    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    apply_theme(app)  # idempotent
    sheet = app.styleSheet()
    assert sheet.count("/* raised_buttons */") == 1
    assert 'QPushButton[btnRole="primary"]' in sheet

    button = QPushButton("Fit")
    set_button_role(button, "primary", size="large")
    assert button_role(button) == ("primary", "large")
    with pytest.raises(KeyError):
        set_button_role(button, "primay")
