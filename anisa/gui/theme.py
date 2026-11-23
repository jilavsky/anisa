"""
anisa.gui.theme — the pyIrena look for Anisa: one palette, raised buttons coloured by function.

Anisa runs in the same environment as pyIrena and embeds its widgets (``sas_plot``,
``file_drop``), so it uses pyIrena's theme rather than a parallel one:

* :func:`pyirena.gui.theme.apply_theme` installs the Fusion style, an explicit light
  :class:`QPalette` and the baseline stylesheet (combo boxes, check boxes, tabs, tables, …), so
  the GUI looks the same whatever the desktop's light/dark setting is.
  ``PYIRENA_NATIVE_THEME=1`` switches all of it off, as in pyIrena.
* :mod:`anisa.gui.raised_buttons` (a byte-identical vendored copy of pyIrena's; never edit it
  here, see its docstring) appends the raised push-button rules, built from Anisa's role table
  :data:`BUTTON_FUNCTIONS`. Released pyIrena (≤ 1.3.0) still has a flat ``QPushButton`` rule;
  the raised rules come after it and win.

Panels never name a button colour. They name what the button *does*::

    set_button_role(self.fit_button, "primary", size="large")

and take any other colour from the tokens re-exported here, never a hex literal.
"""

from __future__ import annotations

import os

from pyirena.gui import theme as _pyirena_theme
from pyirena.gui.theme import ACCENT_ORANGE_D, ACCENT_RED, TEXT_MUTED

from anisa.gui import raised_buttons as _rb

__all__ = [
    "apply_theme",
    "set_button_role",
    "button_role",
    "BUTTON_FUNCTIONS",
    "BUTTON_ROLES",
    "WARNING_TEXT",
    "ERROR_BORDER",
    "TEXT_MUTED",
]

#: Bold status text for "needs attention" (model out of date).
WARNING_TEXT = ACCENT_ORANGE_D
#: Outline of an input that failed validation.
ERROR_BORDER = ACCENT_RED

#: button function -> colour name. The shared vocabulary of Jan's Qt packages
#: (``raised_buttons.FUNCTIONS``: primary, graph, analysis, revert, stop, …); add an
#: Anisa-only function here if one is ever needed, and keep the shared names.
BUTTON_FUNCTIONS: dict[str, str] = {**_rb.FUNCTIONS}

#: role -> (face, text, bold), what the button stylesheet is generated from.
BUTTON_ROLES: dict[str, tuple[str, str, bool]] = _rb.resolve_roles(BUTTON_FUNCTIONS)


def _native_theme_requested() -> bool:
    return os.environ.get("PYIRENA_NATIVE_THEME", "").strip().lower() not in (
        "", "0", "false", "no",
    )


def apply_theme(app) -> None:
    """Install pyIrena's theme plus Anisa's raised buttons on *app*. Idempotent.

    Args:
        app: The ``QApplication``.
    """
    _pyirena_theme.apply_theme(app)
    if _native_theme_requested():
        return
    _rb.install(app, BUTTON_ROLES)


def set_button_role(button, role: str | None, size: str | None = None) -> None:
    """Colour *button* by what it does — the only way Anisa styles a push button.

    Args:
        button: A ``QPushButton``.
        role: A key of :data:`BUTTON_ROLES` (``"primary"``, ``"graph"``, ``"stop"``, …), or
            ``None`` for neutral.
        size: ``"small"``, ``"large"``, ``"tiny"`` or ``None``.

    Raises:
        KeyError: Unknown role (a typo would otherwise silently draw a neutral button).
    """
    if role is not None and role not in BUTTON_ROLES:
        raise KeyError(f"unknown button role {role!r}; use one of {sorted(BUTTON_ROLES)}")
    _rb.set_role(button, role, size)


def button_role(button) -> tuple[str | None, str | None]:
    """``(role, size)`` of *button*, for restoring it after a temporary change."""
    return _rb.get_role(button)
