"""
Reusable input widgets: a number field and a grid of fittable parameters.

The grid mirrors pyIrena's parameter layout (``Fit? | Parameter | Value | Min | Max | +- error``)
and edits a model object in place: anything with ``get_parameter`` / ``set_parameter`` /
``fit_spec`` (a :class:`~anisa.core.model.Population`). Panels stay thin; all numerics live in
``anisa.core``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pyirena.gui.nudge_field import NudgeField

from anisa.core.model import igor_name
from anisa.gui._qt import (
    QApplication,
    QCheckBox,
    QComboBox,
    QEvent,
    QGridLayout,
    QLabel,
    QObject,
    QScrollArea,
    QSpinBox,
    Qt,
    QToolTip,
    QWidget,
    Signal,
)

#: Look of a fitted value that sits on its limit (pyIrena's ``mark_pinned``).
PINNED_STYLE = "background-color: #fdebd0; color: #7e5109;"

__all__ = [
    "NumberEdit",
    "ParamSpec",
    "ParameterGrid",
    "ParameterRow",
    "format_number",
    "guard_inputs",
]


class _WheelGuard(QObject):
    """Wheel over an unfocused spin or combo box scrolls the panel instead of changing it."""

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API
        if event.type() != QEvent.Type.Wheel or obj.hasFocus():
            return False
        parent = obj.parentWidget()
        while parent is not None and not isinstance(parent, QScrollArea):
            parent = parent.parentWidget()
        if parent is not None:
            QApplication.sendEvent(parent.verticalScrollBar(), event)
        return True


_WHEEL_GUARD: _WheelGuard | None = None


def guard_inputs(root: QWidget) -> None:
    """Make the spin and combo boxes under ``root`` safe to scroll past (review G29): a spin box
    commits when typing is finished, not after every digit (each would recalculate), and the
    mouse wheel changes a spin or combo box only when it has focus (a scrolled population
    panel must not change the size-distribution type)."""
    global _WHEEL_GUARD
    if _WHEEL_GUARD is None:
        _WHEEL_GUARD = _WheelGuard()
    for spin in root.findChildren(QSpinBox):
        spin.setKeyboardTracking(False)
    for widget in (*root.findChildren(QSpinBox), *root.findChildren(QComboBox)):
        widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        widget.installEventFilter(_WHEEL_GUARD)


def format_number(value: float | None) -> str:
    """Shortest readable text for a parameter value ('' for None)."""
    if value is None:
        return ""
    if value == 0:
        return "0"
    return f"{value:.6g}"


class NumberEdit(NudgeField):
    """A line edit holding one number, nudgeable like pyIrena's fields.

    ``value_changed`` fires only when the committed value actually changes (Enter, focus loss,
    or a nudge). The arrow keys, and the mouse wheel while the field has focus, change the value
    by 1 % (Shift 10 %, Ctrl/Cmd 0.1 %), as :class:`pyirena.gui.nudge_field.NudgeField`; the
    wheel over an unfocused field scrolls the panel instead (a scrolled panel must not change
    parameters). Text that is not a number, or outside ``[minimum, maximum]``, is rejected: the
    field returns to the previous value and says why (tooltip at the field and the window's
    status bar). A decimal comma ("0,5") is read as a point. With ``allow_empty`` an empty field
    means ``None`` (no limit).
    """

    value_changed = Signal(object)

    def __init__(
        self,
        value: float | None = None,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        allow_empty: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__("", parent, decimals=6)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.minimum, self.maximum, self.allow_empty = minimum, maximum, allow_empty
        self._value: float | None = value
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setText(format_number(value))
        self.editingFinished.connect(self._commit)
        self.nudged.connect(self._commit)

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()  # let the enclosing scroll area scroll

    def value(self) -> float | None:
        return self._value

    def set_value(self, value: float | None) -> None:
        """Show ``value`` without emitting ``value_changed``."""
        self._value = value
        self.setText(format_number(value))

    def _commit(self) -> None:
        text = self.text().strip()
        if text == format_number(self._value):
            # Unchanged: keep the full-precision value. Parsing the 6 digits shown would round
            # a fitted value and count as an edit (review 2026-12-24, M2).
            return
        problem = ""
        if not text:
            new = None if self.allow_empty else self._value
            problem = "" if self.allow_empty else "a value is required"
        else:
            if text.count(",") == 1 and "." not in text:
                text = text.replace(",", ".")  # decimal comma
            try:
                new = float(text)
            except ValueError:
                new, problem = self._value, f"'{self.text().strip()}' is not a number"
            else:
                if not math.isfinite(new):
                    problem = "the value must be finite"
                elif self.minimum is not None and new < self.minimum:
                    problem = f"the value must be at least {format_number(self.minimum)}"
                elif self.maximum is not None and new > self.maximum:
                    problem = f"the value must be at most {format_number(self.maximum)}"
                if problem:
                    new = self._value
        if problem:
            self._report(problem)
        self.setText(format_number(new))
        if new != self._value:
            self._value = new
            self.value_changed.emit(new)

    def _report(self, problem: str) -> None:
        """Say why an entry was rejected (review G15: it reverted without a word)."""
        message = f"Not accepted: {problem}"
        QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()), message, self)
        window = self.window()
        status = getattr(window, "statusBar", None)
        if callable(status):
            status().showMessage(message, 5000)


@dataclass(frozen=True)
class ParamSpec:
    """One row of a :class:`ParameterGrid`."""

    path: str
    label: str
    tooltip: str = ""
    minimum: float | None = None  # hard limit on the value itself (not on the fit limits)
    maximum: float | None = None


class ParameterRow:
    def __init__(self, spec: ParamSpec, widgets: list[QWidget], fit, value, low, high, error):
        self.spec = spec
        self.widgets = widgets
        self.fit: QCheckBox = fit
        self.value: NumberEdit = value
        self.low: NumberEdit = low
        self.high: NumberEdit = high
        self.error: QLabel = error


class ParameterGrid(QWidget):
    """Rows of ``[fit?] label value min max +-error`` editing ``owner`` in place.

    ``changed(bool)`` is emitted after every edit; the argument says whether the model result
    changes (a new value) or only the fit settings do (fit flag, limits).
    """

    changed = Signal(bool)

    HEADERS = ("Fit?", "", "Value", "Min", "Max", "± std")

    def __init__(self, owner, specs: list[ParamSpec], parent: QWidget | None = None):
        super().__init__(parent)
        self.owner = owner
        self._rows: dict[str, ParameterRow] = {}
        self._limits_visible = True
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        for column, text in enumerate(self.HEADERS):
            header = QLabel(f"<small>{text}</small>")
            header.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(header, 0, column)
        for row, spec in enumerate(specs, start=1):
            self._add_row(grid, row, spec)
        grid.setColumnStretch(1, 1)
        self.refresh()

    # -- construction ----------------------------------------------------------------------

    def _add_row(self, grid: QGridLayout, row: int, spec: ParamSpec) -> None:
        fit = QCheckBox()
        fit.setToolTip("Vary this parameter when fitting")
        label = QLabel(spec.label)
        # the Igor AnisoSAS name in the tooltip, for Igor users (decision D1)
        tip = "\n".join(t for t in (spec.tooltip, f"Igor: {igor_name(spec.path)}") if t)
        label.setToolTip(tip)
        value = NumberEdit(0.0, minimum=spec.minimum, maximum=spec.maximum)
        value.setToolTip(tip)
        low = NumberEdit(None, allow_empty=True)
        high = NumberEdit(None, allow_empty=True)
        for edit, tip in ((low, "Lower fit limit (empty = none)"), (high, "Upper fit limit")):
            edit.setToolTip(tip)
            edit.setFixedWidth(80)  # 1.23457e-05 fits (pyIrena uses 80-90 px)
        value.setFixedWidth(84)
        error = QLabel("—")
        error.setMinimumWidth(74)  # "± 0.000307" without clipping
        error.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widgets = [fit, label, value, low, high, error]
        for column, widget in enumerate(widgets):
            grid.addWidget(widget, row, column)
        entry = ParameterRow(spec, widgets, fit, value, low, high, error)
        entry.label_tip = label.toolTip()
        self._rows[spec.path] = entry
        fit.toggled.connect(lambda checked, p=spec.path: self._fit_toggled(p, checked))
        value.value_changed.connect(lambda v, p=spec.path: self._value_edited(p, v))
        low.value_changed.connect(lambda v, p=spec.path: self._limit_edited(p, "min", v))
        high.value_changed.connect(lambda v, p=spec.path: self._limit_edited(p, "max", v))

    def row(self, path: str) -> ParameterRow:
        """The widgets of one parameter (``fit``, ``value``, ``low``, ``high``, ``error``)."""
        return self._rows[path]

    # -- model -> widgets ------------------------------------------------------------------

    def set_owner(self, owner) -> None:
        self.owner = owner
        self.refresh()

    def refresh(self) -> None:
        """Show the current values of the owner (emits nothing)."""
        for path, row in self._rows.items():
            spec = self.owner.fit_spec(path)
            row.value.set_value(self.owner.get_parameter(path))
            row.low.set_value(spec.min)
            row.high.set_value(spec.max)
            row.fit.blockSignals(True)
            row.fit.setChecked(bool(spec.fit))
            row.fit.blockSignals(False)

    def set_row_visible(self, path: str, visible: bool) -> None:
        row = self._rows[path]
        for widget in row.widgets:
            limit = widget is row.low or widget is row.high
            widget.setVisible(visible and (self._limits_visible or not limit))

    def set_errors(self, errors: dict[str, float | None], tooltip: str = "") -> None:
        """Show ``+- error`` per parameter path (``None`` / missing shows "—")."""
        for path, row in self._rows.items():
            error = errors.get(path)
            if error is None or not math.isfinite(error):
                row.error.setText("—")
                row.error.setToolTip("")
            else:
                row.error.setText(f"± {error:.3g}")
                row.error.setToolTip(tooltip)

    def mark_pinned(self, pinned: dict[str, str]) -> None:
        """Flag fitted values that sit on a limit (``path -> "lower" / "upper"``), as pyIrena
        does: such a value is set by the bound, not by the data (review G17)."""
        for path, row in self._rows.items():
            side = pinned.get(path)
            if side:
                row.value.setStyleSheet(PINNED_STYLE)
                row.value.setToolTip(
                    f"Pinned at its {side} limit: this value is set by the bound, not by the "
                    "data. Widen the limit or untick Fit?."
                )
            else:
                row.value.setStyleSheet("")
                row.value.setToolTip(row.label_tip)

    def set_limits_visible(self, visible: bool) -> None:
        """Show or hide the Min / Max columns (pyIrena's "No limits?")."""
        self._limits_visible = visible
        for row in self._rows.values():
            shown = not row.fit.isHidden()  # the row itself is shown
            row.low.setVisible(visible and shown)
            row.high.setVisible(visible and shown)

    # -- widgets -> model ------------------------------------------------------------------

    def _value_edited(self, path: str, value: float | None) -> None:
        if value is not None:
            self.owner.set_parameter(path, value)
            self.changed.emit(True)

    def _limit_edited(self, path: str, which: str, value: float | None) -> None:
        setattr(self.owner.fit_spec(path), which, value)
        self.changed.emit(False)

    def _fit_toggled(self, path: str, checked: bool) -> None:
        self.owner.fit_spec(path).fit = checked
        self.changed.emit(False)
