"""
Table of directions (Igor's Dir 1 ... Dir 6, here without a limit) and the calculation settings.

Each direction row: use, label, alpha_Q, omega_Q, background, fit background, Q range. Editing a
cell edits the :class:`~anisa.core.model.Direction` in place and emits ``changed``.
"""

from __future__ import annotations

import copy
import math

from anisa.core.model import CalcSettings, Direction
from anisa.gui._qt import (
    QAbstractItemView,
    QColor,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    Qt,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    Signal,
)
from anisa.gui.plots import direction_color
from anisa.gui.theme import set_button_role
from anisa.gui.widgets import NumberEdit, ParameterGrid, ParamSpec, format_number, guard_inputs

__all__ = ["DirectionsPanel", "SettingsPanel", "TextOptionsDialog"]

COLUMNS = [
    "Use",
    "Label",
    "α_Q (°)",
    "ω_Q (°)",
    "Background",
    "Fit bkg",
    "Q min",
    "Q max",
    "Points",
]
C_USE, C_LABEL, C_ALPHA, C_OMEGA, C_BKG, C_FITBKG, C_QMIN, C_QMAX, C_POINTS = range(9)


#: Q units of text data files, as (label, pyirena.io unit key). Only the two in real use
#: (1/A mostly in the US, 1/nm elsewhere); the API accepts the others pyirena.io knows.
TEXT_Q_UNITS = (("1/Å", "1/A"), ("1/nm", "1/nm"))


class TextOptionsDialog(QDialog):
    """Q unit and assumed uncertainty of text data files, which do not record them.

    NXcanSAS files carry their own units; a text file in 1/nm read as 1/Å puts every Q a factor
    of ten off without any error (review 2026-12-24, M8).
    """

    def __init__(
        self,
        names: list[str],
        q_unit: str = "1/A",
        error_fraction: float = 0.05,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Text data files")
        layout = QVBoxLayout(self)
        shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
        intro = QLabel(f"{shown}: text files do not say in which unit Q is. Please choose.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.unit = QComboBox()
        for label, key in TEXT_Q_UNITS:
            self.unit.addItem(label, key)
        self.unit.setCurrentIndex(max(0, self.unit.findData(q_unit)))
        self.error = NumberEdit(100.0 * error_fraction, minimum=0.01, maximum=100.0)
        self.error.setToolTip("Used only for files without an uncertainty column")
        form.addRow("Q unit in the files", self.unit)
        form.addRow("Uncertainty if missing (% of I)", self.error)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def options(self) -> tuple[str, float]:
        """``(q_unit, error_fraction)``."""
        return str(self.unit.currentData()), float(self.error.value()) / 100.0


class DirectionsPanel(QWidget):
    """The directions table with Add / Remove / Duplicate.

    Signals:
        changed(bool): a value was edited (True: the calculation changes).
        structure_changed: a direction was added, removed or reordered.
        current_changed(int): the selected direction (-1 if none).
        add_requested: the user pressed "Add data…".
    """

    changed = Signal(bool)
    structure_changed = Signal()
    current_changed = Signal(int)
    add_requested = Signal()

    def __init__(self, directions: list[Direction], parent: QWidget | None = None):
        super().__init__(parent)
        self.directions = directions
        self._filling = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        buttons = QHBoxLayout()
        self.add_button = QPushButton("Add data…")
        self.add_button.setToolTip(
            "Load data files, one direction each (you can also drag files here)"
        )
        self.remove_button = QPushButton("Remove")
        set_button_role(self.remove_button, "stop")
        self.remove_button.setToolTip("Remove the selected direction (its data file is kept)")
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.setToolTip(
            "Copy the selected direction (e.g. to model another angle)"
        )
        self.up_button = QPushButton("▲")
        self.down_button = QPushButton("▼")
        for button, tip in (
            (self.up_button, "Move the selected direction up"),
            (self.down_button, "Move the selected direction down"),
        ):
            set_button_role(button, "neutral", size="small")
            button.setToolTip(tip)
        for button in (
            self.add_button,
            self.remove_button,
            self.duplicate_button,
            self.up_button,
            self.down_button,
        ):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(C_LABEL, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(110)
        self.table.setMaximumHeight(210)
        layout.addWidget(self.table)
        try:  # right-click copy / Ctrl+C / CSV, as every pyIrena table (review G5)
            from pyirena.gui.table_utils import attach_table_copy

            attach_table_copy(self.table)
        except Exception:  # a convenience only  # noqa: S110
            pass
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(
            lambda: self.current_changed.emit(self.current_index())
        )
        # Background of the selected direction with Fit? / limits / error, like every other
        # fittable parameter (review G31); the table keeps its value and Fit bkg columns.
        self.background_grid = ParameterGrid(
            Direction(),
            [
                ParamSpec(
                    "background",
                    "Background (cm⁻¹)",
                    "Background of the direction selected in the table: a constant added to its "
                    "model (Igor subtracted it from the data)",
                )
            ],
        )
        self.background_grid.changed.connect(self._background_edited)
        layout.addWidget(self.background_grid)
        self.current_changed.connect(self._show_background)
        self.add_button.clicked.connect(self.add_requested)
        self.remove_button.clicked.connect(self.remove_selected)
        self.duplicate_button.clicked.connect(self.duplicate_selected)
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        self.rebuild()

    # -- model -> table --------------------------------------------------------------------

    def set_directions(self, directions: list[Direction]) -> None:
        self.directions = directions
        self.rebuild()

    def rebuild(self) -> None:
        current = self.current_index()
        self._filling = True
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.directions))
        for row, direction in enumerate(self.directions):
            self._fill_row(row, direction)
        if self.directions:  # inside the block: one current_changed below, not two (G30)
            self.table.selectRow(min(max(current, 0), len(self.directions) - 1))
        self.table.blockSignals(False)
        self._filling = False
        self._update_buttons()
        self.current_changed.emit(self.current_index())

    def _text_item(self, text: str, editable: bool = True) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if editable:
            flags |= Qt.ItemFlag.ItemIsEditable
        item.setFlags(flags)
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return item

    def _check_item(self, checked: bool, tip: str) -> QTableWidgetItem:
        item = QTableWidgetItem()
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsSelectable
        )
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        item.setToolTip(tip)
        return item

    def _fill_row(self, row: int, d: Direction) -> None:
        self.table.setItem(row, C_USE, self._check_item(d.use, "Include in the fit"))
        label = self._text_item(d.label)
        label.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        label.setForeground(QColor(direction_color(row)))
        label.setToolTip(d.source.path if d.source else "no data file (model only)")
        self.table.setItem(row, C_LABEL, label)
        self.table.setItem(row, C_ALPHA, self._text_item(format_number(d.alpha_q)))
        self.table.setItem(row, C_OMEGA, self._text_item(format_number(d.omega_q)))
        self.table.setItem(row, C_BKG, self._text_item(format_number(d.background)))
        self.table.setItem(
            row,
            C_FITBKG,
            self._check_item(d.fit_spec().fit, "Fit the background of this direction"),
        )
        self.table.setItem(row, C_QMIN, self._text_item(format_number(d.q_min)))
        self.table.setItem(row, C_QMAX, self._text_item(format_number(d.q_max)))
        self.table.setItem(row, C_POINTS, self._text_item(self._points_text(d), editable=False))

    @staticmethod
    def _points_text(d: Direction) -> str:
        if d.q is None:
            return "—"
        return f"{int(d.fit_mask().sum())}/{len(d.q)}"

    def refresh_row_values(self) -> None:
        """Re-read values and point counts after a fit or revert (keeps the selection)."""
        self._filling = True
        self.table.blockSignals(True)
        for row, d in enumerate(self.directions):
            self.table.item(row, C_BKG).setText(format_number(d.background))
            self.table.item(row, C_POINTS).setText(self._points_text(d))
            fit = Qt.CheckState.Checked if d.fit_spec().fit else Qt.CheckState.Unchecked
            self.table.item(row, C_FITBKG).setCheckState(fit)
        self.table.blockSignals(False)
        self._filling = False
        self.background_grid.refresh()

    def _show_background(self, index: int) -> None:
        if 0 <= index < len(self.directions):
            self.background_grid.set_owner(self.directions[index])
            self.background_grid.setEnabled(True)
        else:
            self.background_grid.set_owner(Direction())
            self.background_grid.setEnabled(False)

    def _background_edited(self, recalc: bool) -> None:
        self.refresh_row_values()
        self.changed.emit(recalc)

    def set_background_error(
        self, error: float | None, pinned: str = "", tooltip: str = ""
    ) -> None:
        """The fit error (and pinned mark) of the selected direction's background."""
        self.background_grid.set_errors({"background": error}, tooltip)
        self.background_grid.mark_pinned({"background": pinned} if pinned else {})

    # -- table -> model --------------------------------------------------------------------

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        row, column = item.row(), item.column()
        d = self.directions[row]
        recalc = True
        if column == C_USE:
            d.use = item.checkState() == Qt.CheckState.Checked
        elif column == C_FITBKG:
            d.fit_spec().fit = item.checkState() == Qt.CheckState.Checked
            recalc = False
        elif column == C_LABEL:
            d.label = item.text()
            recalc = False
        elif column in (C_ALPHA, C_OMEGA, C_BKG, C_QMIN, C_QMAX):
            if not self._edit_number(d, column, item):
                return  # rejected or unchanged: nothing to recalculate (review 2026-12-24, L1)
            if column in (C_QMIN, C_QMAX):
                self._filling = True
                self.table.item(row, C_POINTS).setText(self._points_text(d))
                self._filling = False
        self.background_grid.refresh()
        self.changed.emit(recalc)

    def _edit_number(self, d: Direction, column: int, item: QTableWidgetItem) -> bool:
        """Apply a typed number to ``d``. Returns False (and restores the cell) if the text is
        rejected, or if it gives the value the direction already has."""
        text = item.text().strip()
        optional = column in (C_QMIN, C_QMAX)
        try:
            value = None if (optional and not text) else float(text)
            if value is not None and not math.isfinite(value):
                raise ValueError
            if optional and value is not None and value <= 0:
                raise ValueError
            # the fit range must stay non-empty: Q min below Q max
            if column == C_QMIN and value is not None and d.q_max is not None:
                if value >= d.q_max:
                    raise ValueError
            if column == C_QMAX and value is not None and d.q_min is not None:
                if value <= d.q_min:
                    raise ValueError
        except ValueError:
            self._restore_cell(item, d, column)
            return False
        if value == self._cell_value(d, column):
            self._restore_cell(item, d, column)  # e.g. "1e-3" for 0.001: show the usual text
            return False
        if column == C_ALPHA:
            d.alpha_q = value
        elif column == C_OMEGA:
            d.omega_q = value
        elif column == C_BKG:
            d.background = value
        elif column == C_QMIN:
            d.q_min = value
        else:
            d.q_max = value
        return True

    @staticmethod
    def _cell_value(d: Direction, column: int) -> float | None:
        return {
            C_ALPHA: d.alpha_q,
            C_OMEGA: d.omega_q,
            C_BKG: d.background,
            C_QMIN: d.q_min,
            C_QMAX: d.q_max,
        }[column]

    def _restore_cell(self, item: QTableWidgetItem, d: Direction, column: int) -> None:
        self._filling = True
        item.setText(format_number(self._cell_value(d, column)))
        self._filling = False

    # -- buttons ---------------------------------------------------------------------------

    def current_index(self) -> int:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return rows[0].row() if rows else (self.table.currentRow() if self.directions else -1)

    def _update_buttons(self) -> None:
        has = bool(self.directions)
        self.remove_button.setEnabled(has)
        self.duplicate_button.setEnabled(has)
        self.up_button.setEnabled(len(self.directions) > 1)
        self.down_button.setEnabled(len(self.directions) > 1)

    def remove_selected(self) -> None:
        index = self.current_index()
        if 0 <= index < len(self.directions):
            del self.directions[index]
            self.rebuild()
            self.structure_changed.emit()

    def duplicate_selected(self) -> None:
        index = self.current_index()
        if 0 <= index < len(self.directions):
            clone = copy.deepcopy(self.directions[index])
            clone.label = f"{clone.label} copy" if clone.label else "copy"
            self.directions.insert(index + 1, clone)
            self.rebuild()
            self.table.selectRow(index + 1)
            self.structure_changed.emit()

    def move_selected(self, step: int) -> None:
        """Move the selected direction up (-1) or down (+1) (review G34)."""
        index = self.current_index()
        target = index + step
        if 0 <= index < len(self.directions) and 0 <= target < len(self.directions):
            self.directions[index], self.directions[target] = (
                self.directions[target],
                self.directions[index],
            )
            self.rebuild()
            self.table.selectRow(target)
            self.structure_changed.emit()

    def append_direction(self, direction: Direction, notify: bool = True) -> None:
        """Add ``direction`` and select it. ``notify=False`` emits nothing (for a batch of
        files: the caller rebuilds and announces the change once, review G30)."""
        self.directions.append(direction)
        if not notify:
            return
        self.rebuild()
        self.table.selectRow(len(self.directions) - 1)
        self.structure_changed.emit()

    def select_last(self) -> None:
        if self.directions:
            self.table.selectRow(len(self.directions) - 1)


class SettingsPanel(QWidget):
    """Calculation settings (formula, wavelength, integration grid, threads).

    ``changed(bool)`` fires after any edit of a saved setting; the argument says whether the
    model result changes (the thread count is saved but changes nothing). The display options
    (*Update automatically*, *Show single populations*) sit above the action buttons in the
    main window, as in pyIrena.
    """

    changed = Signal(bool)

    FORMULAS = [
        ("4c", "4c  diffraction limit (fast)"),
        ("4a", "4a  with refraction, integral"),
        ("4b", "4b  with refraction, series"),
    ]

    def __init__(self, settings: CalcSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.formula = QComboBox()
        for key, text in self.FORMULAS:
            self.formula.addItem(text, key)
        self.formula.setToolTip(
            "Allen's equation 4. 4a/4b include refraction (large pores) and need the wavelength."
        )
        form.addRow("Formula:", self.formula)
        self.wavelength = NumberEdit(settings.wavelength, minimum=1e-6)
        self.wavelength.setToolTip("Wavelength in Å (only used by formulas 4a and 4b)")
        form.addRow("Wavelength (Å):", self.wavelength)
        self.n_alpha = QSpinBox()
        self.n_alpha.setRange(8, 4000)
        self.n_alpha.setSingleStep(8)
        self.n_alpha.setToolTip(
            "Minimum α nodes of the orientation integral; raised automatically when needed"
        )
        self.n_omega = QSpinBox()
        self.n_omega.setRange(8, 4000)
        self.n_omega.setSingleStep(8)
        self.n_omega.setToolTip(
            "Minimum ω nodes of the orientation integral; raised automatically when needed"
        )
        grid = QHBoxLayout()
        grid.addWidget(self.n_alpha)
        grid.addWidget(QLabel("×"))
        grid.addWidget(self.n_omega)
        form.addRow("Integration α × ω:", grid)
        self.threads = QSpinBox()
        self.threads.setRange(0, 256)
        self.threads.setSpecialValueText("auto")
        self.threads.setToolTip("Worker threads; auto = one per CPU")
        form.addRow("Threads:", self.threads)
        guard_inputs(self)
        self.refresh()
        self.formula.currentIndexChanged.connect(self._formula_changed)
        self.wavelength.value_changed.connect(self._wavelength_changed)
        self.n_alpha.valueChanged.connect(self._n_alpha_changed)
        self.n_omega.valueChanged.connect(self._n_omega_changed)
        self.threads.valueChanged.connect(self._threads_changed)

    def set_settings(self, settings: CalcSettings) -> None:
        self.settings = settings
        self.refresh()

    def refresh(self) -> None:
        s = self.settings
        for widget in (self.formula, self.n_alpha, self.n_omega, self.threads):
            widget.blockSignals(True)
        self.formula.setCurrentIndex(self.formula.findData(s.formula))
        self.n_alpha.setValue(s.n_alpha)
        self.n_omega.setValue(s.n_omega)
        self.threads.setValue(s.n_threads)
        for widget in (self.formula, self.n_alpha, self.n_omega, self.threads):
            widget.blockSignals(False)
        self.wavelength.set_value(s.wavelength)
        self.wavelength.setEnabled(s.formula != "4c")

    def _formula_changed(self) -> None:
        self.settings.formula = self.formula.currentData()
        self.wavelength.setEnabled(self.settings.formula != "4c")
        self.changed.emit(True)

    def _wavelength_changed(self, value) -> None:
        if value is not None:
            self.settings.wavelength = value
            self.changed.emit(True)

    def _n_alpha_changed(self, value: int) -> None:
        self.settings.n_alpha = int(value)
        self.changed.emit(True)

    def _n_omega_changed(self, value: int) -> None:
        self.settings.n_omega = int(value)
        self.changed.emit(True)

    def _threads_changed(self, value: int) -> None:
        self.settings.n_threads = int(value)
        self.changed.emit(False)  # saved in the project (review 2026-12-24, L9)
