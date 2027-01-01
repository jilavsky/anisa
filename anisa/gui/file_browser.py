"""
A data-file list with pyIrena's shared filter, as in pyIrena's Data Selector and Bernardyn's
file browser (review G33).

Shows the scattering-data files of one folder; the filter box uses
:mod:`pyirena.gui.file_filter` (case-insensitive regular expression, falling back to a plain
substring while a pattern is half typed), so it behaves exactly as in every pyIrena browser.
*Add selected* (or a double click) loads the chosen files as new directions.
"""

from __future__ import annotations

from pathlib import Path

from pyirena.gui.file_filter import FILTER_PLACEHOLDER, FILTER_TOOLTIP, filter_names

from anisa.gui._qt import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
    Signal,
)
from anisa.gui.theme import set_button_role

__all__ = ["DATA_SUFFIXES", "FileBrowser"]

#: Suffixes of the data files pyirena.io reads (the same as the Add data dialog's filter).
DATA_SUFFIXES = (".h5", ".hdf5", ".hdf", ".nxs", ".dat", ".txt", ".csv")


class FileBrowser(QWidget):
    """Folder, filter and file list. ``add_requested(list[str])`` carries the chosen paths;
    ``folder_changed(str)`` the folder the user browsed to."""

    add_requested = Signal(list)
    folder_changed = Signal(str)

    def __init__(self, folder: str | Path | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._folder: Path | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.folder_label = QLabel("")
        self.folder_label.setWordWrap(False)
        self.browse_button = QPushButton("Folder…")
        self.browse_button.setToolTip("Choose the folder whose data files are listed")
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setToolTip("Read the folder again")
        row.addWidget(self.folder_label, 1)
        row.addWidget(self.browse_button)
        row.addWidget(self.refresh_button)
        layout.addLayout(row)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText(FILTER_PLACEHOLDER)
        self.filter.setToolTip(FILTER_TOOLTIP)
        self.filter.setClearButtonEnabled(True)
        layout.addWidget(self.filter)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setToolTip("Double-click a file, or select several and press Add selected")
        self.list.setMinimumHeight(80)
        self.list.setMaximumHeight(170)
        layout.addWidget(self.list)
        self.add_button = QPushButton("Add selected")
        set_button_role(self.add_button, "primary")
        self.add_button.setToolTip("Load each selected file as a new direction")
        layout.addWidget(self.add_button)
        self.browse_button.clicked.connect(self._browse)
        self.refresh_button.clicked.connect(self.refresh)
        self.filter.textChanged.connect(lambda _text: self._fill())
        self.add_button.clicked.connect(self._add_selected)
        self.list.itemDoubleClicked.connect(lambda item: self._emit([item.text()]))
        self.list.itemSelectionChanged.connect(self._update_button)
        self._names: list[str] = []
        self.set_folder(folder)

    # -- folder ----------------------------------------------------------------------------

    def folder(self) -> Path | None:
        return self._folder

    def set_folder(self, folder: str | Path | None) -> None:
        path = Path(folder).expanduser() if folder else None
        self._folder = path if path is not None and path.is_dir() else None
        self.folder_label.setText(str(self._folder) if self._folder else "(no folder)")
        self.folder_label.setToolTip(str(self._folder) if self._folder else "")
        self.refresh()

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Folder with data files", str(self._folder or Path.home())
        )
        if chosen:
            self.set_folder(chosen)
            self.folder_changed.emit(chosen)

    def refresh(self) -> None:
        names = []
        if self._folder is not None:
            try:
                names = sorted(
                    (
                        p.name
                        for p in self._folder.iterdir()
                        if p.is_file()
                        and p.suffix.lower() in DATA_SUFFIXES
                        and not p.name.startswith(".")
                        and not p.name.lower().endswith((".anisa.h5", ".bernardyn.h5"))
                    ),
                    key=str.lower,
                )
            except OSError:
                names = []
        self._names = names
        self._fill()

    def _fill(self) -> None:
        self.list.clear()
        self.list.addItems(filter_names(self._names, self.filter.text()))
        self._update_button()

    # -- adding ----------------------------------------------------------------------------

    def _update_button(self) -> None:
        self.add_button.setEnabled(bool(self.list.selectedItems()))

    def _add_selected(self) -> None:
        self._emit([item.text() for item in self.list.selectedItems()])

    def _emit(self, names: list[str]) -> None:
        if self._folder is not None and names:
            self.add_requested.emit([str(self._folder / name) for name in names])
