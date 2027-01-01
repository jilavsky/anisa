"""
The Anisa main window.

Left: directions (data), calculation settings, populations, and the Calculate / Fit buttons.
Right: I(Q) with model and residuals, the orientation distributions, and a log.

The window owns the :class:`~anisa.core.model.AnisaModel` and edits it in place. Calculations and
fits run on a snapshot in a worker thread (:mod:`anisa.gui.workers`); the fit result is copied
back when it finishes. While a fit runs the editing panels are disabled.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

import anisa
from anisa import demo, testsets
from anisa._docs import docs_url
from anisa.core.engine import Engine
from anisa.core.fitting import (
    FitResult,
    FitStatistics,
    MonteCarloResult,
    active_parameters,
    apply_values,
    revert,
    suggested_limits,
)
from anisa.core.model import AnisaModel, CalcSettings, Population
from anisa.gui._qt import (
    QAction,
    QApplication,
    QByteArray,
    QCheckBox,
    QDesktopServices,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QKeySequence,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    Qt,
    QTabWidget,
    QTimer,
    QUrl,
    QVBoxLayout,
    QWidget,
)
from anisa.gui.anisotropy_tab import AnisotropyTab, default_q_values
from anisa.gui.directions_panel import (
    DirectionsPanel,
    SettingsPanel,
    TextOptionsDialog,
)
from anisa.gui.file_browser import FileBrowser
from anisa.gui.plots import IQPlotWidget, OrientationPlotWidget
from anisa.gui.population_editor import PopulationsPanel
from anisa.gui.state import UserState, state_dir
from anisa.gui.theme import WARNING_TEXT, set_button_role
from anisa.gui.workers import (
    CalcOutput,
    TaskThread,
    anisotropy_job,
    calculation_job,
    fit_job,
    monte_carlo_job,
)
from anisa.io.data import discover_curves, find_wavelength, load_direction
from anisa.io.project import PROJECT_SUFFIX, load_project, project_file_path, save_project
from anisa.io.results import RESULTS_SUFFIX, load_results, results_file_path, save_results

log = logging.getLogger(__name__)

GITHUB_URL = "https://github.com/jilavsky/anisa"
#: The same filter text as pyIrena's data loader (``pyirena.gui.data_loading``).
DATA_FILTER = "SAS data (*.h5 *.hdf5 *.hdf *.nxs *.dat *.txt *.csv);;All files (*)"
PROJECT_FILTER = (
    f"Anisa projects and results (*{PROJECT_SUFFIX} *.json *{RESULTS_SUFFIX});;All files (*)"
)
#: Saving a project offers projects only (offering *.anisa.h5 wrote "x.anisa.h5.anisa.json").
PROJECT_SAVE_FILTER = f"Anisa projects (*{PROJECT_SUFFIX});;All files (*)"
RESULTS_FILTER = f"Anisa results (*{RESULTS_SUFFIX});;All files (*)"
DEFAULT_Q_RANGE = (1.0e-4, 0.1)

__all__ = ["MainWindow"]

#: Suffixes of text data files (only for naming them in the Q-unit question).
_TEXT_SUFFIXES = (".dat", ".txt", ".csv")


def _is_text_file(path: str) -> bool:
    return Path(path).suffix.lower() in _TEXT_SUFFIXES


class MainWindow(QMainWindow):
    """Anisa: modelling of small-angle scattering from anisotropic particle populations."""

    def __init__(self, project: str | Path | None = None, state: UserState | None = None):
        super().__init__()
        self.state = state or UserState()
        self.model = AnisaModel(populations=[Population(name="Population 1")])
        self.engine = Engine()
        self.project_path: Path | None = None
        self.dirty = False
        self.last_result = None
        self.last_stats: FitStatistics | None = None
        self.last_fit: FitResult | None = None
        self._calc_thread: TaskThread | None = None
        self._calc_pending = False
        self._out_of_date = False
        self._calc_seconds: float | None = None
        self._calc_started = 0.0
        self._fit_thread: TaskThread | None = None
        self._mc_thread: TaskThread | None = None
        self._aniso_thread: TaskThread | None = None
        self._aniso_pending = False
        self._aniso_stale = True
        self._threads: list[TaskThread] = []
        # Revision of the model: +1 on every edit that changes a result. The fit's errors and
        # statistics apply only while it equals the revision at the end of the fit.
        self._revision = 0
        self._fit_revision = -1
        # Generation of the model object: +1 on new, open and structure changes. A job result
        # from another generation describes another model and is never shown.
        self._generation = 0
        self._closing = False
        # Accuracy warnings of the result on screen (resolution caps that bound), and those
        # already written to the Log in this session.
        self._capped: list[str] = []
        self._logged_warnings: set[str] = set()
        self._calc_error: str | None = None  # message of the last failed calculation
        self._cancelling = False  # Cancel pressed; the job has not stopped yet
        # direction index -> (std, pinned side, source) of its fitted background
        self._background_errors: dict[int, tuple[float, str, str]] = {}

        self.resize(1480, 900)
        self._build_ui()
        self._build_menus()
        self._calc_timer = QTimer(self)
        self._calc_timer.setSingleShot(True)
        self._calc_timer.setInterval(120)
        self._calc_timer.timeout.connect(self.calculate)
        self._aniso_timer = QTimer(self)
        self._aniso_timer.setSingleShot(True)
        self._aniso_timer.setInterval(150)
        self._aniso_timer.timeout.connect(self.calculate_anisotropy)
        self._enable_drops()
        self._restore_window_state()
        self._update_title()
        self._refresh_all()
        self.calculate()
        if project:
            self.open_project(project)
        else:
            self._reopen_last_project()

    # ==========================================================================================
    # construction
    # ==========================================================================================

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        left = QWidget()
        left.setMinimumWidth(540)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)
        self.left = left

        title_row = QHBoxLayout()  # pyIrena: title and the red "? Help" at the top right
        title = QLabel("Anisa: anisotropic SAS")
        title.setStyleSheet("font-size: 14px; font-weight: bold;")
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.help_button = QPushButton("? Help")
        set_button_role(self.help_button, "help")
        self.help_button.setToolTip("Open the Anisa documentation in a browser (F1)")
        self.help_button.clicked.connect(lambda: self._open_docs("main_window"))
        title_row.addWidget(self.help_button)
        left_layout.addLayout(title_row)

        # pyIrena / Bernardyn style data-file list with the shared filter (review G33);
        # collapsed like the settings, as most projects have only a handful of files
        self.files_box = QGroupBox("Data files")
        self.files_box.setCheckable(True)
        self.files_box.setChecked(False)
        files_layout = QVBoxLayout(self.files_box)
        self.file_browser = FileBrowser(self.state.folder("data"))
        files_layout.addWidget(self.file_browser)
        self.file_browser.setVisible(False)
        self.files_box.toggled.connect(self._files_toggled)
        self._files_toggled(False)
        self.file_browser.add_requested.connect(self.add_data_files)
        self.file_browser.folder_changed.connect(
            lambda folder: self.state.set_folder("data", folder)
        )
        left_layout.addWidget(self.files_box)

        directions_box = QGroupBox("Directions (data)")
        self.directions_box = directions_box
        directions_layout = QVBoxLayout(directions_box)
        self.directions_panel = DirectionsPanel(self.model.directions)
        directions_layout.addWidget(self.directions_panel)
        left_layout.addWidget(directions_box)

        self.settings_box = QGroupBox("Calculation settings")
        self.settings_box.setCheckable(True)
        self.settings_box.setChecked(False)
        settings_layout = QVBoxLayout(self.settings_box)
        self.settings_panel = SettingsPanel(self.model.settings)
        settings_layout.addWidget(self.settings_panel)
        self.settings_panel.setVisible(False)
        self.settings_box.toggled.connect(self._settings_toggled)
        self._settings_toggled(False)
        left_layout.addWidget(self.settings_box)

        populations_box = QGroupBox("Populations")
        self.populations_box = populations_box
        populations_layout = QVBoxLayout(populations_box)
        self.populations_panel = PopulationsPanel(self.model.populations)
        populations_layout.addWidget(self.populations_panel)
        populations_box.setMinimumHeight(340)  # the column scrolls rather than squeeze it
        left_layout.addWidget(populations_box, 1)

        # -- display options and actions: pyIrena's control-column layout ---------------------
        options = QHBoxLayout()
        self.auto_update = QCheckBox("Update automatically")
        self.auto_update.setChecked(False)  # as pyIrena (decision D4): press Graph Model
        self.auto_update.setToolTip("Recalculate the model after every change")
        self.show_populations = QCheckBox("Show single populations")
        self.show_populations.setChecked(True)
        self.show_populations.setToolTip(
            "Draw the selected population as a dashed line in every direction"
        )
        options.addWidget(self.auto_update)
        options.addWidget(self.show_populations)
        options.addStretch(1)
        left_layout.addLayout(options)

        def button(text: str, role: str, tip: str, slot) -> QPushButton:
            widget = QPushButton(text)
            set_button_role(widget, role)
            widget.setToolTip(tip)
            widget.clicked.connect(slot)
            return widget

        row = QHBoxLayout()
        self.calculate_button = button(
            "Graph Model", "graph", "Calculate the model and draw it (Ctrl+R)", self.calculate
        )
        self.fit_button = button(
            "Fit",
            "primary",
            "Fit the parameters marked 'Fit?' to the data of all directions in use.\n"
            "Click again while it runs to cancel; the best parameters so far are kept.",
            self._fit_button_clicked,
        )
        self.fix_limits_button = button(
            "Fix limits?",
            "helper",
            "Set the fit limits of every parameter marked 'Fit?' to 0.2× … 5× its value\n"
            "(peak angles ± 45°), within the physical bounds",
            self.fix_limits,
        )
        self.no_limits = QCheckBox("No limits?")
        self.no_limits.setToolTip(
            "Fit without the Min / Max limits (the physical bounds still apply)"
        )
        row.addWidget(self.calculate_button, 1)
        row.addWidget(self.fit_button, 1)
        row.addWidget(self.fix_limits_button, 1)
        row.addWidget(self.no_limits)
        left_layout.addLayout(row)

        results = QGroupBox("Fit Results")
        grid = QGridLayout(results)
        self.chi2_label, self.rchi2_label, self.dof_label = QLabel("—"), QLabel("—"), QLabel("—")
        for column, (text, value) in enumerate(
            (("χ²:", self.chi2_label), ("χ²/dof:", self.rchi2_label), ("DOF:", self.dof_label))
        ):
            grid.addWidget(QLabel(text), 0, 2 * column)
            grid.addWidget(value, 0, 2 * column + 1)
        left_layout.addWidget(results)

        row = QHBoxLayout()  # pyIrena's output row (review G32)
        self.results_to_graph_button = button(
            "Results to graph",
            "graph",
            "Write the fitted parameters and χ²/dof on the I(Q) graph",
            self.results_to_graph,
        )
        self.revert_button = button(
            "Revert back",
            "revert",
            "Restore the parameter values from before the last fit",
            self.revert_fit,
        )
        self.copy_results_button = button(
            "Copy results",
            "analysis",
            "Copy a Markdown report (parameters, errors, fit quality) to the clipboard",
            self.copy_results,
        )
        self.save_report_button = button(
            "Save report…",
            "tool",
            "Save the Markdown report to a file (Ctrl/⌘-click also saves the graph as an image)",
            self.save_report,
        )
        for widget in (
            self.results_to_graph_button,
            self.revert_button,
            self.copy_results_button,
            self.save_report_button,
        ):
            row.addWidget(widget, 1)
        left_layout.addLayout(row)

        row = QHBoxLayout()
        self.save_results_button = button(
            "Store in File",
            "settings",
            "Save data, model curves, parameters and errors of all directions to one\n"
            "results file (NXcanSAS HDF5). It also holds the full setup.",
            self.save_results_dialog,
        )
        self.load_setup_button = button(
            "Load Setup from File…",
            "setup",
            "Open a project (.anisa.json) or a results file (.anisa.h5): every setting,\n"
            "population and direction",
            self.open_project_dialog,
        )
        for widget in (self.save_results_button, self.load_setup_button):
            row.addWidget(widget, 1)
        left_layout.addLayout(row)

        row = QHBoxLayout()
        self.save_project_button = button(
            "Save Project",
            "settings",
            "Save the project file (.anisa.json): parameters, settings and references to the\n"
            "data files (Ctrl+S)",
            lambda: self.save_project(),
        )
        self.reset_button = button(
            "Reset to Defaults",
            "revert",
            "Reset the populations and calculation settings to their defaults (the data stay)",
            self.reset_to_defaults,
        )
        row.addWidget(self.save_project_button, 1)
        row.addWidget(self.reset_button, 1)
        left_layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Passes:"))
        self.mc_passes = QSpinBox()
        self.mc_passes.setRange(2, 1000)
        self.mc_passes.setValue(10)
        self.mc_passes.setToolTip("Number of Monte-Carlo refits of re-drawn data")
        row.addWidget(self.mc_passes)
        row.addWidget(QLabel("cores:"))
        self.mc_cores = QSpinBox()
        self.mc_cores.setRange(0, max(1, os.cpu_count() or 1))
        self.mc_cores.setSpecialValueText("auto")
        self.mc_cores.setToolTip("Worker processes for the Monte-Carlo refits; auto = one per CPU")
        row.addWidget(self.mc_cores)
        self.uncertainty_button = button(
            "Calc. Uncertainty (MC)",
            "analysis",
            "Estimate the parameter errors by refitting data re-drawn within their\n"
            "uncertainties ('Passes' refits). Click again while it runs to cancel.",
            self._uncertainty_button_clicked,
        )
        row.addWidget(self.uncertainty_button, 1)
        left_layout.addLayout(row)
        for spin in (self.mc_passes, self.mc_cores):
            spin.setKeyboardTracking(False)

        progress_row = QHBoxLayout()
        self.progress_label = QLabel("")
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(14)
        self.progress.setTextVisible(False)
        progress_row.addWidget(self.progress_label, 1)
        progress_row.addWidget(self.progress)
        self.progress_widgets = (self.progress_label, self.progress)
        for widget in self.progress_widgets:
            widget.setVisible(False)
        left_layout.addLayout(progress_row)
        # the control column scrolls when the window is short, as pyIrena's panels do
        left_scroll = QScrollArea()
        left_scroll.setWidget(left)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(left.minimumWidth() + 16)
        splitter.addWidget(left_scroll)

        self.tabs = QTabWidget()
        export_folder = lambda: self.state.folder("results")  # noqa: E731
        self.iq_plot = IQPlotWidget(export_folder=export_folder)
        self.orientation_plot = OrientationPlotWidget(export_folder=export_folder)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = self.log_view.font()
        font.setFamilies(["Menlo", "Consolas", "DejaVu Sans Mono", "monospace"])
        font.setStyleHint(font.StyleHint.Monospace)
        self.log_view.setFont(font)
        self.anisotropy_tab = AnisotropyTab(self.model.scans)
        self.tabs.addTab(self.iq_plot, "I(Q)")
        self.tabs.addTab(self.anisotropy_tab, "Anisotropy")
        self.tabs.addTab(self.orientation_plot, "Orientation")
        self.tabs.addTab(self.log_view, "Log")
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([580, 900])
        self.splitter = splitter

        self.status_label = QLabel("")
        self.calc_label = QLabel("")
        self.calc_bar = QProgressBar()  # indeterminate: shown while anything is (re)calculated
        self.calc_bar.setRange(0, 0)
        self.calc_bar.setTextVisible(False)
        self.calc_bar.setFixedSize(90, 12)
        self.calc_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.calc_label)
        self.statusBar().addPermanentWidget(self.calc_bar)
        self.statusBar().addPermanentWidget(self.status_label)

        # -- wiring ------------------------------------------------------------------------
        self.directions_panel.changed.connect(self._on_edit)
        self.directions_panel.structure_changed.connect(self._on_structure_changed)
        self.directions_panel.current_changed.connect(self._on_direction_selected)
        self.directions_panel.add_requested.connect(self.add_data_dialog)
        self.populations_panel.changed.connect(self._on_edit)
        self.populations_panel.structure_changed.connect(self._on_structure_changed)
        self.populations_panel.current_changed.connect(self._on_population_selected)
        self.settings_panel.changed.connect(self._on_edit)
        self.show_populations.toggled.connect(lambda _checked: self._refresh_plots())
        self.auto_update.toggled.connect(self._auto_update_toggled)
        self.no_limits.toggled.connect(self._no_limits_toggled)
        self.iq_plot.cursors_applied.connect(self._apply_cursor_range)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.anisotropy_tab.changed.connect(self._scans_edited)
        self.anisotropy_tab.selection_changed.connect(self._schedule_anisotropy)

    def _files_toggled(self, expanded: bool) -> None:
        self.file_browser.setVisible(expanded)
        if expanded:
            self.file_browser.refresh()
        title_height = self.files_box.fontMetrics().height() + 14
        self.files_box.setMaximumHeight(16777215 if expanded else title_height)

    def _settings_toggled(self, expanded: bool) -> None:
        """Show or hide the settings; collapsed, the box shrinks to its title."""
        self.settings_panel.setVisible(expanded)
        title_height = self.settings_box.fontMetrics().height() + 14
        self.settings_box.setMaximumHeight(16777215 if expanded else title_height)

    def _action(self, menu, text, slot, shortcut=None, tip=None) -> QAction:
        """A menu entry. ``shortcut`` is preferably a ``QKeySequence.StandardKey`` (the right
        key on every platform, e.g. Cmd+S on macOS), as pyIrena's ``shortcuts`` module does."""
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcuts(QKeySequence.keyBindings(shortcut)) if isinstance(
                shortcut, QKeySequence.StandardKey
            ) else action.setShortcut(QKeySequence(shortcut))
        if tip:
            action.setStatusTip(tip)
        action.triggered.connect(lambda _checked=False: slot())
        menu.addAction(action)
        return action

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        keys = QKeySequence.StandardKey
        self._action(file_menu, "&New project", self.new_project, keys.New)
        self._action(file_menu, "&Open project…", self.open_project_dialog, keys.Open)
        self.recent_menu = file_menu.addMenu("Open &recent")
        self._action(file_menu, "&Save project", self.save_project, keys.Save)
        self._action(file_menu, "Save project &as…", lambda: self.save_project(True), keys.SaveAs)
        self._action(
            file_menu,
            "Store &results in file (HDF5)…",
            self.save_results_dialog,
            tip="One file with the data, model curves, parameters and errors of all directions",
        )
        self._action(
            file_menu,
            "Export &Bernardyn package…",
            self.export_bernardyn_dialog,
            tip="Data and model curves of all directions as a Bernardyn graph package",
        )
        file_menu.addSeparator()
        self._action(file_menu, "Add &data files…", self.add_data_dialog, "Ctrl+D")
        self._action(
            file_menu,
            "Create &demo data…",
            self.create_demo_dialog,
            tip="Write synthetic multi-direction data with known parameters and open it",
        )
        test_menu = file_menu.addMenu("Create &test system")
        test_menu.setToolTip("Synthetic data with known parameters, from simple to complicated")
        for name in testsets.list_systems():
            title = testsets.make_system(name).title
            self._action(
                test_menu,
                f"{name}: {title}",
                lambda _checked=False, n=name: self.create_test_system_dialog(n),
                tip="Write the data, the truth and a perturbed start (see TRUTH.txt) and open it",
            )
        file_menu.addSeparator()
        quit_action = self._action(file_menu, "&Quit", self.close, keys.Quit)
        quit_action.setMenuRole(QAction.MenuRole.QuitRole)
        model_menu = bar.addMenu("&Model")
        self._action(model_menu, "&Graph Model", self.calculate, "Ctrl+R")
        self._action(model_menu, "&Fit", self.start_fit)
        self._action(model_menu, "Fix &limits", self.fix_limits)
        self._action(model_menu, "&Revert back", self.revert_fit)
        self._action(model_menu, "Calc. &Uncertainty (MC)", self.start_uncertainty)
        self._action(model_menu, "Reset to &Defaults", self.reset_to_defaults)
        help_menu = bar.addMenu("&Help")
        self._action(help_menu, "Anisa &Help", self._open_docs, keys.HelpContents)
        self._action(help_menu, "&Parameters and Igor names", lambda: self._open_docs("parameters"))
        about = self._action(help_menu, "&About Anisa", self._about)
        about.setMenuRole(QAction.MenuRole.AboutRole)  # the application menu on macOS
        self._rebuild_recent_menu()
        try:  # Close (Cmd+W / Ctrl+W), as every pyIrena window (pyirena.gui.shortcuts)
            from pyirena.gui.shortcuts import install_standard_shortcuts

            install_standard_shortcuts(self, close=True)
        except Exception:  # a convenience only
            log.debug("standard shortcuts unavailable", exc_info=True)

    def _enable_drops(self) -> None:
        try:
            from pyirena.gui.file_drop import enable_file_drop

            enable_file_drop(self.directions_panel.table, self.add_data_files)
            enable_file_drop(self.iq_plot, self.add_data_files)
        except Exception:  # drag and drop is a convenience only
            log.debug("drag and drop unavailable", exc_info=True)

    def _restore_window_state(self) -> None:
        """Restore the window layout and the session choices of the previous run (best effort).

        As pyIrena's ``install_window_state`` (review G24), the saved geometry is used only if
        the window lands on a screen that still exists, and holding Shift at start-up opens
        the default layout. The two display check boxes, *No limits?* and the active tab come
        back too (review G23). Everything is kept in ``~/.anisa/state.json`` (decision D5).
        """
        data = self.state.data
        try:
            shift = QApplication.queryKeyboardModifiers() & Qt.KeyboardModifier.ShiftModifier
            geometry = data.get("window_geometry")
            if geometry and not shift:
                self.restoreGeometry(QByteArray.fromBase64(geometry.encode("ascii")))
                if not self._on_a_screen():
                    self.resize(1480, 900)
                    self.move(QApplication.primaryScreen().availableGeometry().topLeft())
            sizes = data.get("splitter_sizes")
            if (
                not shift
                and isinstance(sizes, list)
                and len(sizes) == 2
                and all(isinstance(n, int) for n in sizes)
            ):
                self.splitter.setSizes(sizes)
        except Exception:  # remembering the layout is a convenience only
            log.debug("could not restore the window layout", exc_info=True)
        for key, box in (
            ("auto_update", self.auto_update),
            ("show_populations", self.show_populations),
            ("no_limits", self.no_limits),
        ):
            if isinstance(data.get(key), bool):
                box.setChecked(data[key])
        tab = data.get("tab")
        if isinstance(tab, int) and 0 <= tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)

    def _on_a_screen(self) -> bool:
        frame = self.frameGeometry()
        return any(
            screen.availableGeometry().intersects(frame) for screen in QApplication.screens()
        )

    def _reopen_last_project(self) -> None:
        """Open the most recent project, as Bernardyn reopens its last workspace (G23)."""
        if self.state.data.get("reopen_last_project", True) is False:
            return
        recent = [p for p in self.state.recent_projects() if Path(p).is_file()]
        if recent:
            QTimer.singleShot(0, lambda: self.open_project(recent[0]) if not self.dirty else None)

    def _save_window_state(self) -> None:
        try:
            data = self.state.data
            data["window_geometry"] = bytes(self.saveGeometry().toBase64()).decode("ascii")
            data["splitter_sizes"] = [int(n) for n in self.splitter.sizes()]
            data["auto_update"] = self.auto_update.isChecked()
            data["show_populations"] = self.show_populations.isChecked()
            data["no_limits"] = self.no_limits.isChecked()
            data["tab"] = int(self.tabs.currentIndex())
            self.state.save()
        except Exception:
            log.debug("could not save the window layout", exc_info=True)

    # ==========================================================================================
    # helpers
    # ==========================================================================================

    def log(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {text}")

    def _update_title(self) -> None:
        name = self.project_path.name if self.project_path else "untitled"
        self.setWindowTitle(f"Anisa {anisa.__version__} — {name}{'*' if self.dirty else ''}")

    def _set_dirty(self, dirty: bool = True) -> None:
        self.dirty = dirty
        self._update_title()

    def _reap_threads(self) -> None:
        """Forget threads that have fully stopped (never from inside their own signal)."""
        self._threads = [t for t in self._threads if t.isRunning()]

    def _busy(self) -> bool:
        """A fit or Monte-Carlo job is in progress. Explicit state, cleared by the job's own
        ``finished`` handler: ``QThread.isRunning`` is still False between creating a thread and
        starting it, and still True while ``finished`` is being delivered."""
        return self._fit_thread is not None or self._mc_thread is not None

    def _refuse_while_busy(self, action: str) -> bool:
        """True (and a status message) if a fit or Monte-Carlo job runs. Used by every action
        that would change or replace the model under the job (review 2026-12-24, L2: they
        returned without a word)."""
        if not self._busy():
            return False
        job = "fit" if self._fit_thread is not None else "Monte-Carlo run"
        self.statusBar().showMessage(
            f"Cannot {action} while the {job} runs: wait for it, or press Cancel", 6000
        )
        return True

    def _selected_direction(self) -> int:
        return self.directions_panel.current_index()

    def _selected_population(self) -> int:
        return self.populations_panel.current_index()

    def _default_q(self) -> np.ndarray:
        low, high = DEFAULT_Q_RANGE
        qs = [
            np.asarray(d.q)[np.asarray(d.q) > 0] for d in self.model.directions if d.q is not None
        ]
        qs = [q for q in qs if q.size]
        if qs:
            low, high = min(q.min() for q in qs), max(q.max() for q in qs)
        return np.geomspace(low, high, 240)

    def _q_list(self) -> list[np.ndarray]:
        default = self._default_q()
        return [d.q if d.q is not None else default for d in self.model.directions]

    def _show_message(self, title: str, text: str, icon=QMessageBox.Icon.Warning) -> None:
        box = QMessageBox(icon, title, text, QMessageBox.StandardButton.Ok, self)
        box.exec()

    # ==========================================================================================
    # reacting to edits
    # ==========================================================================================

    def _on_edit(self, recalc: bool) -> None:
        self._set_dirty()
        if recalc:
            self._remove_graph_note()  # the fitted values it shows no longer apply
        self._sync_cursors()
        self.populations_panel.set_formula(self.model.settings.formula)
        if recalc:
            self._revision += 1
            self._clear_errors()
            self._refresh_buttons()
            self._schedule_calculation()
            self._schedule_anisotropy()

    def _on_structure_changed(self) -> None:
        self._set_dirty()
        self._revision += 1
        self._generation += 1
        self.last_fit = None
        self._show_fit_results(None)
        # The old result is paired with the directions by index: after a removal or a
        # duplication it belongs to other directions (review 2026-12-24, H2).
        self.last_result = None
        self.last_stats = None
        self._clear_errors()
        self._refresh_buttons()
        self._update_status()
        self._refresh_plots()
        self._schedule_calculation()
        self._schedule_anisotropy()

    def _on_direction_selected(self, index: int) -> None:
        self._sync_cursors(index)
        self._show_background_error()
        self._refresh_plots()

    def _sync_cursors(self, index: int | None = None) -> None:
        """Put the cursors on the Q range of direction ``index`` (default: the selected one).
        Called on selection and after every edit, so a Q min / Q max typed in the table moves
        the cursors, as pyIrena couples its range fields and cursors (review G27)."""
        index = self._selected_direction() if index is None else index
        if 0 <= index < len(self.model.directions):
            d = self.model.directions[index]
            # each limit on its own: a range with only Q min (or only Q max) set is still shown
            low, high = d.q_min, d.q_max
            q = np.asarray(d.q, dtype=float) if d.q is not None else np.empty(0)
            q = q[np.isfinite(q) & (q > 0)]
            if q.size:
                low = low if low is not None else q.min() * 1.2
                high = high if high is not None else q.max() / 1.2
            self.iq_plot.set_cursors(low, high)

    def _on_population_selected(self, _index: int) -> None:
        self._refresh_plots()

    def _auto_update_toggled(self, checked: bool) -> None:
        if checked:
            self.calculate()

    def _apply_cursor_range(self, q_min: float, q_max: float) -> None:
        if self._busy():  # the fit result would be applied to a model with another Q range
            self.statusBar().showMessage("The Q range cannot be changed while a fit runs", 4000)
            return
        if not q_min < q_max:
            self.statusBar().showMessage("Q min must be below Q max", 4000)
            return
        index = self._selected_direction()
        if not 0 <= index < len(self.model.directions):
            self.statusBar().showMessage("Select a direction in the table first", 4000)
            return
        d = self.model.directions[index]
        d.q_min, d.q_max = float(q_min), float(q_max)
        self.directions_panel.rebuild()
        self._on_edit(True)

    def _clear_errors(self) -> None:
        for editor in self.populations_panel.editors:
            editor.set_errors({})
            editor.mark_pinned({})
        self._background_errors = {}
        self._show_background_error()

    def _show_background_error(self) -> None:
        """Error of the selected direction's fitted background (review G31)."""
        std, side, source = self._background_errors.get(self._selected_direction(), (None, "", ""))
        self.directions_panel.set_background_error(std, side, source)

    # ==========================================================================================
    # refreshing the display
    # ==========================================================================================

    def _refresh_all(self) -> None:
        self.directions_panel.set_directions(self.model.directions)
        self.populations_panel.set_formula(self.model.settings.formula)
        self.populations_panel.set_populations(self.model.populations)
        self.settings_panel.set_settings(self.model.settings)
        self.anisotropy_tab.set_scans(self.model.scans)
        self._refresh_buttons()
        self._refresh_plots()

    def _refresh_buttons(self) -> None:
        """Enable what applies now. While a fit (or Monte-Carlo run) runs, its own button is a
        red *Cancel*, as in pyIrena (``FitController``); everything that would change the model
        under it is disabled. Only the editing boxes are disabled, never ``self.left``: Qt
        disables every child of a disabled widget (review 2026-12-24, H1)."""
        busy = self._busy()
        fitting, sampling = self._fit_thread is not None, self._mc_thread is not None
        self._set_cancel_look(self.fit_button, "Fit", "primary", fitting)
        self._set_cancel_look(
            self.uncertainty_button, "Calc. Uncertainty (MC)", "analysis", sampling
        )
        self.fit_button.setEnabled((not busy or fitting) and not self._cancelling)
        self.uncertainty_button.setEnabled(
            (sampling and not self._cancelling) or (not busy and self._fit_is_current())
        )
        for widget in (
            self.calculate_button,
            self.fix_limits_button,
            self.no_limits,
            self.load_setup_button,
            self.save_results_button,
            self.reset_button,
            self.mc_passes,
            self.mc_cores,
        ):
            widget.setEnabled(not busy)
        self.fix_limits_button.setEnabled(not busy and not self.no_limits.isChecked())
        self.revert_button.setEnabled(not busy and self.last_fit is not None)
        self.results_to_graph_button.setEnabled(self._fit_is_current())
        for box in (self.files_box, self.directions_box, self.settings_box, self.populations_box):
            box.setEnabled(not busy)
        for widget in self.progress_widgets:
            widget.setVisible(busy)

    @staticmethod
    def _set_cancel_look(widget: QPushButton, text: str, role: str, running: bool) -> None:
        if running and widget.text() not in ("Cancel", "Cancelling…"):
            widget.setText("Cancel")
            set_button_role(widget, "stop")
        elif not running and widget.text() != text:
            widget.setText(text)
            set_button_role(widget, role)

    def _refresh_plots(self) -> None:
        self.iq_plot.update_plot(
            self.model,
            self.last_result,
            selected_direction=self._selected_direction(),
            selected_population=self._selected_population(),
            show_populations=self.show_populations.isChecked(),
        )
        self.orientation_plot.update_plot(self.model, self._selected_population())

    def _update_status(self) -> None:
        stats = self.last_stats
        parts = []
        if stats is not None and stats.n_points:
            parts.append(f"χ²/N = {stats.reduced:.4g}  ({stats.n_points} points)")
        if self.last_result is not None and len(self.last_result.surface_areas):
            parts.append(f"surface area {self.last_result.total_surface_area:.4g} cm²/cm³")
        text = "   |   ".join(parts)
        self.status_label.setText(text)
        self.iq_plot.status.setText(text)
        if stats is not None and stats.n_points:
            lines = [
                f"{self.model.directions[i].label or f'Dir {i + 1}'}: χ²/N = {stats.direction_reduced(i):.4g}"
                for i, n in enumerate(stats.direction_points)
                if n
            ]
            self.status_label.setToolTip("\n".join(lines))

    # ==========================================================================================
    # calculation
    # ==========================================================================================

    def _calculating(self) -> bool:
        """True while a model or scan calculation runs or is waiting to start."""
        return (
            self._calc_thread is not None
            or self._aniso_thread is not None
            or self._calc_timer.isActive()
            or self._aniso_timer.isActive()
            or self._calc_pending
            or self._aniso_pending
        )

    def _update_calc_indicator(self) -> None:
        """Status-bar cue: a moving bar while calculating, then how long the last update took.

        Without it a fast model gives no sign that the plot is current, and a slow one (many
        directions, large grids) no sign that it is still working.
        """
        self.calc_label.setToolTip("")  # set again below where the state has details
        if self._calculating():
            self.calc_bar.setVisible(True)
            self.calc_label.setStyleSheet("")
            self.calc_label.setText("Calculating…")
        elif self._calc_error is not None and not self._out_of_date:
            self.calc_bar.setVisible(False)
            self.calc_label.setStyleSheet(f"color: {WARNING_TEXT}; font-weight: bold;")
            self.calc_label.setText("Calculation failed (see Log)")
            self.calc_label.setToolTip(self._calc_error)
        elif self._out_of_date:
            self.calc_bar.setVisible(False)
            self.calc_label.setStyleSheet(f"color: {WARNING_TEXT}; font-weight: bold;")
            self.calc_label.setText("model out of date: press Calculate")
        elif self._capped and self.last_result is not None:
            # A resolution cap bound: the curve is shown, but must not look converged.
            self.calc_bar.setVisible(False)
            self.calc_label.setStyleSheet(f"color: {WARNING_TEXT}; font-weight: bold;")
            seconds = self._calc_seconds
            took = "" if seconds is None else f", {seconds:.2f} s"
            self.calc_label.setText(f"Up to date, reduced accuracy{took} (see Log)")
            self.calc_label.setToolTip("\n".join(self._capped))
        else:
            self.calc_bar.setVisible(False)
            self.calc_label.setStyleSheet("")
            seconds = self._calc_seconds
            self.calc_label.setText("" if seconds is None else f"Up to date ({seconds:.2f} s)")

    def _schedule_calculation(self) -> None:
        if self.auto_update.isChecked():
            self._out_of_date = False
            self._calc_timer.start()
        else:
            self._out_of_date = True
        self._update_calc_indicator()

    def calculate(self) -> None:
        """Calculate the model along every direction (in a worker thread)."""
        self._calc_timer.stop()
        if self._closing:
            return
        # Explicit busy state, never isRunning(): between the end of run() and the delivery of
        # finished a second thread could start, and the first one's handler would clear it.
        if self._calc_thread is not None:
            self._calc_pending = True
            return
        self._reap_threads()
        self._out_of_date = False
        self._calc_started = time.perf_counter()
        snapshot = copy.deepcopy(self.model)
        thread = TaskThread(calculation_job(snapshot, self.engine, self._q_list()))
        generation = self._generation
        thread.done.connect(lambda output, g=generation: self._calculation_done(output, g))
        thread.failed.connect(lambda message, g=generation: self._calculation_failed(message, g))
        thread.finished.connect(self._calculation_finished)
        self._calc_thread = thread
        self._threads.append(thread)
        thread.start()
        self._update_calc_indicator()

    def _calculation_done(self, output: CalcOutput, generation: int) -> None:
        if self._closing:
            return
        # Another model (new, open, structure change) since the job started: its result
        # belongs to that model, never show it; recalculate (review 2026-12-24, M5).
        if generation != self._generation:
            self._calc_pending = True
            return
        self.last_result = output.result
        self.last_stats = output.statistics
        self._calc_error = None
        self._calc_seconds = time.perf_counter() - self._calc_started
        self._capped = list(output.result.warnings)
        self._log_accuracy_warnings(self._capped)
        self._update_status()
        self._refresh_plots()
        self.directions_panel.refresh_row_values()

    def _log_accuracy_warnings(self, messages: list[str]) -> None:
        """Write resolution-cap warnings to the Log, each once per project (review 2026-12-24,
        H3: in a worker thread they would only reach a console nobody sees)."""
        for message in messages:
            if message not in self._logged_warnings:
                self._logged_warnings.add(message)
                self.log(f"Reduced accuracy: {message}")

    def _calculation_failed(self, message: str, generation: int | None = None) -> None:
        if self._closing:
            return
        self.log(f"Calculation failed: {message}")
        if generation is not None and generation != self._generation:
            self._calc_pending = True  # failed for an older model: try the current one
            return
        # The previous curves and chi-squared belong to parameters that no longer apply: take
        # them off the screen, and say so in the indicator (review 2026-12-24, L6).
        self.last_result = None
        self.last_stats = None
        self._capped = []
        self._calc_seconds = None
        self._calc_error = message
        self._update_status()
        self.status_label.setText(f"calculation failed: {message}")
        self._refresh_plots()

    def _calculation_finished(self) -> None:
        # The thread object stays in self._threads: dropping the last reference inside its own
        # finished signal would destroy a QThread that is still shutting down. _reap_threads()
        # prunes it later.
        if self.sender() is not None and self.sender() is not self._calc_thread:
            return  # a late signal of an older thread
        self._calc_thread = None
        if self._closing:
            return
        if self._calc_pending:
            # A calculation was asked for while this one ran (or this result belonged to
            # another model): run it now. Not through _schedule_calculation, which respects
            # "Update automatically" and would leave an explicit request undone.
            self._calc_pending = False
            self.calculate()
        self._update_calc_indicator()

    # ==========================================================================================
    # anisotropy scans
    # ==========================================================================================

    def _anisotropy_visible(self) -> bool:
        return self.tabs.currentWidget() is self.anisotropy_tab

    def _tab_changed(self, _index: int) -> None:
        if self._anisotropy_visible() and self._aniso_stale:
            self.calculate_anisotropy()

    def _scans_edited(self) -> None:
        self._set_dirty()
        self._schedule_anisotropy()

    def _schedule_anisotropy(self) -> None:
        """The scan result is out of date; recompute now if the tab is showing, else on demand."""
        self._aniso_stale = True
        if self._anisotropy_visible():
            self._aniso_timer.start()
        self._update_calc_indicator()

    def _ensure_default_scan(self) -> None:
        """Offer a first scan once there are data: three Q values across the measured range."""
        if not self.model.scans and any(d.q is not None for d in self.model.directions):
            was_dirty = self.dirty
            self.anisotropy_tab.add_scan(default_q_values(self.model))
            self._set_dirty(was_dirty)  # an automatic scan is not a user edit

    def calculate_anisotropy(self) -> None:
        """Calculate the selected scan (worker thread)."""
        self._aniso_timer.stop()
        if self._closing:
            return
        scan = self.anisotropy_tab.current_scan()
        if scan is None:
            self._aniso_stale = False
            self.anisotropy_tab.update_result(None, self.model)
            return
        if self._aniso_thread is not None:
            self._aniso_pending = True
            return
        self._reap_threads()
        self._aniso_stale = False
        thread = TaskThread(
            anisotropy_job(copy.deepcopy(self.model), copy.deepcopy(scan), self.engine)
        )
        generation = self._generation
        thread.done.connect(lambda result, g=generation: self._anisotropy_done(result, g))
        thread.failed.connect(self._anisotropy_failed)
        thread.finished.connect(self._anisotropy_finished)
        self._aniso_thread = thread
        self._threads.append(thread)
        thread.start()
        self._update_calc_indicator()

    def _anisotropy_done(self, result, generation: int) -> None:
        if self._closing:
            return
        if generation != self._generation:  # computed for another model
            self._aniso_pending = True
            return
        self._log_accuracy_warnings(result.warnings)
        self.anisotropy_tab.update_result(result, self.model)

    def _anisotropy_failed(self, message: str) -> None:
        self.log(f"Anisotropy calculation failed: {message}")
        self.anisotropy_tab.message.setText(f"calculation failed: {message}")

    def _anisotropy_finished(self) -> None:
        self._aniso_thread = None
        if self._closing:
            return
        if self._aniso_pending:
            self._aniso_pending = False
            self._schedule_anisotropy()
        self._update_calc_indicator()

    # ==========================================================================================
    # fit, revert, uncertainty
    # ==========================================================================================

    def _have_data(self) -> bool:
        return any(d.use and d.fit_mask().any() for d in self.model.directions)

    def _fit_button_clicked(self) -> None:
        """*Fit*, or *Cancel* while the fit runs (pyIrena's fit button, review G19)."""
        if self._fit_thread is not None:
            self._cancel_running()
        else:
            self.start_fit()

    def _uncertainty_button_clicked(self) -> None:
        if self._mc_thread is not None:
            self._cancel_running()
        else:
            self.start_uncertainty()

    def fix_limits(self) -> None:
        """pyIrena's *Fix limits?*: limits 0.2× … 5× the value for every parameter marked for
        fitting (``anisa.core.fitting.suggested_limits``)."""
        if self._refuse_while_busy("change the limits"):
            return
        flagged = [
            (spec, path, pop.get_parameter(path))
            for pop in self.model.populations
            for path, spec in pop.fit_specs.items()
            if spec.fit and path in pop.parameter_paths()
        ] + [
            (d.fit_specs["background"], "background", float(d.background))
            for d in self.model.directions
            if "background" in d.fit_specs and d.fit_specs["background"].fit
        ]
        changed = 0
        for spec, path, value in flagged:
            limits = suggested_limits(path, value)
            if limits is not None:
                spec.min, spec.max = limits
                changed += 1
        self.populations_panel.refresh()
        self._set_dirty()
        self.iq_plot.set_status(f"Fixed the fit limits of {changed} parameter(s).", "success")

    def _no_limits_toggled(self, checked: bool) -> None:
        self.populations_panel.set_limits_visible(not checked)
        self._refresh_buttons()

    def reset_to_defaults(self) -> None:
        """pyIrena's *Reset to Defaults*: one default population and default calculation
        settings; the directions and their data stay."""
        if self._refuse_while_busy("reset"):
            return
        if not self._confirm(
            "Reset to defaults",
            "Replace all populations by one default population and reset the calculation "
            "settings? The directions and their data stay.",
        ):
            return
        self.model.populations[:] = [Population(name="Population 1")]
        self.model.settings = CalcSettings()
        self.settings_panel.set_settings(self.model.settings)
        self.populations_panel.set_populations(self.model.populations)
        self.log("Reset the populations and calculation settings to their defaults")
        self._on_structure_changed()

    def _confirm(self, title: str, text: str) -> bool:
        box = QMessageBox(
            QMessageBox.Icon.Question,
            title,
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            self,
        )
        return box.exec() == QMessageBox.StandardButton.Yes

    def start_fit(self) -> None:
        if self._refuse_while_busy("start a fit"):
            return
        if not active_parameters(self.model):
            self._show_message(
                "Nothing to fit",
                "No parameter is marked for fitting.\n\nTick 'Fit?' next to the parameters to "
                "vary (and set their limits) in the populations, or 'Fit bkg' for a background.",
                QMessageBox.Icon.Information,
            )
            return
        if not self._have_data():
            self._show_message(
                "No data",
                "There are no data to fit: add data files (Add data…), and make sure the "
                "directions are marked 'Use' with a Q range that contains points.",
                QMessageBox.Icon.Information,
            )
            return
        self._reap_threads()
        snapshot = copy.deepcopy(self.model)
        use_limits = not self.no_limits.isChecked()
        thread = TaskThread(fit_job(snapshot, self.engine, use_limits=use_limits))
        thread.progress.connect(self._fit_progress)
        thread.done.connect(self._fit_done)
        thread.failed.connect(self._fit_failed)
        thread.finished.connect(self._fit_finished)
        self._fit_thread = thread
        self._threads.append(thread)
        self.progress.setRange(0, 0)
        self.progress_label.setText("Fitting…")
        self.iq_plot.set_status("Fitting…", "working")
        self.log("Fit started" + ("" if use_limits else " (no limits)"))
        self._refresh_buttons()
        thread.start()

    def _fit_progress(self, n_evaluations: int, reduced_chi: float) -> None:
        if self._cancelling:  # keep "Cancelling…" (review G11)
            return
        self.progress_label.setText(
            f"Fitting…  {n_evaluations} evaluations,  χ²/dof = {reduced_chi:.4g}"
        )

    def _fit_done(self, result: FitResult) -> None:
        if self._closing:
            return
        parameters = [p.parameter for p in result.parameters]
        apply_values(self.model, parameters, result.values())
        self.last_fit = result
        self._revision += 1
        self._fit_revision = self._revision
        self.log(result.report([d.label for d in self.model.directions]))
        self.populations_panel.refresh()
        self.directions_panel.refresh_row_values()
        self._show_errors(result)
        self._set_dirty()
        self.calculate()
        self._schedule_anisotropy()
        self._show_fit_results(result)

    def _show_fit_results(self, result: FitResult | None) -> None:
        """The *Fit Results* box and the coloured status under the graph (pyIrena, review
        G22): they stay until the next fit, a revert or a structure change. The status
        carries pyIrena's quality suffix (sigma scale, largest misfit)."""
        self._remove_graph_note()  # it described the previous fit
        if result is None:
            for label in (self.chi2_label, self.rchi2_label, self.dof_label):
                label.setText("—")
            self.iq_plot.set_status("")
            return
        self.chi2_label.setText(f"{result.chi_squared:.5g}")
        self.rchi2_label.setText(f"{result.reduced_chi_squared:.4g}")
        self.dof_label.setText(str(result.degrees_of_freedom))
        suffix = ""
        if result.quality is not None:
            from pyirena.gui.quality_display import quality_suffix

            suffix = quality_suffix(result.quality, include_cormap=False)
        if result.cancelled:
            state, style = "Fit cancelled (best parameters so far)", "warning"
        elif result.success:
            state, style = "Fit converged", "success"
        else:
            state, style = f"Fit NOT converged ({result.message})", "warning"
        pinned = [p.parameter.label for p in result.parameters if p.at_lower or p.at_upper]
        if pinned:
            style = "warning"
            suffix += f" | at a limit: {', '.join(pinned)}"
        self.iq_plot.set_status(
            f"{state}: χ²/dof = {result.reduced_chi_squared:.4g}{suffix}", style
        )

    # -- reports (review G32) ----------------------------------------------------------------

    def report_text(self) -> str:
        """Markdown report of the model, with the last fit if it still describes the model."""
        from anisa.core.report import markdown_report

        title = self.project_path.name if self.project_path else ""
        return markdown_report(
            self.model,
            fit=self.last_fit if self._fit_is_current() else None,
            statistics=self.last_stats,
            warnings=self._capped,
            title=title,
        )

    def copy_results(self) -> None:
        from pyirena.gui.report_buttons import copy_report

        copy_report(self, self.report_text(), lambda text: self.iq_plot.set_status(text, "success"))

    def save_report(self) -> None:
        from pyirena.gui.report_buttons import save_report

        mods = QApplication.keyboardModifiers()
        figure = bool(
            mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        )
        stem = self.project_path.name.removesuffix(PROJECT_SUFFIX) if self.project_path else "anisa"
        save_report(
            self,
            self.report_text(),
            f"{stem}_report",
            self.state.folder("results"),
            lambda text: self.iq_plot.set_status(text, "success"),
            image_widget=self.iq_plot.graphics if figure else None,
        )

    def results_to_graph(self) -> None:
        """pyIrena's *Results to graph*: the fitted parameters as a note on the I(Q) plot."""
        from pyirena.gui.sas_plot import add_plot_annotation

        from anisa.core.report import graph_annotation

        self._remove_graph_note()
        if not self._fit_is_current():
            return
        self._graph_note = add_plot_annotation(
            self.iq_plot.main, graph_annotation(self.last_fit), "lower_left"
        )

    def _remove_graph_note(self) -> None:
        note = getattr(self, "_graph_note", None)
        if note is not None:
            self.iq_plot.main.removeItem(note)
            self._graph_note = None

    def _fit_failed(self, message: str) -> None:
        self.log(f"Fit failed: {message}")
        self.iq_plot.set_status(f"Fit failed: {message}", "error")
        self._show_message("Fit failed", message)

    def _fit_finished(self) -> None:
        self._fit_thread = None
        self._cancelling = False
        if not self._closing:
            self._refresh_buttons()

    def _mc_finished(self) -> None:
        self._mc_thread = None
        self._cancelling = False
        if not self._closing:
            self._refresh_buttons()

    def _show_errors(self, result: FitResult, monte_carlo: MonteCarloResult | None = None) -> None:
        """Show the parameter errors next to the fitted values."""
        per_population: dict[int, dict[str, float]] = {}
        for k, p in enumerate(result.parameters):
            if p.parameter.owner != "population":
                continue
            std = monte_carlo.std[k] if monte_carlo is not None else p.std
            per_population.setdefault(p.parameter.index, {})[p.parameter.path] = float(std)
        source = "Monte Carlo" if monte_carlo is not None else "from the fit covariance"
        self._background_errors = {}
        for k, p in enumerate(result.parameters):
            if p.parameter.owner == "direction":
                std = monte_carlo.std[k] if monte_carlo is not None else p.std
                side = "lower" if p.at_lower else ("upper" if p.at_upper else "")
                self._background_errors[p.parameter.index] = (float(std), side, source)
        self._show_background_error()
        pinned: dict[int, dict[str, str]] = {}
        for p in result.parameters:
            if p.parameter.owner == "population" and (p.at_lower or p.at_upper):
                side = "lower" if p.at_lower else "upper"
                pinned.setdefault(p.parameter.index, {})[p.parameter.path] = side
        for index, editor in enumerate(self.populations_panel.editors):
            editor.set_errors(per_population.get(index, {}), source)
            editor.mark_pinned(pinned.get(index, {}))

    def revert_fit(self) -> None:
        if self.last_fit is None or self._refuse_while_busy("revert the fit"):
            return
        revert(self.model, self.last_fit)
        self.last_fit = None
        self._show_fit_results(None)
        self._clear_errors()
        self.populations_panel.refresh()
        self.directions_panel.refresh_row_values()
        self._set_dirty()
        self._refresh_buttons()
        self.log("Reverted to the parameters before the fit")
        self.calculate()
        self._schedule_anisotropy()

    def start_uncertainty(self) -> None:
        if self.last_fit is None or self._refuse_while_busy("start an uncertainty run"):
            return
        if not self._fit_is_current():
            self._show_message(
                "Model changed",
                "The model changed since the fit. Run the fit again (or revert), then ask "
                "for the uncertainty.",
            )
            return
        runs = int(self.mc_passes.value())  # pyIrena's "Passes" box (review G18)
        workers = int(self.mc_cores.value()) or None
        self._reap_threads()
        thread = TaskThread(monte_carlo_job(self.model, self.last_fit, runs, workers=workers))
        thread.progress.connect(
            lambda done, total: (
                None
                if self._cancelling
                else self.progress_label.setText(f"Monte Carlo…  {done} / {int(total)} refits")
            )
        )
        thread.done.connect(self._uncertainty_done)
        thread.failed.connect(self._uncertainty_failed)
        thread.finished.connect(self._mc_finished)
        self._mc_thread = thread
        self._threads.append(thread)
        self.progress.setRange(0, 0)
        self.progress_label.setText("Monte Carlo…")
        self.log(f"Monte-Carlo uncertainty started ({runs} runs)")
        self._refresh_buttons()
        thread.start()

    def _uncertainty_failed(self, message: str) -> None:
        self.log(f"Uncertainty failed: {message}")
        self._show_message("Uncertainty failed", message)

    def _uncertainty_done(self, mc: MonteCarloResult) -> None:
        if self._closing or self.last_fit is None:
            return
        if len(mc.std) != len(self.last_fit.parameters):  # cannot happen since H5; never mislabel
            self.log("Monte Carlo result does not match the fit; ignored")
            return
        self.last_fit.monte_carlo = mc
        self._show_errors(self.last_fit, mc)
        self.log(
            f"Monte Carlo finished: {mc.values.shape[0]} of {mc.n_requested} runs succeeded\n"
            + self.last_fit.report([d.label for d in self.model.directions])
        )

    def _cancel_running(self) -> None:
        """Ask the running fit or Monte-Carlo run to stop; its button shows *Cancelling…*
        until it has (review G11)."""
        for thread, widget in (
            (self._fit_thread, self.fit_button),
            (self._mc_thread, self.uncertainty_button),
        ):
            if thread is not None:
                thread.cancel()
                widget.setText("Cancelling…")
                widget.setEnabled(False)
        self._cancelling = True
        self.progress_label.setText("Cancelling…")

    # ==========================================================================================
    # data and projects
    # ==========================================================================================

    def add_data_dialog(self) -> None:
        if self._refuse_while_busy("add data"):
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add data files", self.state.folder("data"), DATA_FILTER
        )
        if paths:
            self.add_data_files(paths)

    def add_data_files(self, paths: list[str]) -> None:
        """Load each file as a new direction (asks which curve if a file has several)."""
        if self._refuse_while_busy("add data"):
            return
        added = 0
        first_new = not any(d.q is not None for d in self.model.directions)
        text_options = None  # asked once for all text files of this batch
        for path in paths:
            try:
                curves = discover_curves(path)
                q_unit, error_fraction = "1/A", 0.05
                if curves and curves[0].variant == "text":
                    if text_options is None:
                        names = [Path(p).name for p in paths if _is_text_file(p)]
                        text_options = self._ask_text_options(names or [Path(path).name])
                    if text_options is False:
                        continue  # cancelled: skip the text files
                    q_unit, error_fraction = text_options
                internal = self._choose_curve(path, curves)
                if internal is False:
                    continue
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    direction = load_direction(
                        path,
                        internal_path=internal,
                        q_unit=q_unit,
                        error_fraction=error_fraction,
                    )
                for w in caught:
                    self.log(f"{Path(path).name}: {w.message}")
            except Exception as error:
                self.log(f"Could not load {path}: {error}")
                self._show_message("Could not load data", f"{Path(path).name}:\n{error}")
                continue
            self.directions_panel.append_direction(direction, notify=False)
            self.log(
                f"Loaded {Path(path).name}: {len(direction.q)} points, "
                f"Q {direction.q.min():.3g} – {direction.q.max():.3g} Å⁻¹. "
                "Set the angles α_Q, ω_Q of this direction in the table."
            )
            added += 1
        if added:
            self.directions_panel.rebuild()  # once for the whole batch (review G30)
            self.directions_panel.select_last()
            self.state.set_folder("data", paths[0])
            if self.file_browser.folder() != Path(self.state.folder("data")):
                self.file_browser.set_folder(self.state.folder("data"))  # follow the data
            if first_new:
                wavelength = find_wavelength(self.model.directions)
                if wavelength:
                    self.model.settings.wavelength = wavelength
                    self.settings_panel.refresh()
                self._reset_views()
            self._ensure_default_scan()
            self._on_structure_changed()

    def _ask_text_options(self, names: list[str]):
        """Q unit and missing-uncertainty fraction for text files: ``(q_unit, fraction)``, or
        ``False`` if cancelled. The last choice is the default next time."""
        saved = self.state.data.get("text_data")
        saved = saved if isinstance(saved, dict) else {}
        fraction = saved.get("error_fraction")
        dialog = TextOptionsDialog(
            names,
            q_unit=str(saved.get("q_unit", "1/A")),
            error_fraction=float(fraction) if isinstance(fraction, int | float) else 0.05,
            parent=self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return False
        q_unit, fraction = dialog.options()
        self.state.data["text_data"] = {"q_unit": q_unit, "error_fraction": fraction}
        self.state.save()
        return q_unit, fraction

    def _choose_curve(self, path: str, curves=None):
        """The ``internal_path`` to load: ``None`` for single-curve files, ``False`` if cancelled."""
        if curves is None:
            curves = discover_curves(path)
        if len(curves) <= 1:
            return None
        from pyirena.gui.data_loading import prompt_dataset_choice  # pyIrena's curve picker

        chosen = prompt_dataset_choice(
            self,
            Path(path).name,
            [{"path": c.internal_path, "name": c.display_name} for c in curves],
        )
        return False if chosen is None else chosen

    def _reset_views(self) -> None:
        from pyirena.gui.sas_plot import reset_user_view

        reset_user_view(self.iq_plot.main, self.iq_plot.resid)

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        box = QMessageBox(
            QMessageBox.Icon.Question,
            "Unsaved changes",
            "The project has unsaved changes.",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            self,
        )
        choice = box.exec()
        if choice == QMessageBox.StandardButton.Save:
            return self.save_project()
        return choice == QMessageBox.StandardButton.Discard

    def new_project(self) -> None:
        if self._refuse_while_busy("start a new project") or not self._confirm_discard():
            return
        self.model = AnisaModel(populations=[Population(name="Population 1")])
        self.project_path = None
        self.last_fit = None
        self.last_result = None
        self.last_stats = None
        self._generation += 1  # results of jobs still running belong to the old model
        self._revision += 1
        self._capped = []
        self._logged_warnings.clear()
        self.engine.clear_cache()
        self._set_dirty(False)
        self._refresh_all()
        self._clear_errors()
        self.calculate()
        self._schedule_anisotropy()

    def open_project_dialog(self) -> None:
        if self._refuse_while_busy("open a project"):
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", self.state.folder("project"), PROJECT_FILTER
        )
        if path:
            self.open_project(path)

    def open_project(self, path: str | Path) -> bool:
        if self._refuse_while_busy("open a project") or not self._confirm_discard():
            return False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                from_results = str(path).lower().endswith((".h5", ".hdf5"))
                model = load_results(path) if from_results else load_project(path)
        except (OSError, ValueError) as error:
            self.log(f"Could not open {path}: {error}")
            self._show_message("Could not open project", str(error))
            return False
        self.model = model
        self.project_path = None if from_results else Path(path).resolve()
        opened = Path(path).resolve()
        self.last_fit = None
        self.last_result = None
        self.last_stats = None
        self._generation += 1  # results of jobs still running belong to the old model
        self._revision += 1
        self._capped = []
        self._logged_warnings.clear()
        self.engine.clear_cache()
        if not from_results:  # a results file is not a project: Save project asks for a name
            self.state.add_recent_project(opened)
        self.state.set_folder("project", opened)
        self._rebuild_recent_menu()
        self._set_dirty(False)
        self._refresh_all()
        self._clear_errors()
        self._reset_views()
        for w in caught:
            self.log(f"{opened.name}: {w.message}")
        if caught:
            self._show_message(
                "Project opened with warnings", "\n".join(str(w.message) for w in caught)
            )
        self.log(
            f"Opened {opened}" + (" (results file; data taken from it)" if from_results else "")
        )
        self._ensure_default_scan()
        self.calculate()
        self._schedule_anisotropy()
        return True

    def save_project(self, save_as: bool = False) -> bool:
        path = self.project_path
        if save_as or path is None:
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Save project",
                str(Path(self.state.folder("project")) / f"anisa{PROJECT_SUFFIX}"),
                PROJECT_SAVE_FILTER,
            )
            if not chosen:
                return False
            if chosen.lower().endswith(RESULTS_SUFFIX):  # a results name typed for a project
                chosen = chosen[: -len(RESULTS_SUFFIX)]
            path = self._final_save_path(chosen, project_file_path(chosen))
            if path is None:
                return False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                self.project_path = save_project(self.model, path)
        except OSError as error:
            self._show_message("Could not save project", str(error))
            return False
        for warning in (w for w in caught if issubclass(w.category, UserWarning)):
            self.log(f"Warning: {warning.message}")
            self._show_message("Data not saved in the project", str(warning.message))
        self.state.add_recent_project(self.project_path)
        self.state.set_folder("project", self.project_path)
        self._rebuild_recent_menu()
        self._set_dirty(False)
        self.log(f"Saved {self.project_path}")
        return True

    def _confirm_overwrite(self, path: Path) -> bool:
        box = QMessageBox(
            QMessageBox.Icon.Question,
            "Replace file?",
            f"{path.name} already exists in {path.parent}.\n\nReplace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            self,
        )
        return box.exec() == QMessageBox.StandardButton.Yes

    def _final_save_path(self, chosen: str, final: Path) -> Path | None:
        """The file to write, or ``None`` if the user declines to replace it.

        The save dialog checked ``chosen`` for overwriting, but the file written is ``final``
        (the suffix appended): typing "sample" replaced ``sample.anisa.json`` without asking
        (review 2026-12-24, L4).
        """
        final = Path(final)
        if final != Path(chosen).expanduser() and final.exists():
            if not self._confirm_overwrite(final):
                return None
        return final

    def _fit_is_current(self) -> bool:
        """True if nothing that changes the model result was edited since the last fit, so its
        errors and statistics still describe the model (review 2026-12-24, M1). Fit flags and
        limits do not count: they do not change the fitted model."""
        return self.last_fit is not None and self._fit_revision == self._revision

    def save_results_dialog(self) -> bool:
        """Write data, model curves, parameters and errors of all directions to one HDF5 file."""
        if self._refuse_while_busy("save results"):
            return False
        if not self.model.directions:
            self._show_message(
                "Nothing to save", "Add data or directions first.", QMessageBox.Icon.Information
            )
            return False
        stem = self.project_path.name.removesuffix(PROJECT_SUFFIX) if self.project_path else "anisa"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save results",
            str(Path(self.state.folder("results")) / f"{stem}{RESULTS_SUFFIX}"),
            RESULTS_FILTER,
        )
        if not chosen:
            return False
        target = self._final_save_path(chosen, results_file_path(chosen))
        if target is None:
            return False
        try:
            path = save_results(
                self.model,
                target,
                fit=self.last_fit if self._fit_is_current() else None,
                engine=self.engine,
            )
        except (OSError, ValueError) as error:
            self.log(f"Could not save results: {error}")
            self._show_message("Could not save results", str(error))
            return False
        self.state.set_folder("results", path)
        self.log(f"Saved results {path}")
        self.statusBar().showMessage(f"Saved results to {path}", 6000)
        return True

    def export_bernardyn_dialog(self) -> bool:
        """Write data and model curves of all directions into a Bernardyn package."""
        if self._refuse_while_busy("export"):
            return False
        from anisa.io.bernardyn_export import export_bernardyn_package

        if not any(d.q is not None for d in self.model.directions):
            self._show_message("Nothing to export", "Add data first.", QMessageBox.Icon.Information)
            return False
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Bernardyn package",
            str(Path(self.state.folder("results")) / "anisa_plot"),
            "Bernardyn packages (*.bernardyn.h5);;All files (*)",
        )
        if not chosen:
            return False
        try:
            from bernardyn.io.container import ensure_package_suffix

            target = self._final_save_path(chosen, ensure_package_suffix(chosen))
        except ImportError:  # export_bernardyn_package reports the missing package below
            target = Path(chosen)
        if target is None:
            return False
        try:
            path = export_bernardyn_package(self.model, target, engine=self.engine, overwrite=True)
        except (OSError, ValueError, ImportError) as error:
            self.log(f"Could not export Bernardyn package: {error}")
            self._show_message("Could not export Bernardyn package", str(error))
            return False
        self.state.set_folder("results", path)
        self.log(f"Exported Bernardyn package {path}")
        self.statusBar().showMessage(f"Exported {path}", 6000)
        return True

    def create_demo_dialog(self) -> None:
        if self._refuse_while_busy("open demo data"):  # it would write files and open nothing
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Folder for the synthetic demo data", self.state.folder("demo")
        )
        if not folder:
            return
        try:
            project = demo.write_demo_project(folder)
        except (OSError, ValueError) as error:
            self._show_message("Could not write demo data", str(error))
            return
        self.state.set_folder("demo", folder)
        self.log(
            f"Wrote demo data to {folder}: demo.anisa.json is the truth, demo_start.anisa.json a "
            "perturbed start with fit flags set. Opening the start; press Fit."
        )
        self.open_project(project.with_name("demo_start.anisa.json"))

    def create_test_system_dialog(self, name: str) -> None:
        if self._refuse_while_busy("open a test system"):
            return
        folder = QFileDialog.getExistingDirectory(
            self,
            f"Folder for the test system '{name}' (a subfolder is created)",
            self.state.folder("demo"),
        )
        if not folder:
            return
        try:
            truth = testsets.write_test_system(name, folder)
        except (OSError, ValueError) as error:
            self._show_message("Could not write the test system", str(error))
            return
        self.state.set_folder("demo", folder)
        self.log(
            f"Wrote test system '{name}' to {truth.parent}: {truth.name} is the truth, "
            f"{name}_start.anisa.json a perturbed start with fit flags set, TRUTH.txt describes "
            "it. Opening the start; press Fit."
        )
        self.open_project(truth.with_name(f"{name}_start.anisa.json"))

    def _rebuild_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = [p for p in self.state.recent_projects() if Path(p).is_file()]
        self.recent_menu.setEnabled(bool(recent))
        for path in recent:
            action = QAction(path, self)
            action.triggered.connect(lambda _checked=False, p=path: self.open_project(p))
            self.recent_menu.addAction(action)

    # ==========================================================================================
    # help, closing
    # ==========================================================================================

    def _open_docs(self, target: str = "home") -> None:
        """Open the documentation on Read the Docs (``anisa._docs``: "stable" for releases,
        "latest" for pre-releases and development versions)."""
        QDesktopServices.openUrl(QUrl(docs_url(target)))

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "About Anisa",
            f"<b>Anisa {anisa.__version__}</b><br>Small-angle scattering from anisotropic "
            "particle populations.<br>Successor of the Igor Pro AnisoSAS macros.<br><br>"
            f"Documentation: <a href='{docs_url()}'>{docs_url()}</a><br>"
            f"Source: <a href='{GITHUB_URL}'>{GITHUB_URL}</a><br>"
            f"Log file: {state_dir() / 'logs' / 'anisa.log'}",
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._busy():
            job = "fit" if self._fit_thread is not None else "Monte-Carlo uncertainty run"
            reply = QMessageBox.question(
                self, "Job running", f"A {job} is still running. Cancel it and quit?"
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if not self._confirm_discard():
            event.ignore()
            return
        self.shutdown_threads()
        self._save_window_state()
        event.accept()

    def shutdown_threads(self) -> None:
        """Stop and wait for every background job (used on close and by the tests).

        The window is closing from here on: results that arrive later are dropped and nothing
        new starts. Each thread is waited for until it has really stopped, however long that
        takes; a calculation does not poll ``cancel``, and a ``QThread`` destroyed while running
        aborts the program (review 2026-12-24, M3).
        """
        self._closing = True
        self._calc_timer.stop()
        self._aniso_timer.stop()
        for thread in list(self._threads):
            thread.cancel()
        for thread in list(self._threads):
            while not thread.wait(1000):
                log.info("waiting for a background job to finish before closing")
        with contextlib.suppress(RuntimeError):
            QApplication.processEvents()
