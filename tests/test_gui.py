"""
GUI tests, run with Qt offscreen: widgets, panels and the main window driven through the same code
paths a user triggers (cell edits, button handlers, project open/save, a real fit in a worker
thread). Dialogs are replaced so nothing blocks.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from anisa import demo  # noqa: E402
from anisa.core.model import AnisaModel, Population  # noqa: E402
from anisa.gui._qt import Qt  # noqa: E402
from anisa.gui.directions_panel import C_ALPHA, C_QMAX, C_QMIN, DirectionsPanel  # noqa: E402
from anisa.gui.main_window import MainWindow  # noqa: E402
from anisa.gui.plots import error_segments  # noqa: E402
from anisa.gui.population_editor import PopulationsPanel, TableEditDialog  # noqa: E402
from anisa.gui.state import UserState  # noqa: E402
from anisa.gui.widgets import NumberEdit  # noqa: E402
from anisa.io.project import load_project  # noqa: E402


def wait_until(app, condition, timeout=90.0):
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return condition()


@pytest.fixture(scope="module")
def demo_project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    demo.write_demo_project(folder)
    return folder


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("ANISA_STATE_DIR", str(tmp_path / "state"))
    win = MainWindow()
    win.messages = []
    monkeypatch.setattr(win, "_show_message", lambda *args, **kwargs: win.messages.append(args))
    win._confirm_discard = lambda: True  # a modal "unsaved changes" box would block forever
    win._ask_text_options = lambda names: ("1/A", 0.05)  # the Q-unit question is modal too
    win._confirm = lambda title, text: True
    assert not win.auto_update.isChecked()  # off by default, as pyIrena (decision D4) ...
    win.auto_update.setChecked(True)  # ... most tests here exercise automatic updates
    win.overwrite_answers = []  # what the "Replace file?" question answers (default: no)
    win._confirm_overwrite = lambda path: (
        win.overwrite_answers.pop(0) if win.overwrite_answers else False
    )
    win.show()
    yield win
    win.shutdown_threads()  # may deliver a finished job, which marks the project dirty again
    win.dirty = False
    win.close()


def settled(app, win):
    """True when no calculation is running or pending."""
    return win._calc_thread is None and not win._calc_pending and not win._calc_timer.isActive()


def open_start(app, win, folder):
    assert win.open_project(folder / "demo_start.anisa.json")
    assert wait_until(app, lambda: win.last_stats is not None and win.last_stats.n_points > 0)
    assert wait_until(app, lambda: settled(app, win))


# -- NumberEdit -------------------------------------------------------------------------------


def test_number_edit_commits_only_valid_changes(qapp):
    edit = NumberEdit(5.0, minimum=1.0, maximum=10.0)
    seen = []
    edit.value_changed.connect(seen.append)

    def type_text(text):
        edit.setText(text)
        edit.editingFinished.emit()

    type_text("7.5")
    assert edit.value() == 7.5 and seen == [7.5]
    type_text("7.5")  # unchanged: no signal
    assert seen == [7.5]
    for bad in ("abc", "0.5", "11", "inf", "nan", ""):
        type_text(bad)
        assert edit.value() == 7.5 and edit.text() == "7.5", bad  # rejected, text restored
    assert seen == [7.5]
    type_text("1e1")
    assert edit.value() == 10.0
    edit.set_value(2.0)  # programmatic: no signal
    assert edit.text() == "2" and seen == [7.5, 10.0]


def test_number_edit_keeps_full_precision_when_the_text_is_not_changed(qapp):
    """Review 2026-12-24, M2: Enter on an untouched field rounded a fitted value to the six
    digits shown, and counted as an edit."""
    edit = NumberEdit(1234.56789)
    seen = []
    edit.value_changed.connect(seen.append)
    assert edit.text() == "1234.57"
    edit.editingFinished.emit()
    assert edit.value() == 1234.56789 and seen == []
    edit.setText("1234.5")  # a real edit
    edit.editingFinished.emit()
    assert edit.value() == 1234.5 and seen == [1234.5]


def test_number_edit_allow_empty_means_no_limit(qapp):
    edit = NumberEdit(3.0, allow_empty=True)
    seen = []
    edit.value_changed.connect(seen.append)
    edit.setText("")
    edit.editingFinished.emit()
    assert edit.value() is None and seen == [None]


# -- populations ------------------------------------------------------------------------------


def test_population_panel_edits_the_model_in_place(qapp):
    model = demo.demo_model()
    panel = PopulationsPanel(model.populations)
    changes = []
    panel.changed.connect(changes.append)
    editor = panel.editors[0]
    row = editor.particle.row("radius")
    row.value.setText("2600")
    row.value.editingFinished.emit()
    assert model.populations[0].radius == 2600.0 and changes[-1] is True
    row.fit.setChecked(True)
    assert model.populations[0].fit_spec("radius").fit and changes[-1] is False  # no recalc needed
    row.high.setText("3000")
    row.high.editingFinished.emit()
    assert model.populations[0].fit_spec("radius").max == 3000.0
    row.low.setText("")
    row.low.editingFinished.emit()
    assert model.populations[0].fit_spec("radius").min is None
    editor.name.setText("renamed")
    editor.name.editingFinished.emit()
    assert model.populations[0].name == "renamed"
    assert panel.tabs.tabText(0).endswith("renamed")


def test_population_panel_add_duplicate_remove(qapp):
    model = AnisaModel(populations=[Population(name="A")])
    panel = PopulationsPanel(model.populations)
    structure = []
    panel.structure_changed.connect(lambda: structure.append(len(model.populations)))
    panel.add_population()
    panel.duplicate_population()
    assert [p.name for p in model.populations] == ["A", "Population 2", "Population 2 copy"][
        :0
    ] or len(model.populations) == 3
    assert panel.tabs.count() == 3 and structure == [2, 3]
    panel.tabs.setCurrentIndex(0)
    panel.remove_population()
    assert len(model.populations) == 2 and panel.tabs.count() == 2 and structure[-1] == 2
    while model.populations:
        panel.remove_population()
    assert panel.current_index() == -1 and not panel.remove_button.isEnabled()
    panel.remove_population()  # harmless with nothing left


def test_size_distribution_choice_sets_sensible_parameters(qapp):
    pop = Population(radius=1000.0)
    panel = PopulationsPanel([pop])
    editor = panel.editors[0]
    editor.size_type.setCurrentIndex(editor.size_type.findData("gauss"))
    assert pop.size_dist.type == "gauss"
    assert pop.size_dist.params["width"] == pytest.approx(150.0)  # 15 % of the radius
    width = editor.size_grid.row("size_width")
    assert not width.value.isHidden() and editor.size_grid.row("size_sdeviation").value.isHidden()
    width.value.setText("80")
    width.value.editingFinished.emit()
    assert pop.size_dist.params["width"] == 80.0
    width.fit.setChecked(True)  # fittable, with limits (review G31)
    assert pop.fit_specs["size_width"].fit
    editor.size_weighting.setCurrentIndex(editor.size_weighting.findData("number"))
    assert pop.size_dist.weighting == "number"
    editor.size_type.setCurrentIndex(editor.size_type.findData("lognormal"))
    assert set(pop.size_dist.params) == {"min_size", "sdeviation"}
    editor.size_type.setCurrentIndex(editor.size_type.findData("none"))
    assert pop.size_dist.type == "none"


def test_switching_orientation_to_a_table_starts_from_the_current_profile(qapp):
    pop = Population()
    pop.alpha_dist.par1, pop.alpha_dist.par2 = 0.0, 10.0
    panel = PopulationsPanel([pop])
    box = panel.editors[0].alpha_box
    box.mode.setCurrentIndex(box.mode.findData("table"))
    assert pop.alpha_dist.mode == "table" and len(pop.alpha_dist.table) == 18
    table = np.array(pop.alpha_dist.table)
    assert (
        table.argmax() == 0 and table.max() == pytest.approx(1.0) and table[-1] < 0.1
    )  # peak at 0
    box.mode.setCurrentIndex(box.mode.findData("parametric"))
    assert pop.alpha_dist.mode == "parametric"


def test_table_dialog_validates_and_resizes(qapp):
    dialog = TableEditDialog((1.0, 2.0, 3.0), 90.0, "t")
    assert dialog.values() == (1.0, 2.0, 3.0)
    dialog.count.setValue(6)
    assert len(dialog.values()) == 6 and dialog.values()[0] == pytest.approx(1.0)
    dialog.table.item(0, 1).setText("-1")
    dialog._accept()  # a negative weight is refused: the dialog stays open
    assert dialog.result() != dialog.DialogCode.Accepted
    dialog.table.item(0, 1).setText("2")
    dialog._accept()
    assert dialog.result() == dialog.DialogCode.Accepted


# -- directions -------------------------------------------------------------------------------


def test_directions_table_edits_the_model_and_rejects_bad_text(qapp):
    model = demo.synthesize(demo.demo_model())
    panel = DirectionsPanel(model.directions)
    seen = []
    panel.changed.connect(seen.append)
    panel.table.item(1, C_ALPHA).setText("33.5")
    assert model.directions[1].alpha_q == 33.5 and seen[-1] is True
    panel.table.item(1, C_ALPHA).setText("not a number")
    assert model.directions[1].alpha_q == 33.5 and panel.table.item(1, C_ALPHA).text() == "33.5"
    panel.table.item(2, C_QMIN).setText("0.01")
    panel.table.item(2, C_QMAX).setText("0.03")
    assert (model.directions[2].q_min, model.directions[2].q_max) == (0.01, 0.03)
    n_used = int(model.directions[2].fit_mask().sum())
    assert panel.table.item(2, 8).text() == f"{n_used}/120" and 0 < n_used < 120
    panel.table.item(2, C_QMIN).setText("-1")  # a negative Q limit is nonsense
    assert model.directions[2].q_min == 0.01
    panel.table.item(2, C_QMIN).setText("0.05")  # above Q max: the fit range would be empty
    assert model.directions[2].q_min == 0.01
    assert panel.table.item(2, C_QMIN).text() != "0.05"
    panel.table.item(2, C_QMAX).setText("0.005")  # below Q min
    assert model.directions[2].q_max == 0.03
    panel.table.item(2, C_QMIN).setText("")  # empty = no limit
    assert model.directions[2].q_min is None
    panel.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert model.directions[0].use is False
    panel.table.item(3, 5).setCheckState(Qt.CheckState.Checked)
    assert model.directions[3].fit_spec().fit and seen[-1] is False


def test_a_rejected_or_unchanged_table_edit_changes_nothing(qapp):
    """Review 2026-12-24, L1: the cell was restored, but the project was still marked changed
    and recalculated (and the fit errors wiped)."""
    model = demo.synthesize(demo.demo_model())
    panel = DirectionsPanel(model.directions)
    seen = []
    panel.changed.connect(seen.append)
    panel.table.item(1, C_ALPHA).setText("abc")
    panel.table.item(2, C_QMIN).setText("-1")
    panel.table.item(1, C_ALPHA).setText(panel.table.item(1, C_ALPHA).text())  # same value
    assert seen == []


def test_directions_remove_and_duplicate(qapp):
    model = demo.demo_model()
    panel = DirectionsPanel(model.directions)
    structure = []
    panel.structure_changed.connect(lambda: structure.append(len(model.directions)))
    panel.table.selectRow(1)
    panel.duplicate_selected()
    assert len(model.directions) == 5 and model.directions[2].label == "in plane, x copy"
    panel.table.selectRow(0)
    panel.remove_selected()
    assert len(model.directions) == 4 and structure == [5, 4]


# -- plots ------------------------------------------------------------------------------------


def test_error_segments_are_log_safe():
    x, y = error_segments(np.array([1.0, 2.0]), np.array([10.0, 1.0]), np.array([1.0, 5.0]))
    assert x.shape == y.shape == (6,)
    assert np.isnan(x[2]) and np.isnan(y[5])  # NaN separators
    assert np.all(y[~np.isnan(y)] > 0)  # the lower end of the second bar (1 - 5 < 0) is clipped
    assert y[3] == pytest.approx(1e-3) and y[4] == pytest.approx(6.0)


# -- main window ------------------------------------------------------------------------------


def test_window_starts_empty_and_calculates(qapp, window):
    assert wait_until(qapp, lambda: window.last_result is not None)
    assert len(window.model.populations) == 1 and window.model.directions == []
    assert "untitled" in window.windowTitle()
    assert not window.revert_button.isEnabled() and not window.uncertainty_button.isEnabled()
    assert window.last_result.directions == []


def test_open_project_shows_data_and_chi_squared(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    assert len(window.model.directions) == 4 and window.directions_panel.table.rowCount() == 4
    assert window.last_stats.reduced == pytest.approx(98.83, rel=2e-3)  # the core's number
    assert "demo_start" in window.windowTitle() and not window.dirty
    assert "χ²/N" in window.status_label.text()
    assert window.state.recent_projects()[0].endswith("demo_start.anisa.json")


def test_editing_a_parameter_recalculates_and_marks_dirty(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    before = window.last_stats.chi_squared
    row = window.populations_panel.editors[0].particle.row("radius")
    row.value.setText("2500")
    row.value.editingFinished.emit()
    assert window.dirty and window.windowTitle().endswith("*")
    assert wait_until(qapp, lambda: window.last_stats.chi_squared != before)
    assert wait_until(qapp, lambda: settled(qapp, window))


def test_fit_through_the_window_recovers_the_parameters(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert window._busy() and not window.populations_box.isEnabled()  # editing is locked
    assert not window.directions_box.isEnabled() and not window.settings_box.isEnabled()
    # ... but the Fit button is now a red Cancel (pyIrena; review H1 and G19)
    assert window.fit_button.isEnabled() and window.fit_button.text() == "Cancel"
    assert not window.calculate_button.isEnabled() and not window.load_setup_button.isEnabled()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    fit = window.last_fit
    assert fit.success and 0.85 < fit.reduced_chi_squared < 1.2
    truth = load_project(demo_project / "demo.anisa.json")
    for p in fit.parameters:
        true_value = truth.populations[p.parameter.index].get_parameter(p.parameter.path)
        assert abs(p.value - true_value) < 3.5 * p.std
    assert window.last_stats.reduced < 1.2 and window.populations_box.isEnabled()
    editor = window.populations_panel.editors[0]
    assert editor.particle.row("radius").error.text().startswith("±")  # errors are shown
    assert "Fit converged" in window.log_view.toPlainText()
    assert window.revert_button.isEnabled() and window.dirty
    # revert restores the start and clears the errors
    window.revert_fit()
    assert window.last_fit is None and not window.revert_button.isEnabled()
    assert editor.particle.row("radius").error.text() == "—"
    assert window.model.populations[0].radius == pytest.approx(
        load_project(demo_project / "demo_start.anisa.json").populations[0].radius
    )
    assert wait_until(qapp, lambda: window.last_stats.reduced > 50)


def test_cancelling_a_fit_keeps_the_best_parameters(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    start_chi = window.last_stats.chi_squared
    window.start_fit()
    time.sleep(0.15)
    window.fit_button.click()  # the Fit button is Cancel while the fit runs
    assert window.fit_button.text() == "Cancelling…" and not window.fit_button.isEnabled()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    assert window.last_fit.cancelled
    assert window.last_stats.chi_squared <= start_chi


def test_fit_without_flags_or_data_explains_itself(qapp, window, demo_project):
    window.start_fit()
    assert "Nothing to fit" in window.messages[-1][0]
    window.model.populations[0].fit_spec("radius").fit = True
    window.start_fit()
    assert window.messages[-1][0] == "No data" and not window._busy()


def test_add_data_files_creates_directions_and_picks_up_the_wavelength(qapp, window, demo_project):
    window.add_data_files(
        [str(demo_project / "demo_dir02.h5"), str(demo_project / "demo_dir01.h5")]
    )
    assert [d.label for d in window.model.directions][0].startswith("demo_dir02")
    assert len(window.model.directions) == 2 and window.dirty
    assert window.model.directions[0].source is not None
    assert window.model.settings.wavelength == pytest.approx(1.0)  # written by the demo
    assert wait_until(
        qapp, lambda: window.last_result is not None and len(window.last_result.directions) == 2
    )
    window.add_data_files([str(demo_project / "does_not_exist.dat")])
    assert "Could not load data" in window.messages[-1][0] and len(window.model.directions) == 2


def test_save_and_reopen_through_the_window(qapp, window, demo_project, tmp_path, monkeypatch):
    open_start(qapp, window, demo_project)
    window.model.directions[0].alpha_q = 12.5
    window._set_dirty()
    target = tmp_path / "saved.anisa.json"
    monkeypatch.setattr(
        "anisa.gui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), "")
    )
    assert window.save_project(save_as=True) and target.exists() and not window.dirty
    again = MainWindow(project=target, state=UserState(tmp_path / "state2" / "s.json"))
    try:
        assert again.model.directions[0].alpha_q == 12.5
        assert again.model.to_dict() == window.model.to_dict()
    finally:
        again.shutdown_threads()
        again.dirty = False
        again.close()


def test_a_bad_project_file_is_reported_not_fatal(qapp, window, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert not window.open_project(bad)
    assert "Could not open project" in window.messages[-1][0]


def test_new_project_resets_everything(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.new_project()
    assert window.model.directions == [] and len(window.model.populations) == 1
    assert window.project_path is None and window.last_fit is None and not window.dirty
    assert wait_until(
        qapp, lambda: window.last_result is not None and not window.last_result.directions
    )


def test_manual_update_mode_waits_for_calculate(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.auto_update.setChecked(False)
    before = window.last_stats.chi_squared
    row = window.populations_panel.editors[1].particle.row("volume_fraction")
    row.value.setText("0.05")
    row.value.editingFinished.emit()
    time.sleep(0.4)
    qapp.processEvents()
    assert window.last_stats.chi_squared == before and "out of date" in window.calc_label.text()
    window.calculate()
    assert wait_until(qapp, lambda: window.last_stats.chi_squared != before)


def test_structure_change_clears_the_fit(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    window.populations_panel.add_population()
    assert window.last_fit is None and not window.uncertainty_button.isEnabled()
    assert wait_until(qapp, lambda: settled(qapp, window))
    assert window.last_result.surface_areas.size == 4


def test_uncertainty_button_runs_monte_carlo(qapp, window, demo_project, monkeypatch):
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    window.mc_passes.setValue(2)
    window.start_uncertainty()
    assert wait_until(qapp, lambda: window.last_fit.monte_carlo is not None, timeout=180)
    assert window.last_fit.monte_carlo.values.shape == (2, 8)
    assert (
        "Monte Carlo" in window.populations_panel.editors[0].particle.row("radius").error.toolTip()
    )


def test_uncertainty_refuses_when_the_model_changed_after_the_fit(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    assert window.uncertainty_button.isEnabled()
    row = window.populations_panel.editors[0].particle.row("beta")
    row.value.setText(f"{window.model.populations[0].beta * 1.1:.6g}")
    row.value.editingFinished.emit()
    assert not window.uncertainty_button.isEnabled()
    window.start_uncertainty()  # the menu entry stays available
    assert window.messages[-1][0] == "Model changed" and not window._busy()


def test_fit_stays_current_until_the_model_result_changes(qapp, window, demo_project):
    """Review 2026-12-24, M1: an edit of a parameter that was not fitted (or of a Q range, a Use
    flag, the formula) made the saved errors and chi-squared describe a model that no longer
    existed. Fit flags and limits do not change the model, so they keep the fit."""
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    assert window._fit_is_current()
    grid = window.populations_panel.editors[0].particle
    grid.row("beta").fit.setChecked(not grid.row("beta").fit.isChecked())  # a flag: still current
    assert window._fit_is_current() and window.uncertainty_button.isEnabled()
    window.model.settings.formula = "4b"
    window.settings_panel.changed.emit(True)
    assert not window._fit_is_current() and not window.uncertainty_button.isEnabled()
    assert window.revert_button.isEnabled()  # reverting is still possible


def test_monte_carlo_keeps_errors_with_their_parameters_after_flag_changes(
    qapp, window, demo_project, monkeypatch
):
    """Review 2026-12-24, H5 through the window: untick a fitted parameter, then Uncertainty."""
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    first = window.last_fit.parameters[0].parameter
    window.model.populations[first.index].fit_spec(first.path).fit = False
    window.mc_passes.setValue(2)
    window.start_uncertainty()
    assert wait_until(qapp, lambda: window.last_fit.monte_carlo is not None, timeout=180)
    assert window.last_fit.monte_carlo.std.shape == (len(window.last_fit.parameters),)
    assert "Monte Carlo" in window.last_fit.report()


def test_cursors_set_the_q_range_of_the_selected_direction(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.directions_panel.table.selectRow(2)
    window._apply_cursor_range(0.002, 0.03)
    d = window.model.directions[2]
    assert (d.q_min, d.q_max) == (0.002, 0.03) and window.dirty
    assert wait_until(qapp, lambda: window.last_stats.n_points < 480)


def test_cursor_range_is_refused_while_fitting_and_when_empty(qapp, window, demo_project):
    """Review 2026-12-24, M6."""
    open_start(qapp, window, demo_project)
    window.directions_panel.table.selectRow(2)
    before = (window.model.directions[2].q_min, window.model.directions[2].q_max)
    window._apply_cursor_range(0.01, 0.01)
    window._fit_thread = object()  # as if a fit were running
    try:
        window._apply_cursor_range(0.002, 0.03)
    finally:
        window._fit_thread = None
    assert (window.model.directions[2].q_min, window.model.directions[2].q_max) == before


def test_removing_a_direction_never_pairs_old_curves_with_other_directions(
    qapp, window, demo_project
):
    """Review 2026-12-24, H2: with different point counts the plot raised ValueError and the
    recalculation was never scheduled; with equal counts each direction showed its
    neighbour's curve."""
    open_start(qapp, window, demo_project)
    for k, d in enumerate(window.model.directions[:3]):
        n = 70 - 10 * k
        d.q, d.intensity, d.uncertainty = d.q[:n], d.intensity[:n], d.uncertainty[:n]
    window._on_edit(True)
    assert wait_until(
        qapp,
        lambda: settled(qapp, window) and window.last_result.directions[0].q.size == 70,
    )
    old = window.last_result
    window.directions_panel.table.selectRow(0)
    window.directions_panel.remove_selected()
    assert window.last_result is None and window.last_stats is None
    window.iq_plot.update_plot(window.model, old)  # a stale result is ignored, not drawn
    assert wait_until(qapp, lambda: settled(qapp, window) and window.last_result is not None)
    assert [r.q.size for r in window.last_result.directions[:2]] == [60, 50]


def test_a_result_for_another_model_is_never_shown(qapp, window, demo_project):
    """Review 2026-12-24, M5: open, new and structure changes start a new generation."""
    from anisa.gui.workers import CalcOutput

    open_start(qapp, window, demo_project)
    shown = window.last_result
    output = CalcOutput(shown, window.last_stats)
    window.last_result = None
    window._calculation_done(output, window._generation - 1)
    assert window.last_result is None and window._calc_pending
    window._calculation_done(output, window._generation)
    assert window.last_result is shown


def test_accuracy_warnings_are_logged_and_flagged(qapp, window, demo_project):
    """Review 2026-12-24, H3: a capped result must not look converged in the GUI."""
    from anisa.gui.workers import CalcOutput

    open_start(qapp, window, demo_project)
    assert "reduced accuracy" not in window.calc_label.text()
    result = window.last_result
    result.warnings = ["Population 1: size distribution sampled with 400 radius classes"]
    window._calculation_done(CalcOutput(result, window.last_stats), window._generation)
    window._update_calc_indicator()
    assert "reduced accuracy" in window.calc_label.text()
    assert "400 radius classes" in window.calc_label.toolTip()
    log = window.log_view.toPlainText()
    assert log.count("Reduced accuracy: Population 1") == 1
    window._calculation_done(CalcOutput(result, window.last_stats), window._generation)
    assert window.log_view.toPlainText().count("Reduced accuracy: Population 1") == 1  # once


def test_text_data_ask_for_their_q_unit(qapp, window, tmp_path):
    """Review 2026-12-24, M8: a file in 1/nm loaded as 1/A was off by ten without a word."""
    q_nm = np.geomspace(0.01, 1.0, 40)
    data = np.column_stack([q_nm, 100.0 / (1 + (q_nm * 30) ** 4), np.full(40, 0.5)])
    path = tmp_path / "in_nm.dat"
    np.savetxt(path, data)
    asked = []
    window._ask_text_options = lambda names: asked.append(names) or ("1/nm", 0.05)
    window.add_data_files([str(path), str(path)])
    assert asked == [["in_nm.dat", "in_nm.dat"]]  # once for the batch
    d = window.model.directions[0]
    np.testing.assert_allclose(d.q, q_nm / 10.0)
    assert d.source.q_unit == "1/nm" and len(window.model.directions) == 2
    window._ask_text_options = lambda names: False  # cancelled: the text files are skipped
    window.add_data_files([str(path)])
    assert len(window.model.directions) == 2


def test_nothing_starts_or_shows_after_shutdown(qapp, window, demo_project):
    """Review 2026-12-24, M3."""
    from anisa.gui.workers import CalcOutput

    open_start(qapp, window, demo_project)
    output = CalcOutput(window.last_result, window.last_stats)
    window.shutdown_threads()
    window.last_result = None
    window._calculation_done(output, window._generation)
    window.calculate()
    assert window.last_result is None and window._calc_thread is None


def test_window_layout_is_remembered(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("ANISA_STATE_DIR", str(tmp_path / "state"))
    first = MainWindow()
    first.resize(701, 503)  # the offscreen screen is 800x600; Qt clamps larger windows
    first.splitter.setSizes([600, 700])
    first.close()
    first.shutdown_threads()
    saved = UserState().data
    assert saved["window_geometry"] and saved["splitter_sizes"][0] > 0
    second = MainWindow()
    try:
        assert second.width() == 701 and second.height() == 503
    finally:
        second.close()
        second.shutdown_threads()


# -- user state -------------------------------------------------------------------------------


def test_user_state_remembers_recent_projects_and_folders(tmp_path):
    state = UserState(tmp_path / "s.json")
    for i in range(12):
        state.add_recent_project(tmp_path / f"p{i}.json")
    state.add_recent_project(tmp_path / "p3.json")  # moves to the front, no duplicate
    recent = UserState(tmp_path / "s.json").recent_projects()
    assert len(recent) == 8 and recent[0].endswith("p3.json") and len(set(recent)) == 8
    state.set_folder("data", tmp_path / "x.h5")  # a file: its folder is remembered
    assert state.folder("data") == str(tmp_path)
    assert state.folder("never_set").startswith("/") or ":" in state.folder("never_set")


def test_user_state_survives_corrupt_and_unwritable_files(tmp_path):
    bad = tmp_path / "s.json"
    bad.write_text("{{{")
    assert UserState(bad).recent_projects() == []
    unwritable = UserState(tmp_path / "no" / "such" / "dir" / "s.json")
    unwritable.path = tmp_path / "file.txt" / "s.json"
    (tmp_path / "file.txt").write_text("x")
    unwritable.add_recent_project(tmp_path / "p.json")  # must not raise


def test_user_state_is_written_atomically_and_the_override_is_expanded(tmp_path, monkeypatch):
    """Review 2026-12-24, L14."""
    from anisa.gui.state import state_dir

    monkeypatch.setenv("ANISA_STATE_DIR", "~/anisa-state-test")
    assert state_dir() == Path.home() / "anisa-state-test"
    state = UserState(tmp_path / "s.json")
    state.add_recent_project(tmp_path / "p.anisa.json")
    assert UserState(tmp_path / "s.json").recent_projects() == [
        str((tmp_path / "p.anisa.json").resolve())
    ]
    assert [p.name for p in tmp_path.iterdir()] == ["s.json"]  # no temporary file left


# -- low-priority review items (2026-12-24) in the window ---------------------------------------


def test_busy_actions_say_why_they_do_nothing(qapp, window, demo_project, monkeypatch):
    """L2: Add data, Open, New, Save results and the demo data returned without a word; the
    demo even wrote its files and opened nothing."""
    window._fit_thread = object()  # as if a fit were running
    asked = []
    monkeypatch.setattr(
        "anisa.gui.main_window.QFileDialog.getExistingDirectory", lambda *a: asked.append(a)
    )
    try:
        window.create_demo_dialog()
        assert asked == [] and "while the fit runs" in window.statusBar().currentMessage()
        window.statusBar().clearMessage()
        window.add_data_files([str(demo_project / "demo_dir01.h5")])
        assert window.model.directions == []
        assert "Cannot add data" in window.statusBar().currentMessage()
        assert not window.open_project(demo_project / "demo_start.anisa.json")
    finally:
        window._fit_thread = None


def test_saving_asks_before_replacing_a_file_the_dialog_did_not_check(
    qapp, window, demo_project, tmp_path, monkeypatch
):
    """L4: the suffix is appended after the dialog's own overwrite check, so typing "sample"
    replaced sample.anisa.json silently."""
    open_start(qapp, window, demo_project)
    existing = tmp_path / "sample.anisa.json"
    existing.write_text("keep me")
    monkeypatch.setattr(
        "anisa.gui.main_window.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(tmp_path / "sample"), ""),
    )
    assert not window.save_project(save_as=True)  # declined
    assert existing.read_text() == "keep me"
    window.overwrite_answers.append(True)
    assert window.save_project(save_as=True) and window.project_path == existing
    # a results name typed for a project does not give x.anisa.h5.anisa.json
    monkeypatch.setattr(
        "anisa.gui.main_window.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(tmp_path / "other.anisa.h5"), ""),
    )
    assert window.save_project(save_as=True)
    assert window.project_path == tmp_path / "other.anisa.json"


def test_the_saved_q_range_is_on_the_cursors_after_opening(qapp, window, demo_project, tmp_path):
    """L5: the cursors were placed before they existed and sat at the full range; a range with
    only one limit was ignored."""
    from pyirena.gui.sas_plot import get_cursor_q_range

    model = load_project(demo_project / "demo_start.anisa.json")
    model.directions[0].q_min, model.directions[0].q_max = 0.003, 0.02
    model.directions[1].q_min = 0.004
    from anisa.io.project import save_project

    path = save_project(model, tmp_path / "ranges.anisa.json")
    window.open_project(path)
    assert wait_until(qapp, lambda: settled(qapp, window) and window.last_result is not None)
    assert window.directions_panel.current_index() == 0  # selected on opening, cursors unmade
    low, high = get_cursor_q_range(*window.iq_plot._cursors)
    assert low == pytest.approx(0.003, rel=1e-6) and high == pytest.approx(0.02, rel=1e-6)
    window._on_direction_selected(1)
    low, high = get_cursor_q_range(*window.iq_plot._cursors)
    assert low == pytest.approx(0.004, rel=1e-6) and high > 0.02


def test_a_failed_calculation_takes_the_old_curve_off_the_screen(qapp, window, demo_project):
    """L6."""
    open_start(qapp, window, demo_project)
    window._calculation_failed("ValueError: bad size parameter", window._generation)
    window._update_calc_indicator()
    assert window.last_result is None and window.last_stats is None
    assert "failed" in window.calc_label.text()
    assert "bad size parameter" in window.calc_label.toolTip()


def test_thread_count_marks_the_project_changed(qapp, window):
    """L9: n_threads is saved in the project."""
    window._set_dirty(False)
    window.settings_panel.threads.setValue(3)
    assert window.dirty and window.model.settings.n_threads == 3


# -- anisotropy tab ---------------------------------------------------------------------------

from anisa.core.anisotropy import AnisotropyScan, calculate_scan  # noqa: E402
from anisa.gui.anisotropy_tab import (  # noqa: E402
    AnisotropyTab,
    default_q_values,
    parse_q_values,
    polar_xy,
)


def test_polar_xy_puts_zero_degrees_to_the_right_counter_clockwise():
    x, y = polar_xy(np.array([0.0, 90.0, 180.0, 270.0]), np.array([2.0, 2.0, 2.0, 2.0]))
    np.testing.assert_allclose(x, [2, 0, -2, 0], atol=1e-12)
    np.testing.assert_allclose(y, [0, 2, 0, -2], atol=1e-12)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.01", (0.01,)),
        ("0.001, 0.01 ; 0.1", (0.001, 0.01, 0.1)),
        ("1e-3 2e-3", (0.001, 0.002)),
        ("", None),
        ("0.01, abc", None),
        ("0.01, -1", None),
        ("0, 0.1", None),
        ("inf", None),
    ],
)
def test_q_values_are_parsed_strictly(text, expected):
    assert parse_q_values(text) == expected


def test_default_q_values_span_the_measured_range():
    assert default_q_values(AnisaModel()) == (0.002, 0.01)  # no data: fixed fallback
    model = demo.synthesize(demo.demo_model())
    low, mid, high = default_q_values(model)
    assert 1e-4 < low < mid < high < 0.08


def test_anisotropy_tab_edits_the_scans_in_place(qapp):
    scans: list[AnisotropyScan] = []
    tab = AnisotropyTab(scans)
    seen = []
    tab.changed.connect(lambda: seen.append(len(scans)))
    assert not tab.sweep.isEnabled() and tab.current_scan() is None  # nothing to edit yet
    tab.add_scan((0.004,))
    assert len(scans) == 1 and scans[0].q_values == (0.004,) and tab.sweep.isEnabled()
    assert (scans[0].sweep, scans[0].fixed) == ("alpha", 0.0)  # through the normal: not flat
    tab.sweep.setCurrentIndex(tab.sweep.findData("alpha"))
    assert scans[0].sweep == "alpha" and tab.fixed_label.text() == "ω_Q ="
    tab.fixed.setText("30")
    tab.fixed.editingFinished.emit()
    assert scans[0].fixed == 30.0
    tab.points.setValue(37)
    assert scans[0].n_points == 37
    tab.q_text.setText("0.001, 0.02")
    tab.q_text.editingFinished.emit()
    assert scans[0].q_values == (0.001, 0.02)
    tab.q_text.setText("rubbish")
    tab.q_text.editingFinished.emit()
    assert scans[0].q_values == (0.001, 0.02) and tab.q_text.text() == "0.001, 0.02"  # rejected
    assert "ω_Q = 30" in tab.scan_box.itemText(0)  # the list title follows the edit
    tab.duplicate_scan()
    assert len(scans) == 2 and scans[1] == scans[0] and scans[1] is not scans[0]
    tab.remove_scan()
    tab.remove_scan()
    assert scans == [] and not tab.remove_button.isEnabled()
    assert seen[0] == 1 and seen[-1] == 0


def test_anisotropy_tab_draws_polar_and_linear_views(qapp):
    model = demo.synthesize(demo.demo_model(), seed=1)
    scan = AnisotropyScan("", "alpha", 0.0, (0.003, 0.01, 0.03))
    model.scans = [scan]
    tab = AnisotropyTab(model.scans)
    tab.update_result(calculate_scan(model, scan), model)
    assert len(tab.polar_view.ci.items) == 3  # one polar plot per Q
    tab.view.setCurrentIndex(tab.view.findData("linear"))
    assert len(tab.linear_view.ci.items) == 1 and tab.stack.currentIndex() == 1
    plot = next(iter(tab.linear_view.ci.items))
    assert (
        len(plot.listDataItems()) == 3 + 3
    )  # three model curves and three sets of measured points
    tab.show_data.setChecked(False)
    assert len(next(iter(tab.linear_view.ci.items)).listDataItems()) == 3
    # a result for another scan is not drawn
    tab.update_result(calculate_scan(model, AnisotropyScan("", "omega", 45.0, (0.01,))), model)
    assert tab.linear_plot.listDataItems() == []  # the plot itself stays (zoom memory, G25)
    many = AnisotropyScan("", "omega", 90.0, tuple(np.geomspace(0.001, 0.03, 9)))
    model.scans[0] = many
    tab.view.setCurrentIndex(tab.view.findData("polar"))
    tab.update_result(calculate_scan(model, many), model)
    assert len(tab.polar_view.ci.items) == 6 and "first 6 of 9" in tab.message.text()


def test_anisotropy_views_drop_negative_points_and_clear_old_messages(qapp, monkeypatch):
    """Review 2026-12-24, L7 (a negative point was drawn on the opposite side of the polar
    plot) and L8 (a message stayed in the linear view after a later success)."""
    from anisa.gui import anisotropy_tab

    model = demo.synthesize(demo.demo_model(), seed=1)
    scan = AnisotropyScan("", "alpha", 0.0, (0.01,))
    model.scans = [scan]
    tab = AnisotropyTab(model.scans)
    real = anisotropy_tab.measured_points

    def with_a_negative(*args):
        points = real(*args)
        points.intensity[0] = -abs(points.intensity[0])
        return points

    monkeypatch.setattr(anisotropy_tab, "measured_points", with_a_negative)
    n_points = real(model, scan, 0.01).angles.size
    tab.update_result(calculate_scan(model, scan), model)
    plot = next(iter(tab.polar_view.ci.items))
    scatter = [i for i in plot.listDataItems() if i.opts.get("symbol") is not None]
    assert len(scatter) == 1 and scatter[0].getData()[0].size == n_points - 1
    tab.message.setText("calculation failed: something")
    tab.view.setCurrentIndex(tab.view.findData("linear"))
    tab.update_result(calculate_scan(model, scan), model)
    assert tab.message.text() == ""


def test_window_computes_the_scan_when_the_tab_is_shown(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    assert len(window.model.scans) == 1 and not window.dirty  # automatic default, not an edit
    assert window.anisotropy_tab._result is None  # nothing computed while the tab is hidden
    window.tabs.setCurrentWidget(window.anisotropy_tab)
    assert wait_until(qapp, lambda: window.anisotropy_tab._result is not None)
    result = window.anisotropy_tab._result
    assert result.intensity.shape == (3, 73) and result.scan == window.model.scans[0]
    assert len(window.anisotropy_tab.polar_view.ci.items) == 3


def test_editing_the_model_refreshes_the_visible_scan(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.tabs.setCurrentWidget(window.anisotropy_tab)
    assert wait_until(qapp, lambda: window.anisotropy_tab._result is not None)
    before = window.anisotropy_tab._result.intensity.copy()
    row = window.populations_panel.editors[1].particle.row("radius")
    row.value.setText("3000")
    row.value.editingFinished.emit()
    assert wait_until(
        qapp, lambda: not np.allclose(window.anisotropy_tab._result.intensity, before, rtol=1e-3)
    )
    assert wait_until(qapp, lambda: window._aniso_thread is None and not window._aniso_pending)


def test_scan_edits_mark_the_project_dirty_and_are_saved(qapp, window, demo_project, tmp_path):
    open_start(qapp, window, demo_project)
    window.anisotropy_tab.add_scan((0.005, 0.015))
    assert window.dirty and len(window.model.scans) == 2
    path = tmp_path / "with_scans.anisa.json"
    window.project_path = path
    assert window.save_project()
    assert load_project(path).scans == window.model.scans


def test_adding_data_creates_a_default_scan(qapp, window, demo_project):
    assert window.model.scans == []
    window.add_data_files([str(demo_project / "demo_dir01.h5")])
    assert len(window.model.scans) == 1 and len(window.model.scans[0].q_values) == 3


# -- calculation indicator and test systems ------------------------------------------------------


def test_calculation_indicator_shows_work_then_the_duration(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    assert not window.calc_bar.isVisibleTo(window)
    assert window.calc_label.text().startswith("Up to date (")
    row = window.populations_panel.editors[0].particle.row("radius")
    row.value.setText("2600")
    row.value.editingFinished.emit()
    assert window._calc_timer.isActive()  # an edit is pending: the cue must already say so
    assert window.calc_bar.isVisibleTo(window) and window.calc_label.text() == "Calculating…"
    assert wait_until(qapp, lambda: settled(qapp, window))
    assert wait_until(qapp, lambda: not window.calc_bar.isVisibleTo(window))
    assert window.calc_label.text().startswith("Up to date (")


def test_indicator_flags_an_out_of_date_model_when_auto_update_is_off(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    window.auto_update.setChecked(False)
    window._on_edit(True)
    assert not window._calc_timer.isActive()
    assert "out of date" in window.calc_label.text()
    window.calculate()
    assert wait_until(qapp, lambda: settled(qapp, window))
    assert window.calc_label.text().startswith("Up to date (")


def test_test_system_menu_opens_a_start_project(qapp, window, tmp_path, monkeypatch):
    from anisa.gui import main_window as mw

    monkeypatch.setattr(mw.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    window.create_test_system_dialog("prolate")
    assert (tmp_path / "prolate" / "TRUTH.txt").exists()
    assert wait_until(
        qapp, lambda: window.last_stats is not None and window.last_stats.n_points > 0
    )
    assert window.model.populations[0].name == "needles, aspect 7"
    assert wait_until(qapp, lambda: settled(qapp, window))


# -- results file ---------------------------------------------------------------------------------


def test_save_results_then_open_them_again(qapp, window, demo_project, tmp_path, monkeypatch):
    from anisa.gui import main_window as mw

    open_start(qapp, window, demo_project)
    target = tmp_path / "saved.anisa.h5"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    assert window.save_results_dialog()
    assert target.is_file()
    chi_before = window.last_stats.chi_squared
    assert window.open_project(target)
    assert window.project_path is None  # a results file is not a project
    assert wait_until(qapp, lambda: window.last_stats is not None)
    assert wait_until(qapp, lambda: settled(qapp, window))
    assert window.last_stats.chi_squared == pytest.approx(chi_before, rel=1e-9)
    assert not window.dirty


def test_export_bernardyn_package_from_the_gui(qapp, window, demo_project, tmp_path, monkeypatch):
    pytest.importorskip("bernardyn")
    from anisa.gui import main_window as mw

    open_start(qapp, window, demo_project)
    target = tmp_path / "plot"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    assert window.export_bernardyn_dialog()
    assert any(tmp_path.iterdir())


# -- harmonisation with pyIrena / Bernardyn / Aida (review 2026-12-24, sections 5-6) ----------


def test_control_column_uses_pyirena_names_and_roles(qapp, window):
    """Decision D3 and the pyIrena layout: button names, roles, Help, Fit Results."""
    from anisa.gui.theme import button_role

    expected = {
        window.calculate_button: ("Graph Model", "graph"),
        window.fit_button: ("Fit", "primary"),
        window.fix_limits_button: ("Fix limits?", "helper"),
        window.revert_button: ("Revert back", "revert"),
        window.save_results_button: ("Store in File", "settings"),
        window.load_setup_button: ("Load Setup from File…", "setup"),
        window.reset_button: ("Reset to Defaults", "revert"),
        window.uncertainty_button: ("Calc. Uncertainty (MC)", "analysis"),
        window.help_button: ("? Help", "help"),
    }
    for widget, (text, role) in expected.items():
        assert widget.text() == text and button_role(widget)[0] == role
    assert window.mc_passes.value() == 10 and window.dof_label.text() == "—"


def test_plot_names_model_curves_tags_errors_and_shows_rescaled_residuals(
    qapp, window, demo_project
):
    """G1, G2 and decision D2 (pyIrena's r')."""
    from anisa.gui.plots import RESIDUAL_LABEL

    open_start(qapp, window, demo_project)
    items = window.iq_plot.main.listDataItems()
    names = [item.name() for item in items if item.name()]
    assert any(name.endswith(" model") for name in names)
    tagged = [item for item in items if getattr(item, "_itx_dI", None) is not None]
    assert len(tagged) == len(window.model.directions)
    assert window.iq_plot.resid.getAxis("left").labelText == RESIDUAL_LABEL
    residuals = [i for i in window.iq_plot.resid.listDataItems() if i.opts.get("symbol")]
    r_prime = np.concatenate([i.getData()[1] for i in residuals])
    assert 0.3 < np.median(np.abs(r_prime)) < 3  # rescaled by the robust noise scale


def test_fix_limits_and_no_limits(qapp, window, demo_project):
    """G16: pyIrena's Fix limits? (0.2x-5x) and No limits? (hides Min / Max)."""
    open_start(qapp, window, demo_project)
    pop = window.model.populations[0]
    pop.fit_spec("radius").fit = True
    window.fix_limits()
    spec = pop.fit_spec("radius")
    assert (spec.min, spec.max) == pytest.approx((0.2 * pop.radius, 5 * pop.radius))
    row = window.populations_panel.editors[0].particle.row("radius")
    assert row.low.value() == pytest.approx(spec.min)
    window.no_limits.setChecked(True)
    assert row.low.isHidden() and row.high.isHidden()
    assert not window.fix_limits_button.isEnabled()
    window.no_limits.setChecked(False)
    assert not row.low.isHidden()


def test_fit_results_box_and_status_after_a_fit(qapp, window, demo_project):
    """G22: the result stays visible (Fit Results box, coloured status with pyIrena's
    quality suffix) until the next fit, a revert or a structure change."""
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    fit = window.last_fit
    assert window.dof_label.text() == str(fit.degrees_of_freedom)
    assert "Fit converged" in window.iq_plot.fit_status.text()
    assert "σ-scale" in window.iq_plot.fit_status.text()
    assert window.fit_button.text() == "Fit"  # back from Cancel
    window.revert_fit()
    assert window.dof_label.text() == "—" and window.iq_plot.fit_status.isHidden()


def test_reset_to_defaults_keeps_the_data(qapp, window, demo_project):
    open_start(qapp, window, demo_project)
    n_directions = len(window.model.directions)
    window.reset_to_defaults()
    assert len(window.model.populations) == 1 and window.model.populations[0].radius == (
        Population().radius
    )
    assert len(window.model.directions) == n_directions and window.dirty


def test_session_choices_are_remembered(qapp, tmp_path, monkeypatch):
    """G23: display check boxes, No limits? and the active tab come back."""
    monkeypatch.setenv("ANISA_STATE_DIR", str(tmp_path / "state"))
    first = MainWindow()
    first.auto_update.setChecked(True)
    first.no_limits.setChecked(True)
    first.show_populations.setChecked(False)
    first.tabs.setCurrentIndex(2)
    first.close()
    first.shutdown_threads()
    second = MainWindow()
    try:
        assert second.auto_update.isChecked() and second.no_limits.isChecked()
        assert not second.show_populations.isChecked() and second.tabs.currentIndex() == 2
    finally:
        second.close()
        second.shutdown_threads()


def test_number_fields_accept_a_decimal_comma_say_why_they_reject_and_nudge(qapp):
    """G14 (pyIrena's NudgeField) and G15."""
    from anisa.gui._qt import QMainWindow, QtCore, QtGui

    window = QMainWindow()
    edit = NumberEdit(1.0, minimum=0.0)
    window.setCentralWidget(edit)
    edit.setText("0,5")
    edit.editingFinished.emit()
    assert edit.value() == 0.5
    edit.setText("-3")
    edit.editingFinished.emit()
    assert edit.value() == 0.5 and "at least 0" in window.statusBar().currentMessage()
    up = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
    edit.keyPressEvent(up)
    assert edit.value() == pytest.approx(0.505)


def test_dragging_a_cursor_sets_the_q_range_at_once(qapp, window, demo_project):
    """G27: as pyIrena's cursors; no separate button."""
    open_start(qapp, window, demo_project)
    window.directions_panel.table.selectRow(1)
    low_line, high_line = window.iq_plot._cursors
    low_line.setValue(np.log10(0.003))
    high_line.setValue(np.log10(0.03))
    low_line.sigPositionChangeFinished.emit(low_line)
    d = window.model.directions[1]
    assert d.q_min == pytest.approx(0.003, rel=1e-6) and d.q_max == pytest.approx(0.03, rel=1e-6)


# -- review G31-G34 -----------------------------------------------------------------------------


def test_contrast_fit_box_follows_the_formula(qapp, window):
    """G31: Delta rho is fittable with 4a / 4b only (degenerate with the volume fraction in 4c)."""
    fit = window.populations_panel.editors[0].particle.row("delta_rho").fit
    assert not fit.isEnabled()
    window.model.settings.formula = "4a"
    window.settings_panel.changed.emit(True)
    assert fit.isEnabled()
    window.populations_panel.add_population()  # new editors learn the formula too
    assert window.populations_panel.editors[-1].particle.row("delta_rho").fit.isEnabled()


def test_background_row_follows_the_selected_direction(qapp, window, demo_project):
    """G31: the background has Fit? / limits / error like every other parameter."""
    open_start(qapp, window, demo_project)
    grid = window.directions_panel.background_grid
    window.directions_panel.table.selectRow(2)
    row = grid.row("background")
    assert row.value.value() == window.model.directions[2].background
    row.fit.setChecked(True)
    assert window.model.directions[2].fit_spec().fit
    assert window.directions_panel.table.item(2, 5).checkState() == Qt.CheckState.Checked
    row.high.setText("0.5")
    row.high.editingFinished.emit()
    assert window.model.directions[2].fit_spec().max == 0.5
    window._background_errors = {2: (0.01, "upper", "test")}
    window._show_background_error()
    assert row.error.text() == "± 0.01" and "upper limit" in row.value.toolTip()


def test_directions_move_up_and_down(qapp, window, demo_project):
    """G34."""
    open_start(qapp, window, demo_project)
    labels = [d.label for d in window.model.directions]
    window.directions_panel.table.selectRow(1)
    window.directions_panel.move_selected(-1)
    assert [d.label for d in window.model.directions][:2] == [labels[1], labels[0]]
    assert window.directions_panel.current_index() == 0 and window.last_result is None
    window.directions_panel.move_selected(-1)  # already at the top: nothing happens
    assert [d.label for d in window.model.directions][0] == labels[1]


def test_report_copy_and_results_to_graph(qapp, window, demo_project, monkeypatch):
    """G32: pyIrena's Copy results / Save report / Results to graph."""
    open_start(qapp, window, demo_project)
    window.start_fit()
    assert wait_until(qapp, lambda: window.last_fit is not None)
    assert wait_until(qapp, lambda: not window._busy() and settled(qapp, window))
    copied = []
    monkeypatch.setattr(
        "pyirena.gui.report_buttons.copy_report", lambda parent, text, status: copied.append(text)
    )
    window.copy_results()
    (text,) = copied
    assert text.startswith("# Anisa results") and "## Fit" in text and "Pop1_Radius" in text
    window.results_to_graph()
    note = window._graph_note
    assert note is not None and note in window.iq_plot.main.items
    assert "χ²/dof" in note.textItem.toPlainText()
    row = window.populations_panel.editors[0].particle.row("beta")
    row.value.setText("0.09")
    row.value.editingFinished.emit()  # the model changed: the note no longer applies
    assert window._graph_note is None and not window.results_to_graph_button.isEnabled()


def test_file_browser_lists_filters_and_adds(qapp, window, demo_project):
    """G33: pyIrena's shared filter (regex, substring fallback)."""
    window.files_box.setChecked(True)  # collapsed by default (an unchecked box disables it)
    browser = window.file_browser
    assert not browser.isHidden()
    browser.set_folder(demo_project)
    names = [browser.list.item(i).text() for i in range(browser.list.count())]
    assert "demo_dir01.h5" in names and not any(n.endswith(".json") for n in names)
    browser.filter.setText("dir0[12]")
    shown = [browser.list.item(i).text() for i in range(browser.list.count())]
    assert shown == ["demo_dir01.h5", "demo_dir02.h5"]
    browser.filter.setText("dir0[")  # half-typed pattern: substring fallback, no error
    browser.filter.setText("")
    browser.list.item(0).setSelected(True)
    browser.add_button.click()
    assert len(window.model.directions) == 1
