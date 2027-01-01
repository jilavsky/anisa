"""Shots for docs/tools/main-window.md.

Dataset: testdata/prolate (synthetic, known truth in TRUTH.txt), fitted from its perturbed start.
The callout numbers match the legend on the page.
"""

from __future__ import annotations

from ._common import Context, draw_callouts, shot, widget_rect
from ._package import open_fitted_window


@shot("main-window-01-window")
def window(ctx: Context):
    w = open_fitted_window(ctx)
    marks = [
        (1, widget_rect(w.directions_box, w), "tr", (-14, 12)),
        (2, widget_rect(w.settings_box, w), "tr", (-14, 0)),
        (3, widget_rect(w.populations_box, w), "tr", (-14, 12)),
        (4, widget_rect(w.calculate_button, w), "l", (14, 0)),
        (5, widget_rect(w.dof_label, w), "r", (40, 0)),
        (6, widget_rect(w.uncertainty_button, w), "r", (-14, 0)),
        (7, widget_rect(w.iq_plot.graphics, w), "tl", (40, 40)),
        (8, widget_rect(w.iq_plot.fit_status, w), "r", (-20, 0)),
    ]
    image = w.grab()
    w.shutdown_threads()
    return draw_callouts(image, marks)
