"""Shots for docs/tools/anisotropy.md.

Dataset: testdata/prolate, fitted; the Anisotropy tab with its default scan (polar view).
"""

from __future__ import annotations

from ._common import Context, shot
from ._package import open_fitted_window


@shot("anisotropy-01-polar")
def polar(ctx: Context):
    w = open_fitted_window(ctx)
    w.tabs.setCurrentWidget(w.anisotropy_tab)
    ctx.wait_until(lambda: w._aniso_thread is None and not w._aniso_stale, timeout=120)
    ctx.settle(60)
    image = w.tabs.grab()
    w.shutdown_threads()
    return image
