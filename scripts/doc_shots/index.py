"""Shots for the home page, docs/index.md.

Dataset: testdata/prolate (synthetic, known truth in TRUTH.txt), fitted from its perturbed start.
"""

from __future__ import annotations

from ._common import Context, shot
from ._package import open_fitted_window


@shot("index-01-main-window")
def main_window(ctx: Context):
    window = open_fitted_window(ctx)
    image = window.grab()
    window.shutdown_threads()
    return image
