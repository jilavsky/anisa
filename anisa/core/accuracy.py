"""
Accuracy warnings: a resolution cap that binds is reported, never silent (CLAUDE.md).

The engine computes inside caches and worker threads, where a plain ``warnings.warn`` reaches
nobody who is looking: a cached result does not warn again, a warning raised in a GUI worker
thread goes to a console nobody sees, and an MCP agent gets only the numbers. So the caps call
:func:`cap_warning`, which records the message in the active :func:`collect` block of the
current thread. The engine stores the messages with each cached result and returns them in
``ModelResult.warnings``; it then re-issues them as ``RuntimeWarning`` in the calling thread,
so the command line and scripts still see them on stderr. Outside a :func:`collect` block
(a direct call of a resolution function) :func:`cap_warning` warns at once.

Plain Python; no numpy, no Qt.
"""

from __future__ import annotations

import contextlib
import threading
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

__all__ = ["Note", "cap_warning", "collect", "merge"]

_local = threading.local()


@dataclass(frozen=True)
class Note:
    """One recorded warning. Notes with the same ``key`` (the cause, e.g. which cap) are
    merged, keeping the one with the largest ``severity`` (e.g. the most nodes needed), so a
    cap that binds in every Q band and direction is reported once, for its worst case."""

    key: str
    severity: float
    message: str


def cap_warning(
    message: str, *, key: str | None = None, severity: float = 0.0, stacklevel: int = 2
) -> None:
    """Report that a resolution cap bound (or that accuracy is otherwise reduced).

    Inside :func:`collect` (in this thread) the message is recorded; otherwise it is issued as a
    ``RuntimeWarning``.
    """
    stack = getattr(_local, "stack", None)
    if stack:
        stack[-1].append(Note(key or message, float(severity), message))
    else:
        warnings.warn(message, RuntimeWarning, stacklevel=stacklevel + 1)


@contextlib.contextmanager
def collect() -> Iterator[list[Note]]:
    """Record the :func:`cap_warning` messages of this thread in the yielded list.

    Blocks nest: an inner block's messages are also passed on to the enclosing one.
    """
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    notes: list[Note] = []
    stack.append(notes)
    try:
        yield notes
    finally:
        stack.pop()
        if stack:
            stack[-1].extend(notes)


def merge(notes: Iterable[Note]) -> list[Note]:
    """One note per ``key``, the most severe, in the order the keys were first seen."""
    worst: dict[str, Note] = {}
    for note in notes:
        kept = worst.get(note.key)
        if kept is None or note.severity > kept.severity:
            worst[note.key] = note
    return list(worst.values())
