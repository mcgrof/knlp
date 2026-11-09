# SPDX-License-Identifier: MIT
"""Which learning rate each optimizer update uses.

The Cartridges library builds Adam at the peak rate and sets the rate
from its scheduler only after each update, as ``get_lr(peak, n)`` with
``n`` the number of updates already taken before that one. So update 0
runs at the peak rate and update ``n >= 1`` at ``get_lr(peak, n - 1)``:
a run with 200 warmup steps takes its first step at the peak, then
restarts the warmup at its floor. This is the ``legacy`` schedule; every
result of the library recipe so far used it.

The ``intended`` schedule sets the rate before each update, so update
``n`` uses ``get_lr(peak, n)``. It is a pure function of the update
index, so a run resumed at update ``k`` with its optimizer state follows
the same rates as one that never stopped.
"""

from __future__ import annotations

from typing import Callable

SEMANTICS = {"legacy": "library-v1", "intended": "intended-v2"}


def lr_for_update(
    get_lr: Callable[[float, int], float] | None,
    peak: float,
    update: int,
    semantics: str,
) -> float:
    """The rate used by optimizer update ``update`` (0-based)."""
    if semantics not in SEMANTICS:
        raise ValueError(f"unknown LR semantics {semantics!r}")
    if update < 0:
        raise ValueError("updates count from 0")
    if get_lr is None:
        return peak
    if semantics == "intended":
        return get_lr(peak, update)
    return peak if update == 0 else get_lr(peak, update - 1)
