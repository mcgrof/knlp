# SPDX-License-Identifier: MIT
"""Import chosen modules of an installed package from patched copies.

Python imports this file at start when its directory is on PYTHONPATH.
PKV_OVERLAY_DIR names a directory that holds patched copies under
their package paths, for example sglang/srt/managers/cache_controller.py.
A module that has a copy there is loaded from the copy; every other
module comes from the installed environment, which stays untouched.
Each redirected import appends one line to PKV_OVERLAY_LOG with the
process, the module, the file and its SHA-256, as proof of what ran.
"""

import hashlib
import importlib.abc
import importlib.util
import os
import sys

_ROOT = os.environ.get("PKV_OVERLAY_DIR")
_LOG = os.environ.get("PKV_OVERLAY_LOG")


class _Overlay(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        candidate = os.path.join(_ROOT, *fullname.split(".")) + ".py"
        if not os.path.isfile(candidate):
            return None
        if _LOG:
            with open(candidate, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            with open(_LOG, "a") as f:
                f.write(f"{os.getpid()} {fullname} {candidate} {digest}\n")
        return importlib.util.spec_from_file_location(fullname, candidate)


if _ROOT and os.path.isdir(_ROOT):
    sys.meta_path.insert(0, _Overlay())
