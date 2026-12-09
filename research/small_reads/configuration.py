# SPDX-License-Identifier: MIT
"""Expose actual Kconfig symbols without treating Kconfig as an I/O model."""

import os
from pathlib import Path
import tempfile
import threading

from .common import ROOT, beneath, file_digest

_LOCK = threading.Lock()


def describe(workflow, root=ROOT, parameters=None):
    import kconfiglib

    root = Path(root).resolve()
    # Kconfiglib resolves source statements against srctree. Restore the
    # caller's environment; serialize parsing rather than changing cwd.
    with _LOCK:
        previous = os.environ.get("srctree")
        os.environ["srctree"] = str(root)
        try:
            config = kconfiglib.Kconfig(str(root / "Kconfig"), warn=False)
            preset = workflow["kconfig"]["defconfig"]
            if preset:
                path = beneath(root, preset)
                if not path.is_file():
                    raise ValueError(f"Missing defconfig: {preset}")
                config.load_config(str(path))
            requested = {}
            for parameter, value in (parameters or {}).items():
                name = workflow["kconfig"]["parameter_symbols"].get(parameter)
                if name is None:
                    continue
                symbol = config.syms.get(name)
                if symbol is None or not symbol.nodes:
                    raise ValueError(f"Unknown mapped Kconfig symbol: {name}")
                desired = (
                    ("y" if value else "n") if isinstance(value, bool) else str(value)
                )
                if not symbol.set_value(desired):
                    raise ValueError(f"Kconfig rejected {name}")
                requested[name] = desired
            for name, desired in requested.items():
                if config.syms[name].str_value != desired:
                    raise ValueError(f"Kconfig dependencies or range changed {name}")
            symbols, missing = [], []
            for name in workflow["kconfig"]["symbols"]:
                symbol = config.syms.get(name)
                if symbol is None or not symbol.nodes:
                    missing.append(name)
                    continue
                symbols.append(
                    {
                        "symbol": name,
                        "type": kconfiglib.TYPE_TO_STR[symbol.type],
                        "resolved_value": symbol.str_value,
                        "dependencies": kconfiglib.expr_str(symbol.direct_dep),
                        "ranges": [
                            [lo.str_value, hi.str_value]
                            for lo, hi, condition in symbol.ranges
                            if kconfiglib.expr_value(condition)
                        ],
                        "help": "\n".join(
                            node.help or "" for node in symbol.nodes
                        ).strip(),
                        "locations": [
                            {
                                "file": (
                                    str(Path(node.filename).relative_to(root))
                                    if Path(node.filename).is_absolute()
                                    else node.filename
                                ),
                                "line": node.linenr,
                            }
                            for node in symbol.nodes
                        ],
                    }
                )
            result = {
                "defconfig": preset,
                "defconfig_sha256": file_digest(root / preset) if preset else None,
                "symbols": symbols,
                "missing_symbols": missing,
                "unrecognized_preset_symbols": [
                    name for name, _ in config.missing_syms
                ],
                "parameter_symbols": workflow["kconfig"]["parameter_symbols"],
                "limits": [
                    "Kconfig defines configuration types and dependencies; adapters define intent and measurement semantics.",
                    "A valid configuration does not prove scientific correctness or available hardware.",
                ],
            }
            if parameters is not None:
                with tempfile.TemporaryDirectory(
                    prefix="small-reads-config-"
                ) as temporary:
                    target = Path(temporary) / "resolved.config"
                    config.write_config(str(target))
                    result.update(
                        configuration_text=target.read_text(),
                        configuration_sha256=file_digest(target),
                        parameters=parameters,
                        mapped_values=requested,
                        runner_parameters={
                            k: v
                            for k, v in parameters.items()
                            if k not in workflow["kconfig"]["parameter_symbols"]
                        },
                    )
            return result
        finally:
            if previous is None:
                os.environ.pop("srctree", None)
            else:
                os.environ["srctree"] = previous
