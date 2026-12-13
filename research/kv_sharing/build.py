# SPDX-License-Identifier: MIT
"""Package the installed tools and the local imports of selected runners."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

from .catalog import CATALOG, ROOT, HERE, SCHEMA, entry
from .service import TOOLS


def selected(path):
    # Read the resolved .config or an explicit defconfig (all options default n).
    enabled = {s[:-2] for s in path.read_text().splitlines() if s.endswith("=y")}
    if "CONFIG_KNLP_KV_SHARING" not in enabled:
        raise ValueError("enable CONFIG_KNLP_KV_SHARING first")
    chosen = {key for key in CATALOG if "CONFIG_KV_SHARING_" + key.upper() in enabled}
    if not chosen or any(
        name.startswith("CONFIG_KV_SHARING_")
        and name.removeprefix("CONFIG_KV_SHARING_").lower() not in chosen
        for name in enabled
    ):
        raise ValueError("select one or more known adapters")
    return sorted(chosen)


def imports(module, path):
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            name = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), package
            )
            yield name
            for alias in node.names:
                yield name + "." + alias.name


def closure(entries):
    seen = set()
    pending = list(entries)
    while pending:
        module = pending.pop()
        if module in seen or not module.startswith("research."):
            continue
        seen.add(module)
        base = ROOT.joinpath(*module.split("."))
        path = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
        if not path.is_file():
            if module in entries:
                raise ValueError("missing runner " + module)
            continue  # imported symbol, not a local submodule
        yield path
        pending.extend(imports(module, path))
        pending.append(module.rpartition(".")[0])


def build(keys, out):
    if not keys or not set(keys) <= CATALOG.keys():
        raise ValueError("unknown or empty algorithm selection")
    specs = {key: CATALOG[key] for key in sorted(set(keys))}
    modules = {"research.kv_sharing.__main__", "research.kv_sharing.worker"}
    for spec in specs.values():
        modules.add("research.kv_sharing.adapters." + spec["adapter"])
        if entry(spec):
            modules.add(entry(spec))
    paths = set(closure(modules))
    paths.update(
        [
            ROOT / "LICENSE",
            ROOT / "COPYING",
            ROOT / "LICENSES/GPL-2.0",
            ROOT / "LICENSES/preferred/MIT",
        ]
    )
    files = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    files["research/kv_sharing/catalog.json"] = (
        json.dumps(specs, indent=2) + "\n"
    ).encode()
    files["requirements.txt"] = (HERE / "requirements.txt").read_bytes()
    manifest = {
        "schema": SCHEMA,
        "algorithms": list(specs),
        "paper_ids": {k: s["paper_id"] for k, s in specs.items()},
        "tools": list(TOOLS),
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())},
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    if os.path.lexists(out):
        if (
            out.is_symlink()
            or not (out / "manifest.json").is_file()
            or (out / "manifest.json").read_bytes() != files["manifest.json"]
        ):
            raise ValueError("select a fresh output directory")
        if any(
            (out / k).is_symlink() or (out / k).read_bytes() != v
            for k, v in files.items()
        ):
            raise ValueError("previous bundle was modified")
        return manifest
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        for path, data in files.items():
            dest = Path(tmp) / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        os.rename(tmp, out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--algorithm", choices=sorted(CATALOG), action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.algorithm or selected(args.config), args.out)
    print(
        json.dumps(
            {"algorithms": manifest["algorithms"], "files": len(manifest["files"])}
        )
    )


if __name__ == "__main__":
    main()
