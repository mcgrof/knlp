# SPDX-License-Identifier: MIT
"""Installed command profile for the generated-record background-job example."""

import os
from pathlib import Path

from .catalog import Catalog
from .common import atomic_json, read_json
from .demo import run


def main():
    request = read_json(os.environ["SMALL_READS_REQUEST"])
    values = Catalog().parameters("synthetic", request["parameters"])
    capture = run(values, os.environ["SMALL_READS_WORK"])
    atomic_json(Path(os.environ["SMALL_READS_OUTPUT"]) / "capture.json", capture)


if __name__ == "__main__":
    main()
