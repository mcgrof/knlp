# SPDX-License-Identifier: MIT
"""Run the teaching workload or inspect a workflow selected with Kconfig."""

import argparse
import json
from pathlib import Path

from .service import Service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--state-root", required=True, type=Path)
    args = parser.parse_args()
    values = {}
    for line in args.config.read_text().splitlines():
        if line.startswith("CONFIG_SMALL_READS_") and "=" in line:
            key, raw = line.split("=", 1)
            values[key.removeprefix("CONFIG_SMALL_READS_")] = json.loads(raw)
    service = Service(args.state_root, values.get("OPERATOR_CONFIG") or None)
    workflow = values.get("WORKFLOW", "synthetic")
    if workflow == "synthetic":
        mapping = {
            "POLICY": "policy",
            "RECORDS": "records",
            "RECORD_BYTES": "record_bytes",
            "BATCH_SIZE": "batch_size",
        }
        result = service.run_cpu_demo(
            {target: values[key] for key, target in mapping.items() if key in values}
        )
    else:
        result = service.describe_workflow(workflow)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
