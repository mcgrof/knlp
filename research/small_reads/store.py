# SPDX-License-Identifier: MIT
"""Content-addressed evidence; mutable job state is handled separately."""

from pathlib import Path

from .common import atomic_json, digest, identifier, locked, read_json
from .schema import validate


class Store:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def put(self, category, value):
        identifier(category)
        record_id = category + "-" + digest(value)[:32]
        path = self.root / category / (record_id + ".json")
        with locked(self.root / "records.lock"):
            if path.exists():
                if read_json(path) != value:
                    raise ValueError("Stored evidence identity mismatch")
            else:
                atomic_json(path, value)
        return record_id

    def get(self, record_id):
        identifier(record_id)
        category = record_id.split("-", 1)[0]
        path = self.root / category / (record_id + ".json")
        value = read_json(path)
        if record_id != category + "-" + digest(value)[:32]:
            raise ValueError("Evidence digest mismatch")
        return value

    def capture(self, value):
        return self.put("capture", validate("capture", value))

    def list(self, category):
        identifier(category)
        return [
            (p.stem, self.get(p.stem))
            for p in sorted((self.root / category).glob("*.json"))
        ]
