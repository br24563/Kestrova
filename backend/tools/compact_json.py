"""
JSON with few line breaks, for the data files kept in the repository.

``dumps(obj, depth)`` puts each entry of the outer ``depth`` levels on its
own line and packs everything below them, so a file stays reviewable
without one line per number. The tools that write the glass catalog, the
corpus snapshots and the reference data use it.
"""

from __future__ import annotations

import hashlib
import json


def dumps(obj, depth: int) -> str:
    """JSON with line breaks only in the outer ``depth`` levels."""
    if depth == 0 or not isinstance(obj, (dict, list)) or not obj:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if isinstance(obj, dict):
        rows = [
            json.dumps(k, ensure_ascii=False) + ":" + dumps(v, depth - 1)
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(rows) + "\n}"
    return "[\n" + ",\n".join(dumps(v, depth - 1) for v in obj) + "\n]"


def input_digest(zmx: str, design: dict) -> str:
    """Of what the results are computed from (read_text has made the line
    endings the same on every platform)."""
    text = zmx + json.dumps(design, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
