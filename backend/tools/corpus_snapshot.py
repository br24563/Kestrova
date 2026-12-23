"""
Regenerate the regression corpus snapshots (tests/corpus/snapshots).

Run from backend/:

    python -m tools.corpus_snapshot            # every lens
    python -m tools.corpus_snapshot ID [ID..]  # only these

The snapshots are the engine's own results, frozen so that
tests/test_corpus_regression.py notices any change. Regenerate them only
after a change that is meant to move the numbers, and review the diff:
it shows exactly which results moved and by how much.
"""

from __future__ import annotations

import sys
import warnings

from tests.corpus import SNAPSHOT_DIR, all_lenses, snapshot, snapshot_path
from tools.compact_json import dumps


def main(argv: list[str]) -> int:
    wanted = set(argv)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for lens_id, lens in all_lenses():
        if wanted and lens_id not in wanted:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = snapshot(lens)
        path = snapshot_path(lens_id)
        path.write_text(dumps(data, 3) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(SNAPSHOT_DIR.parent.parent.parent)}")
        written += 1
    unknown = wanted - {i for i, _ in all_lenses()}
    if unknown:
        print("unknown ids:", ", ".join(sorted(unknown)))
        return 1
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
