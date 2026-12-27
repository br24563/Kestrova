"""
Every corpus lens and reference sample through a Code V sequence file and
a Zemax lens file and back (ROADMAP.md, Phase A: A5 and A6).

The lens read back must give the frozen snapshot's results to the same
round-off tolerances as the regression tests: numbers are written at full
precision, and a zoom lens goes through whole, with its zoom table and
configuration names, and odd aspheres as Code V's odd polynomial (SPS
ODD). Writing and reading must not warn, except that a surface tilted by
itself goes into the file between coordinate breaks.

A Zemax file is held to the same standard within what Kestrova writes to
one: OpticStudio's syntax for multi-configuration rows, thickness solves
and odd-asphere terms beyond r^8 has not been checked against a file it
saved, so those are written as values or left out, with a warning. Each
corpus lens may lose only those, the warning must name the loss, and the
results must still match where nothing was lost.
"""

import json
import math
import warnings

import pytest

from optics.io.lensfile import read_codev, read_zemax, write_codev, write_zemax
from optics.lens_data import configured, placement_of
from tests.corpus import check_snapshot, snapshot, snapshot_path, whole_lenses

LENSES = whole_lenses()


def moved_row(lens, warning: str) -> bool:
    """Whether this says that a surface tilted by itself, which this lens
    has, is written between coordinate breaks (nothing is lost)."""
    return any(
        warning.startswith(f"Surface {i} is tilted or decentered by itself: written between")
        and placement_of(s) is not None
        and "as a fixed value" not in warning
        for i, s in enumerate(lens.surfaces)
    )


def wide_field(lens, warning: str) -> bool:
    """Whether this says that the lens's field of 90 degrees or more, written
    as it is, may be refused by other programs (nothing is lost)."""
    return "of 90 degrees or more are written" in warning and lens.field_angle >= math.pi / 2


@pytest.mark.parametrize("lens_id", [i for i, _, _ in LENSES])
def test_lens_survives_a_code_v_file(lens_id):
    _, lens, snapshot_ids = next(entry for entry in LENSES if entry[0] == lens_id)
    text, written = write_codev(lens)
    assert [w for w in written if not (moved_row(lens, w) or wide_field(lens, w))] == []
    result = read_codev(text)
    assert result.warnings == []
    back = result.lens
    assert back.num_configurations == lens.num_configurations
    assert back.configuration_names == lens.configuration_names
    for k, snapshot_id in enumerate(snapshot_ids):
        one = configured(back, k) if back.num_configurations > 1 else back
        frozen = json.loads(snapshot_path(snapshot_id).read_text(encoding="utf-8"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            now = snapshot(one)
        check_snapshot(snapshot_id, frozen, now)


#: What a corpus lens loses in a Zemax file, and whether its results change.
ZEMAX_LIMITS = {
    "us7280289-ex1": ("odd asphere terms beyond r^8 dropped", True),
    "phone-camera-us7535658": ("odd asphere terms beyond r^8 dropped", True),
    "us8154801-ex1": ("Only configuration 1 of 3 is written", False),
    "us6181484-ex1": ("Only configuration 1 of 2 is written", False),
}
ZEMAX_SOLVE = "thickness solve written as its current value"


@pytest.mark.parametrize("lens_id", [i for i, _, _ in LENSES])
def test_lens_survives_a_zemax_file(lens_id):
    _, lens, snapshot_ids = next(entry for entry in LENSES if entry[0] == lens_id)
    text, written = write_zemax(lens)
    limit, changes_results = ZEMAX_LIMITS.get(lens_id, (None, False))
    if limit:
        assert any(limit in w for w in written)
    written = [w for w in written if not (moved_row(lens, w) or wide_field(lens, w))]
    assert [w for w in written if ZEMAX_SOLVE not in w and not (limit and limit in w)] == []
    result = read_zemax(text)
    assert result.warnings == []
    if changes_results:
        return
    # configuration 1 only: the zoom table is not written
    frozen = json.loads(snapshot_path(snapshot_ids[0]).read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        now = snapshot(result.lens)
    check_snapshot(snapshot_ids[0], frozen, now)
