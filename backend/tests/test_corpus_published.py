"""
Corpus layer 1: the engine against the values each patent states.

These are independent checks: the patent's numbers were computed by its
designer, not by this engine. Each holds to half the stated value's last
printed digit plus how far the rounding of the printed prescription can
move it (``tests.corpus.rounding_tolerance``). A mistyped radius, spacing
or index moves the focal length, so these checks also guard the
transcription. See tests/corpus/__init__.py.
"""

from pathlib import Path

import pytest

from tests.corpus import (
    corpus_entries,
    printed_value,
    stated_quantity,
    tolerance,
)

#: Lenses whose patent states no first-order value that can be computed to
#: its printed digits, each with the reason.
NOTHING_STATED = {
    "us4265510-sys10": "states only f = 1 and F/2.6, for tilted mirrors 3.6 deg off axis",
}

ENTRIES = corpus_entries()
CHECKS = [(e["id"], name) for e in ENTRIES for name in e["stated"]]
BY_ID = {e["id"]: e for e in ENTRIES}


def test_entries_are_cited_and_unique():
    ids = [e["id"] for e in ENTRIES]
    assert len(ids) == len(set(ids))
    for e in ENTRIES:
        assert e["citation"] and e["url"].startswith("https://"), e["id"]
        if e["id"] in NOTHING_STATED:
            # its transcription is guarded by the file it names instead
            assert not e["stated"] and e["stated_unmatched"], e["id"]
            check = Path(__file__).parents[1] / e["checked_by"]
            assert e["id"] in check.read_text(encoding="utf-8"), e["id"]
            continue
        assert e["stated"], f"{e['id']} states nothing to check"


@pytest.mark.parametrize("lens_id,name", CHECKS)
def test_stated_value(lens_id, name):
    entry = BY_ID[lens_id]
    computed = stated_quantity(entry, name)
    printed = printed_value(entry, name)
    tol = tolerance(entry, name)
    assert abs(computed - printed) <= tol, (
        f"{lens_id} {name}: computed {computed:.6g}, the patent prints "
        f"{entry['stated'][name]['printed']} (tolerance {tol:.3g})"
    )


def test_rounding_tolerance_is_not_vacuous():
    # the tolerance must stay well below the value it guards, or the check
    # would pass whatever the transcription
    for lens_id, name in CHECKS:
        entry = BY_ID[lens_id]
        assert tolerance(entry, name) < 0.1 * abs(printed_value(entry, name)), (lens_id, name)


UNMATCHED = [(e["id"], name) for e in ENTRIES for name in e.get("stated_unmatched", {})]


@pytest.mark.parametrize("lens_id,name", UNMATCHED)
def test_unmatched_values_are_explained_and_their_record_is_current(lens_id, name):
    # A value a patent prints that the engine does not reproduce is kept in
    # "stated_unmatched" with the reason and what the engine computes. It
    # is not a check of the patent, but the record must stay true.
    record = BY_ID[lens_id]["stated_unmatched"][name]
    assert len(record.get("note", "")) > 40, f"{lens_id} {name}: explain the mismatch"
    computed = record["computed"]
    decimals = len(computed.split(".")[1]) if "." in computed else 0
    now = stated_quantity(BY_ID[lens_id], name)
    assert abs(now - float(computed)) <= 0.5 * 10.0**-decimals + 1e-12, (
        f"{lens_id} {name}: the engine now gives {now:.6g}, the record says {computed}"
    )
