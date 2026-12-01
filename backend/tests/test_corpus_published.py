"""
Corpus layer 1: the engine against the values each patent states.

These are independent checks: the patent's numbers were computed by its
designer, not by this engine. Each holds to half the stated value's last
printed digit plus how far the rounding of the printed prescription can
move it (``tests.corpus.rounding_tolerance``). A mistyped radius, spacing
or index moves the focal length, so these checks also guard the
transcription. See tests/corpus/__init__.py.
"""

import pytest

from tests.corpus import (
    corpus_entries,
    printed_value,
    stated_quantity,
    tolerance,
)

ENTRIES = corpus_entries()
CHECKS = [(e["id"], name) for e in ENTRIES for name in e["stated"]]
BY_ID = {e["id"]: e for e in ENTRIES}


def test_entries_are_cited_and_unique():
    ids = [e["id"] for e in ENTRIES]
    assert len(ids) == len(set(ids))
    for e in ENTRIES:
        assert e["citation"] and e["url"].startswith("https://"), e["id"]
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
