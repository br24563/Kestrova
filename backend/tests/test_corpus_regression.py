"""
Corpus layer 2: regression against frozen snapshots of the engine.

These are NOT validation. Each snapshot (tests/corpus/snapshots) is the
engine's own output for a corpus lens or reference sample: first-order
data, real-ray image intercepts at every field and wavelength, per-field
spot and distortion, and polychromatic MTF. A failure means a result
moved. If the change was intended, regenerate with

    python -m tools.corpus_snapshot

from backend/ and review the diff. The independent checks are in
tests/test_corpus_published.py and tests/test_reference_lenses.py.

Tolerances absorb round-off differences between platforms and NumPy
versions (and between the compiled and NumPy ray traces), nothing more.
They were set from the snapshots' own noise floor: nudging every radius
and spacing by 1e-13..1e-11 relative moves no value by more than about a
tenth of its tolerance. The widest field (the fisheye at 89 deg, near
grazing incidence, where its field ended when they were set) sets the RMS
spot and MTF tolerances.
"""

import json
import warnings

import pytest

from tests.corpus import (
    REGENERATE,
    all_lenses,
    check_field_spots,
    check_first_order,
    check_mtf,
    check_real_rays,
    snapshot,
    snapshot_path,
)

LENSES = all_lenses()


@pytest.fixture(scope="module", params=[i for i, _ in LENSES])
def pair(request):
    lens = dict(LENSES)[request.param]
    path = snapshot_path(request.param)
    assert path.exists(), f"no snapshot for {request.param}: {REGENERATE}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        now = snapshot(lens)
    return request.param, json.loads(path.read_text(encoding="utf-8")), now


def test_first_order(pair):
    check_first_order(*pair)


def test_real_rays(pair):
    check_real_rays(*pair)


def test_field_spots(pair):
    check_field_spots(*pair)


def test_mtf(pair):
    check_mtf(*pair)


def test_every_lens_has_a_snapshot_and_no_snapshot_is_orphaned():
    from tests.corpus import SNAPSHOT_DIR

    ids = {i for i, _ in LENSES}
    files = {p.stem for p in SNAPSHOT_DIR.glob("*.json")}
    assert ids <= files, f"missing snapshots {sorted(ids - files)}: {REGENERATE}"
    assert files <= ids, f"snapshots without a lens: {sorted(files - ids)}"


def test_every_corpus_lens_runs_on_the_compiled_kernel():
    # Phase 1's speed criterion: whole lenses, aspheres included, trace at
    # compiled speed. Without Numba the NumPy trace gives the same results.
    from optics import _fasttrace as ft
    from optics import lens_data as ld
    from optics import raytrace as rt

    if not ft.AVAILABLE:
        pytest.skip("Numba is not installed")
    slow = [i for i, lens in LENSES if not ft.supports(rt.build_sequence(ld.to_system(lens)))]
    assert not slow, f"traced by NumPy, not the kernel: {slow}"
