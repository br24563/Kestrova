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
grazing incidence) sets the RMS spot and MTF tolerances.
"""

import json
import warnings

import numpy as np
import pytest

from tests.corpus import all_lenses, snapshot, snapshot_path

LENSES = all_lenses()
REGENERATE = "regenerate with `python -m tools.corpus_snapshot` if the change was intended"


@pytest.fixture(scope="module", params=[i for i, _ in LENSES])
def pair(request):
    lens = dict(LENSES)[request.param]
    path = snapshot_path(request.param)
    assert path.exists(), f"no snapshot for {request.param}: {REGENERATE}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        now = snapshot(lens)
    return request.param, json.loads(path.read_text(encoding="utf-8")), now


def _same(lens_id, what, frozen, now, rtol, atol):
    if frozen is None or now is None:
        assert frozen is None and now is None, f"{lens_id} {what}: {frozen} -> {now}; {REGENERATE}"
        return
    np.testing.assert_allclose(
        now, frozen, rtol=rtol, atol=atol, err_msg=f"{lens_id} {what} moved; {REGENERATE}"
    )


def test_first_order(pair):
    lens_id, frozen, now = pair
    assert frozen["first_order"].keys() == now["first_order"].keys()
    for name, value in frozen["first_order"].items():
        _same(lens_id, name, value, now["first_order"][name], 1e-9, 1e-12)


def test_real_rays(pair):
    lens_id, frozen, now = pair
    assert frozen["pupil_points"] == [list(p) for p in now["pupil_points"]]
    for fi, (fz, fn) in enumerate(zip(frozen["rays"], now["rays"])):
        for wi, (wz, wn) in enumerate(zip(fz, fn)):
            for pi, (a, b) in enumerate(zip(wz, wn)):
                # 1e-11 m on image coordinates: round-off, not optics
                _same(lens_id, f"ray field {fi} wl {wi} pupil {pi}", a, b, 1e-9, 1e-11)


def test_field_spots(pair):
    lens_id, frozen, now = pair
    assert len(frozen["fields"]) == len(now["fields"])
    for fi, (a, b) in enumerate(zip(frozen["fields"], now["fields"])):
        _same(lens_id, f"chief ray field {fi}", a["chief"], b["chief"], 1e-9, 1e-11)
        _same(lens_id, f"RMS spot field {fi}", a["rms_spot"], b["rms_spot"], 5e-6, 1e-12)
        _same(lens_id, f"distortion field {fi}", a["distortion"], b["distortion"], 1e-7, 1e-10)
        _same(lens_id, f"vignetting field {fi}", a["vignetted"], b["vignetted"], 0, 1e-9)


def test_mtf(pair):
    lens_id, frozen, now = pair
    for fi, (a, b) in enumerate(zip(frozen["mtf"], now["mtf"])):
        if a is None or b is None:
            assert a is None and b is None, f"{lens_id} MTF field {fi}; {REGENERATE}"
            continue
        _same(lens_id, f"tangential MTF field {fi}", a["tangential"], b["tangential"], 0, 1e-6)
        _same(lens_id, f"sagittal MTF field {fi}", a["sagittal"], b["sagittal"], 0, 1e-6)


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
