"""
Real-ray aiming at wide field angles.

Fisheye and wide-angle lenses have strong pupil aberration: at wide angles
the real entrance pupil is far from the paraxial one, and only a narrow
band of start points sends a ray through to the stop at all. The check is
the definition of aiming itself: each aimed ray, traced on its own, must
cross the real stop at the requested point.

The lenses are corpus patents (tests/corpus/lenses), analysed here at
fields well beyond the ones the regression snapshots freeze. Field angles
are direction tangents for an object at infinity, so the widest field
traced is 89 deg (see ROADMAP.md: fields at or beyond 90 deg need direction
cosines).
"""

import json
import math

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from tests.corpus import LENS_DIR, build_lens


def _setup(lens_id, field_deg):
    entry = json.loads((LENS_DIR / f"{lens_id}.json").read_text(encoding="utf-8"))
    entry["field_deg"] = field_deg
    system = ld.to_system(build_lens(entry))
    seq = rt.build_sequence(system)
    return seq, rt.first_order(system, seq=seq)


def _tolerance(seq, fo, p0):
    # aim_rays' own convergence test: 1e-10 of the stop radius, or round-off
    # in the absolute coordinates of the rays (which, for an object at
    # infinity, start just ahead of the lens)
    z_scale = max(np.max(np.abs(p0)), max(abs(sf.z) for sf in seq.surfaces), 1.0)
    return max(1e-10 * fo.stop_semi_diameter, 64 * np.finfo(float).eps * z_scale)


# Each lens to the widest field its prescription can be traced at. For
# US 7,280,289 that is about 76 deg for the whole pupil: at 80 deg its chief
# ray is within 0.02 mm of the height where surfaces 2 and 3 of the
# transcription cross.
CASES = [
    ("us7046458-ex1", [40.0, 50.0, 60.0, 70.0, 80.0, 85.0, 89.0]),
    ("us7684127-ex1", [50.0, 60.0, 70.0, 80.0, 85.0, 89.0]),
    ("us7280289-ex1", [50.0, 60.0, 65.0, 70.0, 75.0]),
]


@pytest.mark.parametrize(
    "lens_id,field_deg", [(i, f) for i, fields in CASES for f in fields]
)
def test_aimed_rays_hit_their_stop_targets_at_wide_angles(lens_id, field_deg):
    seq, fo = _setup(lens_id, field_deg)
    px, py = rt.pupil_grid(3, "hexapolar")
    rs = fo.stop_semi_diameter
    for hy in (1.0, 0.7071):
        p0, d0, conv = rt.aim_rays(seq, fo, 0.0, hy, px, py)
        assert conv.all(), f"{lens_id} at {field_deg} deg, field {hy}"
        x, y, ok = rt._stop_coords(seq, p0, d0)
        assert ok.all()
        assert np.max(np.hypot(x - px * rs, y - py * rs)) < _tolerance(seq, fo, p0)
        # the start points lie in front of the lens: every ray meets the
        # first surface ahead of where it starts
        first = rt.trace_bundle(seq, p0, d0, clip=False).points[:, 1]
        assert np.all(np.sum((first - p0) * d0, axis=1) > 0)


def test_off_meridian_field_at_a_wide_angle():
    # a field off the y meridian (here at 45 deg azimuth, 80 deg off axis)
    seq, fo = _setup("us7046458-ex1", 80.0)
    px, py = rt.pupil_grid(3, "hexapolar")
    rs = fo.stop_semi_diameter
    h = math.sqrt(0.5)
    p0, d0, conv = rt.aim_rays(seq, fo, h, h, px, py)
    assert conv.all()
    x, y, ok = rt._stop_coords(seq, p0, d0)
    assert ok.all()
    assert np.max(np.hypot(x - px * rs, y - py * rs)) < _tolerance(seq, fo, p0)


def test_rays_the_lens_cannot_pass_stay_unconverged():
    # just beyond 80 deg the chief ray of US 7,280,289 would have to cross
    # the point where two surfaces of the transcription intersect: no start
    # point reaches the stop centre, and aiming must say so
    seq, fo = _setup("us7280289-ex1", 85.0)
    _, _, conv = rt.aim_rays(seq, fo, 0.0, 1.0, np.zeros(1), np.zeros(1))
    assert not conv[0]


def test_ordinary_lenses_keep_the_plain_iteration(monkeypatch):
    # the continuation is a fallback only: where plain Newton iteration from
    # the paraxial pupil converges, it is never called and the start plane
    # is not moved, so ordinary lenses are traced exactly as before
    from tests.test_fasttrace import six_element

    def boom(*args, **kwargs):
        raise AssertionError("continuation used on an ordinary lens")

    monkeypatch.setattr(rt, "_aim_by_continuation", boom)
    s = six_element()
    seq = rt.build_sequence(s)
    fo = rt.first_order(s, seq=seq)
    px, py = rt.pupil_grid(21)
    _, _, conv = rt.aim_rays(seq, fo, 0.0, 1.0, px, py)
    assert conv.all()


def test_start_plane_moves_only_at_wide_angles():
    seq, fo = _setup("us7046458-ex1", 89.0)
    z_ref = seq.surfaces[0].z - rt._start_offset(seq, fo)
    for deg in (0.0, 30.0, 63.0):
        d = np.array([0.0, math.sin(math.radians(deg)), math.cos(math.radians(deg))])
        assert rt._start_setback(seq, fo, d, z_ref) == 0.0
    d = np.array([0.0, math.sin(math.radians(64.0)), math.cos(math.radians(64.0))])
    assert rt._start_setback(seq, fo, d, z_ref) > 0.0
