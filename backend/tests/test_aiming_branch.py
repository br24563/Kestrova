"""
Ray aiming finds the ray that belongs to the pupil, not another one.

Beyond the pupil's edge a strongly curved lens can fold the beam over, so
more than one starting ray crosses the stop at a given point. The right one
is connected to the axis: walking the field out from the axis, then the
stop point out from its centre, leads to it without crossing a fold. So

- its neighbours in the pupil start next to it, in order;
- the map from starting rays to stop points has the orientation it has on
  the axis (a fold turns it over).

Newton's method from the paraxial pupil can land on another: at the edge of
the field of US 4,787,724 the ray at -0.98 of the pupil met the image at
-76.3 mm, between neighbours at 58.6 and 58.3 mm. Those rays pass surfaces
that cross, so they appear only since such rays are traced
(test_backwards_rays).
"""

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.fields import resolve_fields
from tools.reference_inputs import reference_lenses

LENSES = dict(reference_lenses())


def setup(lens_id):
    tracing, _ = resolve_fields(ld.to_system(LENSES[lens_id]))
    seq = rt.build_sequence(tracing)
    return seq, rt.first_order(tracing, seq=seq)


def orientation(seq, fo, p0, d0):
    """Sign of the determinant of the map from starting rays to stop
    points, by moving each ray along x and across it (fields lie along y)."""
    e1 = np.tile([1.0, 0.0, 0.0], (len(p0), 1))
    e2 = np.cross(d0, e1)
    x, y, ok = rt._stop_coords(seq, p0, d0)
    assert ok.all()
    J = []
    for e in (e1, e2):
        if seq.object_infinite:
            h = 1e-6 * fo.entrance_pupil_semi_diameter
            xe, ye, _ = rt._stop_coords(seq, p0 + h * e, d0)
        else:
            d = d0 + 1e-7 * e
            xe, ye, _ = rt._stop_coords(
                seq, p0, d / np.linalg.norm(d, axis=1, keepdims=True)
            )
        J += [xe - x, ye - y]
    return np.sign(J[0] * J[3] - J[2] * J[1])


def axis_orientation(seq, fo):
    p0, d0, ok = rt.aim_rays(seq, fo, 0.0, 0.0, np.zeros(1), np.zeros(1))
    assert ok.all()
    return orientation(seq, fo, p0, d0)[0]


@pytest.mark.parametrize("compiled", [True, False])
def test_a_fan_of_rays_starts_in_order(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr("optics._fasttrace.AVAILABLE", False)
    seq, fo = setup("us4787724-ex1")
    py = np.linspace(-1.0, 1.0, 101)  # includes -0.98
    p0, d0, ok = rt.aim_rays(seq, fo, 0.0, 1.0, 0 * py, py)
    assert ok.all()
    steps = np.diff(p0[:, 1])
    assert np.all(steps > 0) or np.all(steps < 0)
    image = rt.trace_bundle(seq, p0, d0, clip=False).image[:, 1]
    assert np.abs(np.diff(image)).max() < 0.3e-3


@pytest.mark.parametrize("lens_id, hy", [
    ("us4787724-ex1", 1.0),
    ("us5808804-ex1", 0.85),
    ("us5808804-ex1", 1.0),
    # the fisheye, near the end of its field and far beyond where the
    # direct guess for the chief ray can be trusted
    ("us7046458-ex1", 0.35),
    ("us7046458-ex1", 1.0),
    ("us7684127-ex1", 1.0),
])  # fmt: skip
def test_aimed_rays_lie_on_the_axis_side_of_every_fold(lens_id, hy):
    seq, fo = setup(lens_id)
    r = np.array([0.3, 0.6, 0.8, 0.9, 0.94, 0.96, 0.98, 1.0])
    th = np.linspace(-np.pi / 2, np.pi / 2, 25)
    px, py = np.outer(r, np.cos(th)).ravel(), np.outer(r, np.sin(th)).ravel()
    p0, d0, ok = rt.aim_rays(seq, fo, 0.0, hy, px, py)
    assert ok.all()
    assert np.all(orientation(seq, fo, p0, d0) == axis_orientation(seq, fo))


#: Surfaces tilted and decentered by themselves.
NOT_CENTRED = {"us4265510-sys10"}


@pytest.mark.parametrize("lens_id", sorted(set(LENSES) - NOT_CENTRED))
def test_the_orientation_on_the_axis_of_a_centred_lens_needs_no_trace(lens_id):
    seq, fo = setup(lens_id)
    assert rt._centred(seq)
    step = 1e-6 * (fo.entrance_pupil_semi_diameter if seq.object_infinite else 1.0)
    assert rt._traced_axis_side(seq, fo, step) == rt._axis_side(seq, fo, step) == 1.0


def test_a_tilted_lens_is_not_centred():
    seq, _ = setup("geiser-triplet")
    seq.surfaces[2].rotation = rt._rotation(0.01, 0.0, 0.0)
    assert not rt._centred(seq)
    for lens_id in NOT_CENTRED:
        assert not rt._centred(setup(lens_id)[0])
