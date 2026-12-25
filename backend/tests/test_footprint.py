"""
Beam footprints (optics.footprint) against exact geometry.

- Perfect thin lenses, the stop in front, a collimated beam of radius a at
  the angle theta: a surface at the distance d behind the stop is met in a
  circle of radius a centred d tan(theta) from the axis; behind a lens of
  focal length f the circle shrinks as 1 - z / f and its centre follows the
  chief ray, bent by its height over f.
- A plane tilted by alpha stretches the circle of an axial beam to an
  ellipse, 1 / cos(alpha) longer across the tilt axis.
- A beam of radius a whose centre lies c from the axis passes a clear
  aperture of radius R in the common area of two circles.
- What the footprint calls passed is what the ray trace passes.
"""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from optics import lens_data as ld
from optics import raytrace as rt
from optics.fields import field_summary, pupil_samples, resolve_fields
from optics.footprint import footprint
from optics.lens_data import LensData, LensSurface, ZoomRow
from optics.models import FieldPoint
from tests.corpus import all_lenses

WL = 587.56e-9
A, D, F, THETA = 2e-3, 0.02, 0.1, math.radians(10.0)


def relay_lens(clear=None, **kw):
    """Stop, D behind it a perfect lens, a dummy surface halfway to the image."""
    data = dict(
        surfaces=[
            LensSurface(label="Stop", is_stop=True, semi_diameter=A, thickness=D),
            LensSurface(label="L", surface_type="paraxial", focal_length=F,
                        semi_diameter=clear, thickness=F / 2),
            LensSurface(label="Dummy", thickness=F / 2),
        ],
        object_distance=None, field_angle=THETA,
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )
    data.update(kw)
    return LensData(**data)


def outline(beam):
    return np.array([p for p in beam["outline"] if p is not None])


def circle(points):
    """Centre and radius range of points on a circle."""
    c = 0.5 * (points.max(axis=0) + points.min(axis=0))
    r = np.hypot(*(points - c).T)
    return c, r.min(), r.max()


@pytest.mark.parametrize(
    "surface, centre, radius",
    [
        (0, 0.0, A),  # the stop
        (1, D * math.tan(THETA), A),  # the lens
        # behind it the chief ray's slope is tan(theta) (1 - D / F)
        (2, D * math.tan(THETA) + F / 2 * math.tan(THETA) * (1 - D / F), A / 2),
        (3, F * math.tan(THETA), 0.0),  # the image: a point
    ],
)
def test_circle_of_a_perfect_lens(surface, centre, radius):
    out = footprint(relay_lens(), surface)
    assert [b["field"] for b in out["beams"]] == [0, 1, 2]
    axis, edge = out["beams"][0], out["beams"][2]
    for beam, c0 in ((axis, 0.0), (edge, centre)):
        c, r0, r1 = circle(outline(beam))
        assert c == pytest.approx([0.0, c0], abs=1e-9)
        assert r0 == pytest.approx(radius, abs=1e-9)
        assert r1 == pytest.approx(radius, abs=1e-9)
        assert beam["chief"] == pytest.approx([0.0, c0], abs=1e-9)
        assert beam["max_radius"] == pytest.approx(c0 + radius, abs=1e-9)
        assert set(beam["status"]) == {"passed"}
        assert beam["passed_fraction"] == pytest.approx(1.0)
    assert out["max_radius"] == pytest.approx(centre + radius, abs=1e-9)


def test_what_surfaces_are_called():
    lens = relay_lens()
    assert footprint(lens, 0)["surface_name"] == "Surface 0 (Stop)"
    assert footprint(lens, 3)["surface_name"] == "Image"
    # a dummy has no aperture to clip with, nor has the image
    assert footprint(lens, 2)["clear_aperture"] is None
    assert footprint(lens, 3)["clear_aperture"] is None
    clear = footprint(lens, 1)["clear_aperture"]
    assert clear["automatic"]
    assert clear["semi_diameter"] == pytest.approx(
        footprint(lens, 1)["max_radius"], rel=1e-6
    )
    assert not footprint(relay_lens(clear=3e-3), 1)["clear_aperture"]["automatic"]


def test_tilted_plane_stretches_the_circle():
    alpha = math.radians(40.0)
    lens = LensData(
        surfaces=[
            LensSurface(is_stop=True, semi_diameter=A, thickness=D),
            LensSurface(surface_type="coordinate_break", tilt_x=alpha),
            LensSurface(material="N-BK7", thickness=0.01),
            LensSurface(thickness=0.05),
        ],
        object_distance=None, object_height=0.0, field_angle=0.0,
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )
    x, y = outline(footprint(lens, 2)["beams"][0]).T
    assert np.abs(x).max() == pytest.approx(A, rel=1e-9)
    assert np.abs(y).max() == pytest.approx(A / math.cos(alpha), rel=1e-9)
    with pytest.raises(ValueError, match="coordinate break"):
        footprint(lens, 1)


def overlap(a, r, c):
    """Common area of circles of radii a and r, c apart, over pi a^2."""
    p = (c * c + a * a - r * r) / (2 * c * a)
    q = (c * c + r * r - a * a) / (2 * c * r)
    tri = 0.5 * math.sqrt((-c + a + r) * (c + a - r) * (c - a + r) * (c + a + r))
    return (a * a * math.acos(p) + r * r * math.acos(q) - tri) / (math.pi * a * a)


def test_clear_aperture_cuts_the_beam():
    clear = 4e-3
    lens = relay_lens(clear=clear)
    c = D * math.tan(THETA)
    out = footprint(lens, 1, rings=20)
    edge = out["beams"][2]
    assert edge["passed_fraction"] == pytest.approx(overlap(A, clear, c), abs=0.01)
    r = np.hypot(edge["x"], edge["y"])
    status = np.array(edge["status"])
    assert np.all(r[status == "passed"] <= clear * (1 + 1e-9))
    assert np.all(r[status == "blocked_here"] > clear)
    assert set(status) == {"passed", "blocked_here"}
    assert edge["arrived_fraction"] == pytest.approx(1.0)
    n = int((status == "blocked_here").sum())
    assert edge["lost"] == [{"surface": 1, "reason": "aperture", "rays": n}]
    # the beam seen before and after the lens that blocks it
    before = footprint(lens, 0, rings=20)["beams"][2]
    assert before["status"].count("blocked_after") == n
    assert before["arrived_fraction"] == pytest.approx(1.0)
    after = footprint(lens, 2, rings=20)["beams"][2]
    assert after["status"].count("blocked_before") == n
    assert after["arrived_fraction"] == pytest.approx(edge["passed_fraction"])
    # rays that never arrive do not count towards the size of the beam
    lit = np.array(after["status"]) == "passed"
    assert after["max_radius"] < np.hypot(after["x"], after["y"])[~lit].max()


def test_obscuration_and_shaped_aperture():
    lens = relay_lens()
    lens.surfaces[1].obscuration_semi = 1e-3
    lens.surfaces[1].aperture_shape = "rectangular"
    lens.surfaces[1].aperture_half_x = 1.5e-3
    lens.surfaces[1].aperture_half_y = 1.0
    out = footprint(lens, 1, rings=12)
    clear = out["clear_aperture"]
    assert clear["shape"] == "rectangular"
    assert (clear["half_x"], clear["half_y"]) == (1.5e-3, 1.0)
    assert clear["obscuration"] == 1e-3
    axis = out["beams"][0]
    x, y = np.array(axis["x"]), np.array(axis["y"])
    inside = (np.hypot(x, y) >= 1e-3) & (np.abs(x) <= 1.5e-3)
    assert np.array_equal(np.array(axis["status"]) == "passed", inside)
    assert axis["chief"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert axis["chief_status"] == "blocked_here"


def test_vignetting_factors_shrink_the_beam():
    lens = relay_lens(
        fields=[FieldPoint(), FieldPoint(y=THETA, vuy=0.4, vly=0.2, vux=0.1, vlx=0.1)],
    )
    edge = footprint(lens, 1)["beams"][1]
    x, y = outline(edge).T
    c = D * math.tan(THETA)
    assert [y.min(), y.max()] == pytest.approx([c - 0.8 * A, c + 0.6 * A], abs=1e-9)
    assert [x.min(), x.max()] == pytest.approx([-0.9 * A, 0.9 * A], abs=1e-9)
    assert edge["pupil_fraction"] == pytest.approx(0.9 * 0.7)


@pytest.mark.parametrize("lens_id", ["us7684127-ex1", "us10330892-ex1", "hubble-ota"])
def test_passed_is_what_the_trace_passes(lens_id):
    """On real lenses, some of whose rays are blocked or cannot be traced."""
    lens = dict(all_lenses())[lens_id]
    system = ld.to_system(lens)
    tracing, fields = resolve_fields(system)
    seq = rt.build_sequence(tracing)
    fo = rt.first_order(tracing, seq=seq)
    out = footprint(lens, len(lens.surfaces), rings=8)
    assert len(out["beams"]) == len(fields)
    for beam, f in zip(out["beams"], fields):
        px, py, w = (v[1:] for v in pupil_samples(8, f.vignetting))
        b, _, _ = rt.trace_field_rays(tracing, f.hx, f.hy, px, py, seq=seq, fo=fo)
        assert np.array_equal(np.array(beam["status"]) == "passed", b.valid)
        assert beam["passed_fraction"] == pytest.approx(w[b.valid].sum())
        # every ray is accounted for
        assert beam["rays"] == len(px) == len(beam["x"]) == len(beam["status"])
        assert sum(row["rays"] for row in beam["lost"]) == int((~b.valid).sum())
        at_image = np.array(beam["status"]) == "passed"
        local = rt._to_local(
            seq.image_origin, seq.image_rotation, b.image, b.directions
        )[0]
        np.testing.assert_allclose(
            np.array(beam["y"], dtype=float)[at_image], local[at_image, 1], atol=1e-15
        )


def test_all_wavelengths_match_the_field_table():
    """The vignetted share of the field table is averaged over wavelengths."""
    lens = dict(all_lenses())["us7684127-ex1"]
    rows = field_summary(ld.to_system(lens), rings=8)["fields"]
    out = footprint(lens, 0, wavelengths=list(lens.wavelengths), rings=8)
    for k, row in enumerate(rows):
        passed = [b["passed_fraction"] for b in out["beams"] if b["field"] == k]
        assert len(passed) == len(lens.wavelengths)
        assert 1 - np.mean(passed) == pytest.approx(row["vignetted_fraction"], abs=1e-12)


def failing_lens():
    """A ball: the outer rays are reflected totally at its back, or miss."""
    return LensData(
        surfaces=[
            LensSurface(is_stop=True, semi_diameter=9e-3, thickness=0.0),
            LensSurface(radius=-6e-3, material="N-BK7", thickness=2e-3),
            LensSurface(radius=-6e-3, thickness=0.02),
        ],
        object_distance=None, field_angle=0.0, object_height=0.0,
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )


def test_rays_that_fail_are_counted_where_they_fail():
    out = footprint(failing_lens(), 1, rings=10)
    beam = out["beams"][0]
    status, x = np.array(beam["status"]), beam["x"]
    px, py, _ = (v[1:] for v in pupil_samples(10, (0, 0, 0, 0)))
    miss = np.hypot(px, py) * 9e-3 > 6e-3  # beyond the sphere
    assert miss.any()
    assert np.array_equal(status == "failed_before", miss)
    assert all((v is None) == bool(m) for v, m in zip(x, miss))
    lost = {(r["surface"], r["reason"]): r["rays"] for r in beam["lost"]}
    assert lost[(1, "fails")] == int(miss.sum())
    assert sum(lost.values()) == int((status != "passed").sum())
    assert None in beam["outline"] or not beam["outline"]


def test_zoom_positions_share_their_clear_apertures():
    lens = dict(all_lenses())["us7684127-ex1"]
    zoom = relay_lens(
        zoom=[ZoomRow(surface=0, parameter="thickness", values=[D, 2 * D])],
        configuration_names=["short", "long"],
    )
    assert lens is not None
    radii = []
    for k, d in enumerate((D, 2 * D)):
        out = footprint(zoom, 1, configuration=k)
        assert out["max_radius"] == pytest.approx(d * math.tan(THETA) + A, abs=1e-9)
        radii.append(out["clear_aperture"]["semi_diameter"])
    # the larger of the two, in both positions, as in every other analysis
    assert radii == pytest.approx([2 * D * math.tan(THETA) + A] * 2, rel=1e-6)


def test_chosen_fields_and_errors():
    lens = relay_lens()
    out = footprint(lens, 1, fields=[2])
    assert [b["field"] for b in out["beams"]] == [2]
    for bad in (-1, 4):
        with pytest.raises(ValueError, match="[Ss]urface"):
            footprint(lens, bad)
    with pytest.raises(ValueError, match="Field 7"):
        footprint(lens, 1, fields=[7])


def test_endpoint():
    from api.main import app

    client = TestClient(app)
    body = {"lens": relay_lens(clear=4e-3).model_dump(), "surface": 1}
    r = client.post("/api/lens/footprint", json=body)
    assert r.status_code == 200
    data = r.json()
    assert len(data["beams"]) == 3 and data["beams"][2]["lost"][0]["surface"] == 1
    r = client.post("/api/lens/footprint", json={**body, "surface": 9})
    assert r.status_code == 400
