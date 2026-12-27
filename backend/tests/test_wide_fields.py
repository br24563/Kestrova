"""
Fields of 90 degrees and more.

What a field angle means there, and the rays of such fields against closed
forms: a sphere looks the same from every direction, a mirror ball sees behind
itself by an angle that elementary geometry gives, and a lens turned with its
light gives the same rays. The corpus fisheye (US 7,046,458, 92.5 degrees) goes
through every analysis. Other programs' rays for it are in
test_reference_wide.
"""

import json
import math

import numpy as np
import pytest

from optics import _fasttrace as ft
from optics import field_angles as fa
from optics import lens_data as ld
from optics import raytrace as rt
from optics.field_angles import (
    as_type,
    field_direction,
    off_axis,
    relative_angle,
    scaled,
)
from optics.fields import field_summary, resolve_fields
from optics.lens_data import LensData, LensSurface, ZoomRow
from optics.models import WIDE_FIELD, FieldPoint, Object
from optics.placement import rotation
from tests.corpus import LENS_DIR, build_lens

RAD = math.radians
needs_numba = pytest.mark.skipif(not ft.AVAILABLE, reason="Numba is not installed")
TRACES = [
    pytest.param(rt.trace_bundle, marks=needs_numba, id="compiled"),
    pytest.param(rt._trace_bundle, id="numpy"),
]


def fisheye(deg=92.5, **update) -> LensData:
    entry = json.loads((LENS_DIR / "us7046458-ex1.json").read_text(encoding="utf-8"))
    entry["field_deg"] = deg
    return build_lens(entry).model_copy(update=update)


def table(*degrees, kind="angle") -> dict:
    points = [d if isinstance(d, tuple) else (0.0, d) for d in degrees]
    return {
        "fields": [FieldPoint(x=RAD(x), y=RAD(y)) for x, y in points],
        "field_type": kind,
    }


def traced(system, *args, **kwargs):
    with np.errstate(all="ignore"):
        return rt.trace_field_rays(system, *args, **kwargs)


# ---------------------------------------------------------------------------
# What a field angle means
# ---------------------------------------------------------------------------


def direction(point, kind):
    angle, sx, sy = off_axis(point, kind)
    return np.array([math.sin(angle) * sx, math.sin(angle) * sy, math.cos(angle)])


def test_an_angle_field_is_its_direction_tangents():
    x, y = RAD(25.0), RAD(-40.0)
    d = direction(FieldPoint(x=x, y=y), "angle")
    assert d[:2] / d[2] == pytest.approx([math.tan(x), math.tan(y)], abs=1e-15)


def test_a_polar_field_is_its_angle_to_the_axis():
    for angle in (0.3, RAD(90.0), RAD(130.0)):
        for azimuth in (0.0, 0.7, 2.0, -1.5):
            p = FieldPoint(x=angle * math.sin(azimuth), y=angle * math.cos(azimuth))
            d = direction(p, "polar_angle")
            assert math.acos(d[2]) == pytest.approx(angle, abs=1e-12)
            assert math.atan2(d[0], d[1]) == pytest.approx(azimuth, abs=1e-12)


@pytest.mark.parametrize("deg", [20.0, 89.0, 90.0, 92.5, 150.0, -92.5])
def test_the_two_agree_on_the_axes(deg):
    for p in (FieldPoint(x=RAD(deg)), FieldPoint(y=RAD(deg))):
        assert np.allclose(
            direction(p, "angle"), direction(p, "polar_angle"), atol=1e-15
        )


def test_types_convert_where_both_can_state_the_direction():
    p = FieldPoint(x=RAD(30.0), y=RAD(50.0), weight=2.0, vuy=0.1)
    q = as_type(p, "angle", "polar_angle")
    assert (q.weight, q.vuy) == (2.0, 0.1)
    assert np.allclose(direction(p, "angle"), direction(q, "polar_angle"), atol=1e-15)
    back = as_type(q, "polar_angle", "angle")
    assert (back.x, back.y) == pytest.approx((p.x, p.y), abs=1e-15)
    with pytest.raises(ValueError, match="end at 90 degrees"):
        as_type(FieldPoint(x=RAD(70.0), y=RAD(70.0)), "polar_angle", "angle")


def test_fields_without_a_direction_are_refused():
    with pytest.raises(ValueError, match="polar_angle"):
        off_axis(FieldPoint(x=RAD(10.0), y=RAD(92.5)), "angle")
    with pytest.raises(ValueError, match="below 180"):
        off_axis(FieldPoint(y=RAD(180.0)), "angle")
    with pytest.raises(ValueError, match="below 180"):
        off_axis(FieldPoint(x=RAD(130.0), y=RAD(130.0)), "polar_angle")
    with pytest.raises(ValueError, match="below 180"):
        ld.to_system(fisheye(200.0, fields=None))
    with pytest.raises(ValueError, match="from 90 degrees"):
        Object(position=-1e6, height=1.0, field_angle=1.0)


def test_a_relative_field_is_one_of_the_tangent_and_from_90_degrees_of_the_angle():
    assert relative_angle(RAD(60.0), 0.7) == pytest.approx(
        math.atan(0.7 * math.sqrt(3))
    )
    assert relative_angle(RAD(89.9), 0.7) < WIDE_FIELD
    for full in (90.0, 92.5, 140.0):
        assert relative_angle(RAD(full), 0.7) == pytest.approx(RAD(0.7 * full))
    # and the ray directions are at these angles
    for full in (RAD(60.0), RAD(92.5)):
        d = field_direction(full, 0.7 * 0.6, 0.7 * 0.8)
        assert math.acos(d[2]) == pytest.approx(relative_angle(full, 0.7), abs=1e-14)
        assert d[0] / d[1] == pytest.approx(0.75)


def test_field_tables_resolve_to_the_angles_they_state():
    points = [(0, 0), (30, 0), (0, 89), (0, 92.5), (-92.5, 0), (40, 50)]
    system = ld.to_system(fisheye(**table(*points)))
    tracing, fields = resolve_fields(system)
    fo = rt.first_order(tracing)
    assert fo.field_angle == pytest.approx(RAD(92.5), abs=1e-14)
    for f, p in zip(fields, system.fields):
        assert np.allclose(
            field_direction(fo.field_angle, f.hx, f.hy),
            direction(p, "angle"),
            atol=1e-14,
        )


def test_the_beam_frame_is_square_and_does_not_turn_round_at_90_degrees():
    system = ld.to_system(fisheye(fields=None))
    fo = rt.first_order(system)
    last = None
    for h in np.linspace(0.0, 1.0, 75):
        frame = np.array(rt._collimated_frame(fo, 0.0, float(h)))
        d, e1, e2 = frame
        assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-14)
        assert np.allclose(np.cross(d, e1), e2, atol=1e-14)
        assert last is None or np.abs(frame - last).max() < 0.03
        last = frame


@pytest.mark.parametrize(
    "old,new,points,kind",
    [
        (92.5, 60.0, [(0, 45), (0, 92.5)], "angle"),
        (60.0, 95.0, [(0, 30), (60, 0)], "angle"),
        (95.0, 100.0, [(0, 95)], "angle"),
        (92.5, 97.0, [(60, 60), (0, 92.5)], "polar_angle"),
        (70.0, 50.0, [(40, 40), (0, 70)], "polar_angle"),
    ],
)
def test_a_changed_full_field_keeps_the_relative_fields(old, new, points, kind):
    before = [FieldPoint(x=RAD(x), y=RAD(y)) for x, y in points]
    after, now = scaled(before, kind, RAD(old), RAD(new))
    wide = max(old, new) >= 90
    for p, q in zip(before, after):
        (a, ax, ay), (b, bx, by) = off_axis(p, kind), off_axis(q, now)
        assert (ax, ay) == pytest.approx((bx, by))
        if wide:
            assert b / a == pytest.approx(new / old)
        else:
            assert math.tan(b) / math.tan(a) == pytest.approx(
                math.tan(RAD(new)) / math.tan(RAD(old))
            )


def test_a_corner_field_that_grows_past_90_degrees_becomes_polar():
    after, kind = scaled(
        [FieldPoint(x=RAD(50.0), y=RAD(60.0))], "angle", RAD(65.0), RAD(100.0)
    )
    assert kind == "polar_angle"
    angle, sx, sy = off_axis(after[0], kind)
    a0, ax, ay = off_axis(FieldPoint(x=RAD(50.0), y=RAD(60.0)), "angle")
    assert angle == pytest.approx(a0 * 100 / 65)
    assert (sx, sy) == pytest.approx((ax, ay))


# ---------------------------------------------------------------------------
# One surface, by exact geometry
# ---------------------------------------------------------------------------

R, N = 0.02, 1.6


def one_surface(depth=0.03, **row) -> rt.Sequence:
    lens = LensData(
        surfaces=[
            LensSurface(
                **{
                    "radius": R,
                    "material": f"MODEL:{N}:60",
                    "thickness": depth,
                    "is_stop": True,
                    "semi_diameter": R,
                    **row,
                }
            )
        ],
        wavelengths=[587.5618e-9],
    )
    return rt.build_sequence(ld.to_system(lens))


#: The same sphere as each kind of surface: the closed form of the conic, a
#: base conic with terms, and a toroid.
SPHERES = {
    "sphere": {},
    "asphere": {"surface_type": "even_asphere", "aspheric_coefficients": [0.0, 0.0]},
    "toroid": {"surface_type": "toroid", "radius_x": R},
}


@pytest.mark.parametrize("trace", TRACES)
@pytest.mark.parametrize("deg", [60.0, 89.0, 90.0, 90.5, 92.5, 110.0, 140.0, 165.0])
@pytest.mark.parametrize("azimuth", [0.0, 90.0, 215.0])
def test_a_ray_meets_and_leaves_a_sphere_by_plane_geometry(trace, deg, azimuth):
    """A ray at ``deg`` off axis that meets the sphere where its normal is at
    alpha to the axis is refracted in their plane: a = i - alpha turned."""
    seq = one_surface()
    n = seq.surfaces[0].n_after
    theta = RAD(deg)
    s, c = math.sin(RAD(azimuth)), math.cos(RAD(azimuth))
    alphas = [a for a in np.linspace(-60.0, 88.0, 38) if -88 < deg - a < 88]
    # the point at which the ray, going up, comes in: below the axis
    q = np.array(
        [[0.0, -R * math.sin(RAD(a)), R * (1 - math.cos(RAD(a)))] for a in alphas]
    )
    d = np.array([0.0, math.sin(theta), math.cos(theta)])
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    b = trace(seq, (q - 0.3 * d) @ turn.T, np.tile(turn @ d, (len(q), 1)), False)
    out = np.array([RAD(a) + math.asin(math.sin(theta - RAD(a)) / n) for a in alphas])
    assert np.allclose(b.points[:, 1], q @ turn.T, atol=1e-15)
    expected = np.stack([0 * out, np.sin(out), np.cos(out)], axis=1) @ turn.T
    assert np.allclose(b.directions, expected, atol=2e-14)
    assert np.allclose(b.surface_opl[:, 0], 0.3, atol=1e-15)


@pytest.mark.parametrize("trace", TRACES)
@pytest.mark.parametrize("deg", [90.0, 92.5, 120.0])
def test_a_sphere_looks_the_same_from_every_side(trace, deg):
    """A pencil that reaches the sphere beside its centre, turned about that
    centre from 60 degrees off axis to ``deg``: the same rays, turned."""
    seq = one_surface()
    u, v = np.meshgrid(np.linspace(-0.4, 0.4, 7) * R, np.linspace(0.6, 0.85, 6) * R)
    centre = np.array([0.0, 0.0, R])

    def at(angle):
        d = np.array([0.0, math.sin(RAD(angle)), math.cos(RAD(angle))])
        up = np.array([0.0, math.cos(RAD(angle)), -math.sin(RAD(angle))])
        p = centre + u.ravel()[:, None] * [1.0, 0, 0] + v.ravel()[:, None] * up
        b = trace(seq, p - 0.2 * d, np.tile(d, (u.size, 1)), False)
        assert b.valid.all()
        basis = np.stack([[1.0, 0.0, 0.0], up, d])
        return (b.points[:, 1] - centre) @ basis.T, b.directions @ basis.T

    (p0, d0), (p1, d1) = at(60.0), at(deg)
    assert np.allclose(p1, p0, atol=1e-16 + 1e-14 * R * 50)
    assert np.allclose(d1, d0, atol=1e-13)


@pytest.mark.parametrize("trace", TRACES)
@pytest.mark.parametrize("deg", [89.7, 90.0, 92.5, 120.0])
@pytest.mark.parametrize("row", ["asphere", "toroid"])
def test_other_surfaces_that_are_spheres_give_the_sphere_s_rays(trace, deg, row):
    p, d = _pencil(deg)
    a, b = (trace(one_surface(**SPHERES[k]), p, d, False) for k in ("sphere", row))
    assert a.valid.all() and b.valid.all()
    assert np.allclose(a.points[:, 1], b.points[:, 1], atol=1e-15)
    assert np.allclose(a.directions, b.directions, atol=1e-13)


def _pencil(deg):
    d = np.array([0.0, math.sin(RAD(deg)), math.cos(RAD(deg))])
    q = np.array(
        [
            [
                x * R,
                -R * math.sin(RAD(a)),
                R - math.sqrt(R**2 * math.cos(RAD(a)) ** 2 - (x * R) ** 2),
            ]
            for a in (35.0, 45.0, 55.0)
            for x in (-0.2, 0.0, 0.1)
        ]
    )
    return q - 0.15 * d, np.tile(d, (len(q), 1))


FIGURED = {
    "conic": {"conic": -0.6},
    "asphere": {
        "surface_type": "even_asphere",
        "conic": 0.2,
        "aspheric_coefficients": [40.0, -3e4],
    },
    "flat base": {
        "surface_type": "even_asphere",
        "radius": 0.0,
        "aspheric_coefficients": [1.2e5],
        "semi_diameter": 0.015,
    },
}


@pytest.mark.parametrize("trace", TRACES)
@pytest.mark.parametrize("deg", [90.0, 92.5, 105.0])
@pytest.mark.parametrize("kind", FIGURED)
def test_rays_meet_an_asphere_on_its_surface_and_from_the_front(trace, deg, kind):
    seq = one_surface(**FIGURED[kind])
    shape = seq.surfaces[0].shape
    y = np.linspace(-0.012, -0.007, 6)
    x = np.linspace(-0.002, 0.002, 6)
    q = np.stack([x, y, shape.sag(x, y)], axis=1)
    d = np.array([0.0, math.sin(RAD(deg)), math.cos(RAD(deg))])
    normal = rt._normals(shape, q)
    front = normal @ d > 0.05
    assert front.sum() >= 3
    b = trace(seq, (q - 0.1 * d)[front], np.tile(d, (front.sum(), 1)), False)
    hit = b.points[:, 1]
    assert b.valid.all()
    assert np.allclose(hit[:, 2], shape.sag(hit[:, 0], hit[:, 1]), atol=1e-14)
    assert np.all(np.sum(rt._normals(shape, hit) * d, axis=1) > 0)
    # Snell's law in vector form: n d' - d is along the normal
    n = seq.surfaces[0].n_after
    assert np.allclose(
        np.cross(n * b.directions - d, rt._normals(shape, hit)), 0, atol=1e-12
    )


@pytest.mark.parametrize("trace", TRACES)
def test_rays_that_never_reach_a_plane_fail(trace):
    seq = one_surface(radius=0.0)
    for deg, ok in (
        (89.0, True),
        (89.9, True),
        (90.0, False),
        (92.5, False),
        (170.0, False),
    ):
        d = np.array([[0.0, math.sin(RAD(deg)), math.cos(RAD(deg))]])
        b = trace(seq, -0.01 * d, d, False)
        assert bool(b.valid[0]) == ok, deg


# ---------------------------------------------------------------------------
# A mirror ball
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deg", [60.0, 89.0, 90.0, 92.5, 110.0, 130.0, 150.0])
def test_a_mirror_ball_seen_through_a_pinhole(deg):
    """A convex mirror of radius R with a pinhole at a distance D before it.
    The chief ray meets the ball where its normal is at alpha to the axis, and
    leaves for the pinhole at beta: tan(beta) = R sin(alpha) / (D + sag), and
    by the law of reflection the field angle is 2 alpha + beta."""
    D, L = 0.06, 0.02
    lens = LensData(
        surfaces=[
            LensSurface(radius=R, material="MIRROR", thickness=-D),
            LensSurface(is_stop=True, semi_diameter=1e-4, thickness=-L),
        ],
        field_angle=RAD(deg),
        wavelengths=[587.5618e-9],
    )
    beta = lambda a: math.atan2(
        R * math.sin(a), D + R * (1 - math.cos(a))
    )  # noqa: E731
    lo, hi = 0.0, math.pi / 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 2 * mid + beta(mid) < RAD(deg) else (lo, mid)
    system = ld.to_system(lens)
    b, seq, fo = traced(system, 0.0, 1.0, [0.0], [0.0], clip=False)
    assert b.valid[0]
    assert b.points[0, 1] == pytest.approx(
        [0.0, -R * math.sin(lo), R * (1 - math.cos(lo))], abs=1e-11
    )
    assert b.points[0, 2] == pytest.approx([0.0, 0.0, -D], abs=1e-12)
    assert b.image[0, 1] == pytest.approx(L * math.tan(beta(lo)), abs=1e-11)


# ---------------------------------------------------------------------------
# A lens turned with its light
# ---------------------------------------------------------------------------


def turned(lens: LensData, tilt: float) -> LensData:
    """The lens behind a coordinate break that turns it by ``tilt`` (rad)
    about x at its first vertex."""
    surfaces = [
        LensSurface(surface_type="coordinate_break", tilt_x=tilt),
        *lens.surfaces,
    ]
    return lens.model_copy(update={"surfaces": surfaces}, deep=True)


def test_a_lens_turned_towards_a_smaller_field_gives_the_same_rays():
    """Aimed by the program both times: 92.5 degrees, and 90.5 degrees with the
    lens turned by 2. (With more tilt the paraxial pupil of this lens is no
    start for the search; the next test gives the rays.)"""
    px, py = rt.pupil_grid(3, "hexapolar")
    keep = np.hypot(px, py) < 0.8
    px, py = px[keep], py[keep]
    a, *_ = traced(ld.to_system(fisheye(92.5, fields=None)), 0, 1, px, py, clip=False)
    lens = turned(fisheye(90.5, fields=None), RAD(2.0))
    b, *_ = traced(ld.to_system(lens), 0, 1, px, py, clip=False)
    assert a.valid.all() and b.valid.all()
    M = rotation(RAD(2.0), 0.0, 0.0)
    assert np.allclose(b.directions @ M, a.directions, atol=1e-9)
    assert np.allclose(b.points[:, 1:] @ M, a.points[:, 1:], atol=1e-11)
    assert np.allclose(a.opl - a.opl[0], b.opl - b.opl[0], atol=1e-12)


@pytest.mark.parametrize("trace", TRACES)
@pytest.mark.parametrize("tilt", [2.0, 25.0, 60.0, None])
@pytest.mark.parametrize("field", [89.0, 90.0, 92.5])
def test_a_lens_turned_with_its_light_gives_the_same_rays(trace, field, tilt):
    """The rays of a field, started by hand for the lens turned by ``tilt``
    (None: by the whole field, so that the light goes along z and at 90
    degrees the lens lies across it)."""
    tilt = field if tilt is None else tilt
    px, py = rt.pupil_grid(2, "hexapolar")
    keep = np.hypot(px, py) < 0.8
    system = ld.to_system(fisheye(field, fields=None))
    a, *_ = traced(system, 0, 1, px[keep], py[keep], clip=False)
    M = rotation(RAD(tilt), 0.0, 0.0)
    seq = rt.build_sequence(ld.to_system(turned(fisheye(10.0, fields=None), RAD(tilt))))
    d = np.tile(field_direction(RAD(field), 0.0, 1.0) @ M.T, (keep.sum(), 1))
    small = RAD(field - tilt)
    assert np.allclose(d, [0.0, math.sin(small), math.cos(small)], atol=1e-15)
    b = trace(seq, a.points[:, 0] @ M.T, d, False)
    assert a.valid.all() and b.valid.all()
    assert np.allclose(b.points[:, 1:] @ M, a.points[:, 1:], atol=1e-12)
    assert np.allclose(b.directions @ M, a.directions, atol=1e-11)


# ---------------------------------------------------------------------------
# The corpus fisheye at its stated field
# ---------------------------------------------------------------------------


def test_fields_below_90_degrees_do_not_depend_on_the_largest():
    """The fields analysed before are the same in a table that goes to 92.5."""
    before = field_summary(ld.to_system(fisheye(89.0, **table(0, 30, 60, 80, 89))))
    after = field_summary(ld.to_system(fisheye(**table(0, 30, 60, 80, 89, 92.5))))
    assert before["distortion_reference"] == "paraxial"
    assert after["distortion_reference"] == "f_theta"
    for a, b in zip(before["fields"], after["fields"]):
        assert b["chief_ray"] == pytest.approx(a["chief_ray"], abs=1e-12)
        assert b["rms_spot"] == pytest.approx(a["rms_spot"], rel=1e-7)
        assert b["vignetted_fraction"] == pytest.approx(
            a["vignetted_fraction"], abs=1e-9
        )


def test_results_go_through_90_degrees_smoothly():
    """Nothing happens at 90 degrees: chief-ray heights are a smooth function
    of the angle there."""
    angles = np.array([88.5, 89.0, 89.5, 90.0, 90.5, 91.0, 91.5])
    y = []
    for deg in angles:
        b, *_ = traced(
            ld.to_system(fisheye(float(deg), fields=None)), 0, 1, [0.0], [0.0]
        )
        y.append(b.image[0, 1])
    fourth = np.diff(y, 4)  # differences of a smooth function die away
    assert np.abs(fourth).max() < 1e-10
    assert np.abs(np.diff(y, 1)).min() > 5e-6


def test_the_fisheye_is_nearly_f_theta():
    row = field_summary(ld.to_system(fisheye(**table(92.5))))["fields"][0]
    efl = rt.first_order(ld.to_system(fisheye())).efl
    assert row["paraxial_image"][1] == pytest.approx(efl * RAD(92.5))
    assert abs(row["distortion"]) < 0.01


def _bad(x, path=""):
    """Where a result holds a number that is not finite."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _bad(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _bad(v, path + "/*")
    elif isinstance(x, (float, np.floating)) and not math.isfinite(x):
        yield path


@pytest.mark.parametrize(
    "fields",
    [
        {"fields": None, "field_type": None},
        table(0, 64.75, 92.5),
        table((0, 0), (65.4, 65.4), (90, 0), (-30, -70), kind="polar_angle"),
    ],
    ids=["none", "table", "polar"],
)
def test_every_analysis_gives_finite_numbers(fields):
    from optics import high_order, illumination, image_quality, imaging, seidel
    from optics.footprint import footprint
    from optics.ghost_trace import ghost_analysis
    from optics.lens_layout import lens_layout
    from optics.merit import property_value
    from optics.mtf_analysis import mtf_vs_field
    from optics.polarization_trace import transmittance

    lens = fisheye(**fields)
    s = ld.to_system(lens)
    results = {
        "plots": image_quality.field_plots(s, 4),
        "grid": image_quality.distortion_grid(s, 4),
        "f-theta grid": image_quality.distortion_grid(s, 4, "f_theta"),
        "psf": image_quality.field_psf(s, 2),
        "curves": high_order.field_curves(s, 4),
        "fan": high_order.ray_fan(s, 9),
        "opd": high_order.opd_map(s, 9),
        "summary": field_summary(s),
        "seidel": seidel.seidel_analysis(s),
        "illumination": illumination.relative_illumination(s, 3),
        "footprint": [footprint(lens, k) for k in (0, 5, 14)],
        "layout": lens_layout(lens),
        "ghosts": ghost_analysis(s, 2, rings=2, top=3),
        "transmittance": transmittance(s, 2, rings=2),
        "mtf": mtf_vs_field(s, (20.0,), 2),
        "targets": [
            property_value(k, s, 2)
            for k in ("distortion", "image_height", "chief_ray_angle", "spot_rms")
        ],
    }
    image = imaging.simulate_image(s, full_field=True, with_noise=False, num_rays=5)
    results["image"] = image.electrons.ravel().tolist()
    assert not sorted(set(_bad(results)))
    for name in ("plots", "curves", "summary"):
        assert results[name]["distortion_reference"] == "f_theta"
    assert results["grid"]["reference"] == "f_theta"
    assert (
        results["grid"]["max_distortion"] == results["f-theta grid"]["max_distortion"]
    )
    assert results["plots"]["distortion"] == pytest.approx(
        results["plots"]["ftheta_distortion"]
    )
    assert results["layout"]["rays"]


def test_field_plots_go_up_in_equal_steps_of_the_angle():
    plots = __import__("optics.image_quality", fromlist=["x"]).field_plots(
        ld.to_system(fisheye(fields=None)), 6
    )
    assert plots["field_angle_deg"] == pytest.approx(np.linspace(0, 92.5, 6))


def test_all_directions_of_a_wide_field_are_alike():
    """A centred lens gives the same spot at 92.5 degrees in x, y and towards
    a corner."""
    k = 92.5 / math.sqrt(2)
    lens = fisheye(**table((0, 92.5), (92.5, 0), (k, k), (-k, k), kind="polar_angle"))
    rows = field_summary(ld.to_system(lens))["fields"]
    heights = [math.hypot(*r["chief_ray"]) for r in rows]
    assert heights == pytest.approx([heights[0]] * 4, rel=1e-10)
    assert [r["rms_spot"] for r in rows[:2]] == pytest.approx(
        [rows[0]["rms_spot"]] * 2, rel=1e-3
    )
    assert rows[2]["chief_ray"][0] == pytest.approx(rows[2]["chief_ray"][1])


# ---------------------------------------------------------------------------
# Zoom rows, solves, tolerances, projects
# ---------------------------------------------------------------------------


def test_a_zoomed_field_angle_can_pass_90_degrees():
    lens = fisheye(
        **table(0, 40, 80),
        configuration_names=["narrow", "wide"],
        zoom=[ZoomRow(parameter="field_angle", values=[RAD(80.0), RAD(92.5)])],
    )
    lens = LensData.model_validate({**lens.model_dump(), "field_angle": RAD(80.0)})
    wide = ld.configured(lens, 1)
    assert [math.degrees(f.y) for f in wide.fields] == pytest.approx([0, 46.25, 92.5])
    assert math.degrees(wide.field_angle) == pytest.approx(92.5)
    narrow = ld.configured(lens, 0)
    assert [math.degrees(f.y) for f in narrow.fields] == pytest.approx([0, 40, 80])
    row = field_summary(ld.configuration_system(lens, 1))["fields"][-1]
    assert row["chief_ray"][1] == pytest.approx(1.609003e-3, rel=1e-5)


def test_a_chief_ray_solve_uses_the_angle():
    """The paraxial chief ray of a field of 90 degrees or more has the angle
    itself (rad) as its slope, so a solve on it stays finite."""
    lens = LensData(
        surfaces=[
            LensSurface(is_stop=True, semi_diameter=1e-3, thickness=0.01),
            LensSurface(
                radius=0.0,
                thickness=0.02,
                solves={"thickness": ld.Solve(kind="chief_height", target=0.05)},
            ),
        ],
        field_angle=RAD(100.0),
    )
    solved = ld.resolve(lens, fill_apertures=False)
    assert solved.surfaces[1].thickness == pytest.approx(0.05 / RAD(100.0) - 0.01)


def test_tolerancing_puts_the_field_on_all_sides():
    from optics.tolerance_centring import all_sides

    sides, images = all_sides(fisheye(**table(0, 92.5)))
    places = {
        (round(math.degrees(f.x), 6), round(math.degrees(f.y), 6)) for f in sides.fields
    }
    assert places == {(0, 0), (0, 92.5), (92.5, 0), (0, -92.5), (-92.5, 0)}
    assert images == [1, 1, 1]
    listed, _ = all_sides(fisheye(fields=None, field_type=None))
    assert max(f.y for f in listed.fields) == pytest.approx(RAD(92.5))
    summary = field_summary(ld.to_system(sides))["fields"]
    assert [r["rms_spot"] for r in summary[2:]] == pytest.approx(
        [summary[1]["rms_spot"]] * 3, rel=1e-3
    )


def test_tolerances_of_a_wide_field():
    from optics.tolerancing import Compensator, Tolerance, analyze

    lens = fisheye(**table(0, 92.5))
    result = analyze(
        lens,
        [
            Tolerance(kind="DLY", surface=2, last_surface=3, limit=2e-6),
            Tolerance(kind="DLT", surface=4, limit=5e-6),
        ],
        [Compensator()],
        trials=200,
        rings=4,
        check=3,
        whole_field=True,
    )
    assert not sorted(set(_bad(result.to_dict())))
    assert len(result.added_fields) == 3
    # by symmetry
    assert result.nominal_field_rms[2:] == pytest.approx(
        [result.nominal_field_rms[1]] * 3
    )


def test_a_wide_field_survives_a_project_and_a_system():
    from optics.io import project

    lens = fisheye(**table((65.4, 65.4), (0, 92.5), kind="polar_angle"))
    again = project.loads(project.dumps(lens))
    assert again == lens
    back = ld.from_system(ld.to_system(fisheye(fields=None)))
    assert back.field_angle == pytest.approx(RAD(92.5))


# ---------------------------------------------------------------------------
# Steep rays of ordinary fields: ghosts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lens_id,i,j", [("us7239455-ex1", 4, 3), ("us5000548-ex1", 6, 5)])
def test_steep_ghost_rays_do_not_run_backwards(lens_id, i, j, monkeypatch):
    """A ray reflected at a steep place travels nearly across the axis. It
    goes on to the surface ahead of it, not back to that sphere's far side
    (up to 64 mm back, in the first of these ghosts, before 0.8.0)."""
    from optics import ghost_trace
    from tests.corpus import all_lenses

    ghosts = []
    trace = rt.trace_bundle

    def spy(seq, *args, **kwargs):
        ghosts.append(trace(seq, *args, **kwargs))
        return ghosts[-1]

    monkeypatch.setattr(rt, "trace_bundle", spy)
    system = ld.to_system(dict(all_lenses())[lens_id])
    pairs = [g["surfaces"] for g in ghost_trace.ghost_analysis(system, 2, rings=3)["ghosts"]]
    assert [i, j] in pairs
    order = [(a, b) for a in range(len(ghosts)) for b in range(a)]  # as they are traced
    b = ghosts[1 + order.index((i, j))]
    legs = np.diff(b.points[b.valid], axis=1)
    before = np.diff(b.surface_opl[b.valid], axis=1)
    assert b.valid.sum() > 20 and legs.shape[1] > before.shape[1]
    assert before.min() > -1e-3


# ---------------------------------------------------------------------------
# Lens files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["codev", "zemax"])
def test_lens_files_hold_a_wide_field(fmt):
    from optics.io import lensfile

    write, read = (getattr(lensfile, f"{w}_{fmt}") for w in ("write", "read"))
    text, warnings = write(fisheye(**table(0, 60, 92.5, (30, 40))))
    assert any("90 degrees or more are written" in w for w in warnings)
    lens = read(text).lens
    assert [(math.degrees(f.x), math.degrees(f.y)) for f in lens.fields] == [
        pytest.approx(p) for p in [(0, 0), (0, 60), (0, 92.5), (30, 40)]
    ]
    assert math.degrees(lens.field_angle) == pytest.approx(92.5)


@pytest.mark.parametrize("fmt", ["codev", "zemax"])
def test_lens_files_say_which_polar_fields_they_cannot_hold(fmt):
    from optics.io import lensfile

    write, read = (getattr(lensfile, f"{w}_{fmt}") for w in ("write", "read"))
    lens = fisheye(
        **table((0, 0), (30, 40), (65.4, 65.4), (92.5, 0), kind="polar_angle")
    )
    text, warnings = write(lens)
    assert any(w.startswith("Field 3 not written") for w in warnings)
    back = read(text).lens
    assert back.field_type == "angle" and len(back.fields) == 3
    for i, f in zip((0, 1, 3), back.fields):
        assert np.allclose(
            direction(f, "angle"), direction(lens.fields[i], "polar_angle"), atol=1e-9
        )
    # nothing lost: only the way the angles are given changes
    small = fisheye(60.0, **table((30, 40), kind="polar_angle"))
    _, warnings = write(small)
    assert any("same directions" in w for w in warnings)
    assert not any("not written" in w for w in warnings if w.startswith("Field"))


def test_a_code_v_file_holds_a_field_zoomed_past_90_degrees():
    from optics.io import lensfile

    lens = fisheye(
        **table(0, 40, 80),
        configuration_names=["narrow", "wide"],
        zoom=[ZoomRow(parameter="field_angle", values=[RAD(80.0), RAD(92.5)])],
        field_angle=RAD(80.0),
    )
    text, _ = lensfile.write_codev(lens)
    back = lensfile.read_codev(text)
    row = next(r for r in back.lens.zoom if r.parameter == "field_angle")
    assert [math.degrees(v) for v in row.values] == pytest.approx([80.0, 92.5])
    wide = ld.configured(back.lens, 1)
    assert [math.degrees(f.y) for f in wide.fields] == pytest.approx([0, 46.25, 92.5])


def test_the_module_lists_its_types():
    assert fa.ANGLE_TYPES == ("angle", "polar_angle")


# ---------------------------------------------------------------------------
# API, assistant and scripts
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)


def _json(lens) -> dict:
    return lens.model_dump(mode="json")


def test_the_api_takes_wide_fields_and_names_the_reference(client):
    lens = fisheye(**table((0, 0), (65.4, 65.4), kind="polar_angle"))
    r = client.post("/api/lens/resolve", json={"lens": _json(lens)})
    assert r.status_code == 200, r.text
    system = r.json()["system"]
    assert r.json()["first_order"]["ideal_image"] == "f_theta"
    for path in ("field-plots", "field-curves"):
        r = client.post(f"/api/analyze/{path}", json={"system": system, "num_fields": 4})
        assert r.status_code == 200, r.text
        assert r.json()["distortion_reference"] == "f_theta"
    r = client.post("/api/analyze/distortion-grid", json={"system": system, "points": 5})
    assert r.json()["reference"] == "f_theta"


@pytest.mark.parametrize(
    "fields,message",
    [
        (table((10, 92.5)), "polar_angle"),
        (table(180.0), "below 180"),
        ({"fields": None, "field_type": None, "field_angle": RAD(190.0)}, "below 180"),
    ],
)
def test_the_api_says_why_it_refuses_a_field(client, fields, message):
    """The largest field at once, and a point of the field table where it is
    used: in the analyses and the drawing."""
    lens = _json(fisheye(**fields))
    r = client.post("/api/lens/resolve", json={"lens": lens})
    replies = [r]
    if r.status_code == 200:
        body = {"system": r.json()["system"]}
        replies = [
            client.post("/api/analyze/fields", json=body),
            client.post("/api/lens/layout", json={"lens": lens}),
        ]
    for r in replies:
        assert r.status_code == 400, r.text
        assert message in r.json()["detail"]


def test_the_assistant_sets_wide_fields():
    from ai.lens_engine import apply_edit
    from ai.lens_parser import LensCommandParser

    lens = fisheye(60.0, fields=None)
    command = LensCommandParser().parse("set the field angle to 92.5 deg", {})[0]
    after, said = apply_edit(lens, command)
    assert math.degrees(after.field_angle) == pytest.approx(92.5)
    assert "92.5" in said
    command = LensCommandParser().parse("set the field angle to 200 deg", {})[0]
    with pytest.raises(ValueError, match="below 180"):
        apply_edit(lens, command)
