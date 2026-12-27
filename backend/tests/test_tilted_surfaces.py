"""
Surfaces tilted and decentered by themselves: decenter-and-return, and
mirrors that bend the axis (OPTICS.md, "Tilted and decentered surfaces").

Checked against the same systems written with coordinate breaks, which go
through other code (every break is a frame of its own), against closed forms,
and in test_reference_tilts.py against ray-optics and Optiland.
"""

import math

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.fields import resolve_fields
from optics.io.breaks import with_coordinate_breaks
from optics.lens_data import LensData, LensSurface, Pickup, Solve, ZoomRow
from optics.models import AnalysisSettings, FieldPoint
from optics.placement import angles, bent, rotation

MM = 1e-3
D_LINE = 587.5618e-9


def surface(**kw) -> LensSurface:
    return LensSurface(**kw)


def lens_of(surfaces, epd=8 * MM, field=0.0, **kw) -> LensData:
    fields = [FieldPoint(y=0.0)]
    if field:
        fields += [FieldPoint(y=field), FieldPoint(y=-field), FieldPoint(x=field)]
    return LensData(
        surfaces=surfaces,
        entrance_pupil_diameter=epd,
        field_angle=field,
        fields=fields,
        field_type="angle" if kw.get("object_distance") is None else "object_height",
        wavelengths=[D_LINE],
        analysis_settings=AnalysisSettings(wavelength=D_LINE),
        **kw,
    )


def moved(kind="return", order="decenter_then_tilt", **kw) -> dict:
    return dict(
        decenter_x=0.4 * MM,
        decenter_y=-0.7 * MM,
        decenter_z=0.3 * MM,
        tilt_x=0.05,
        tilt_y=-0.03,
        tilt_z=0.2,
        break_order=order,
        axis_after=kind,
        **kw,
    )


def two_mirrors_and_a_lens(first: dict, second: dict, glass: dict) -> LensData:
    """A stop, a lens and two mirrors, every one of them moved."""
    return lens_of(
        [
            surface(thickness=10 * MM, is_stop=True),
            surface(radius=60 * MM, thickness=5 * MM, material="N-BK7", **glass),
            surface(radius=-90 * MM, conic=-0.4, thickness=40 * MM),
            surface(radius=-300 * MM, conic=-1.2, thickness=-35 * MM, material="MIRROR", **first),
            surface(radius=500 * MM, thickness=30 * MM, material="MIRROR", **second),
        ],
        field=0.02,
    )


def traced(lens: LensData, n_rays: int = 9):
    """(points at the image in its own frame, directions, path lengths, first
    order) of every field."""
    system = ld.to_system(lens)
    tracing, fields = resolve_fields(system)
    seq = rt.build_sequence(tracing)
    fo = rt.first_order(tracing, seq=seq)
    a = np.linspace(0, 2 * math.pi, n_rays, endpoint=False)
    px, py = np.append(0.0, 0.9 * np.cos(a)), np.append(0.0, 0.9 * np.sin(a))
    points, directions, paths = [], [], []
    for f in fields:
        b, _, _ = rt.trace_field_rays(tracing, f.hx, f.hy, px, py, seq=seq, fo=fo)
        assert b.valid.all()
        p, d = rt._to_local(seq.image_origin, seq.image_rotation, b.image, b.directions)
        points.append(p)
        directions.append(d)
        paths.append(b.opl - b.opl[0])
    return np.array(points), np.array(directions), np.array(paths), fo


def assert_same_optics(a: LensData, b: LensData) -> None:
    pa, da, la, fa = traced(a)
    pb, db, lb, fb = traced(b)
    np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-13)
    np.testing.assert_allclose(da, db, rtol=0, atol=1e-13)
    np.testing.assert_allclose(la, lb, rtol=0, atol=1e-13)
    for name in ("efl", "bfl", "image_z", "entrance_pupil_z", "exit_pupil_z"):
        assert getattr(fa, name) == pytest.approx(getattr(fb, name), rel=1e-11), name


class TestAgainstCoordinateBreaks:
    @pytest.mark.parametrize("order", ["decenter_then_tilt", "tilt_then_decenter"])
    @pytest.mark.parametrize("first", ["return", "bend"])
    @pytest.mark.parametrize("second", ["return", "bend"])
    def test_the_same_system_with_breaks(self, order, first, second):
        lens = two_mirrors_and_a_lens(
            moved(first, order), moved(second, order), moved("return", order)
        )
        breaks, rows, warnings = with_coordinate_breaks(lens)
        assert len(breaks.surfaces) > len(lens.surfaces) and len(warnings) == 3
        assert all(ld.placement_of(s) is None for s in breaks.surfaces)
        for i, k in enumerate(rows):
            assert breaks.surfaces[k].radius == lens.surfaces[i].radius
        assert_same_optics(lens, breaks)
        one_order = with_coordinate_breaks(lens, decenter_first=True)[0]
        assert {s.break_order for s in one_order.surfaces} == {"decenter_then_tilt"}
        pa, da, la, _ = traced(lens)
        pb, db, lb, _ = traced(one_order)
        np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-13)
        np.testing.assert_allclose(da, db, rtol=0, atol=1e-13)

    def test_breaks_written_by_hand(self):
        """Without the converter: a fold mirror, and a lens surface tilted
        about x and put back."""
        fold, tilt = math.radians(30), 0.04
        lens = lens_of(
            [
                surface(thickness=10 * MM, is_stop=True),
                surface(radius=60 * MM, thickness=5 * MM, material="N-BK7", tilt_x=tilt),
                surface(radius=-90 * MM, thickness=40 * MM),
                surface(thickness=-35 * MM, material="MIRROR", tilt_x=fold, axis_after="bend"),
                surface(radius=200 * MM, thickness=30 * MM, material="MIRROR"),
            ],
            field=0.02,
        )
        cb = "coordinate_break"
        s = [r.model_copy(deep=True) for r in lens.surfaces]
        s[1].tilt_x, s[1].thickness = 0.0, 0.0
        s[3].tilt_x, s[3].thickness, s[3].axis_after = 0.0, 0.0, "return"
        by_hand = lens.model_copy(
            update={
                "surfaces": [
                    s[0],
                    surface(surface_type=cb, tilt_x=tilt),
                    s[1],
                    surface(surface_type=cb, tilt_x=-tilt, thickness=5 * MM),
                    s[2],
                    surface(surface_type=cb, tilt_x=fold),
                    s[3],
                    surface(surface_type=cb, tilt_x=fold, thickness=-35 * MM),
                    s[4],
                ]
            }
        )
        assert_same_optics(lens, by_hand)

    def test_a_stop_on_a_moved_surface_moves_with_it(self):
        lens = two_mirrors_and_a_lens(moved("bend"), moved(), moved())
        for i, s in enumerate(lens.surfaces):
            s.is_stop = i == 1
        assert_same_optics(lens, with_coordinate_breaks(lens)[0])

    def test_solves_pickups_and_zoom(self):
        lens = two_mirrors_and_a_lens(moved("bend"), moved(), moved())
        lens.surfaces[2].tilt_x = 0.01
        lens.surfaces[2].pickups["tilt_x"] = Pickup(source=1, scale=-0.5)
        lens.surfaces[3].variables = ["tilt_x", "thickness", "radius"]
        lens.surfaces[4].solves["thickness"] = Solve(kind="marginal_height")
        lens.configuration_names = ["a", "b"]
        lens.zoom = [
            ZoomRow(surface=1, parameter="thickness", values=[5 * MM, 6 * MM]),
            ZoomRow(surface=1, parameter="tilt_y", values=[-0.03, 0.02]),
            ZoomRow(surface=3, parameter="decenter_z", values=[0.3 * MM, -0.1 * MM]),
        ]
        lens = LensData.model_validate(lens.model_dump())
        breaks, rows, warnings = with_coordinate_breaks(lens)
        assert "tilt_x as a fixed value" in " ".join(warnings)
        assert breaks.surfaces[rows[3]].variables == ["radius"]
        assert breaks.surfaces[rows[3] + 1].variables == ["thickness"]
        for k in (0, 1):
            assert_same_optics(ld.configured(lens, k), ld.configured(breaks, k))

    def test_nothing_to_replace(self):
        lens = lens_of([surface(radius=50 * MM, thickness=50 * MM, material="N-BK7", is_stop=True)])
        assert with_coordinate_breaks(lens)[0] is lens


class TestFrames:
    def test_the_axis_returns_exactly(self):
        lens = two_mirrors_and_a_lens(moved(), moved(), moved())
        seq = rt.build_sequence(ld.to_system(lens))
        plain = rt.build_sequence(ld.to_system(two_mirrors_and_a_lens({}, {}, {})))
        np.testing.assert_array_equal(seq.image_origin, plain.image_origin)
        np.testing.assert_array_equal(seq.image_rotation, np.eye(3))

    @pytest.mark.parametrize("tilts", [(0.7, 0.0, 0.0), (0.0, -0.4, 0.0), (0.3, -0.5, 0.9)])
    def test_the_axis_follows_its_reflection(self, tilts):
        """Whatever the tilts, the axis after the bend is the mirror image of
        the axis before it: z (reversed, for light that goes towards -z), and
        x and y as an observer sees them in the mirror."""
        turn = rotation(*tilts)
        normal = turn[:, 2]
        mirror = np.eye(3) - 2 * np.outer(normal, normal)
        np.testing.assert_allclose(bent(turn), mirror @ np.diag([1, 1, -1]), atol=1e-15)
        assert np.linalg.det(bent(turn)) == pytest.approx(1.0)

    def test_one_tilt_is_applied_twice(self):
        for tilts in ((0.7, 0.0, 0.0), (0.0, 0.7, 0.0)):
            turn = rotation(*tilts)
            np.testing.assert_allclose(bent(turn), turn @ turn, atol=1e-15)
        # and a turn of the mirror in its own plane does not turn the axis
        np.testing.assert_allclose(bent(rotation(0, 0, 0.4)), np.eye(3), atol=1e-15)

    def test_angles_of_a_rotation(self):
        rng = np.random.default_rng(5)
        for t in rng.uniform(-1.5, 1.5, (50, 3)):
            np.testing.assert_allclose(angles(rotation(*t)), t, atol=1e-12)
        for ty in (math.pi / 2, -math.pi / 2):
            R = rotation(0.3, ty, 0.2)
            np.testing.assert_allclose(rotation(*angles(R)), R, atol=1e-12)


class TestClosedForms:
    def test_a_fold_mirror_turns_the_image(self):
        """An ideal lens, f = 100, and 60 mm behind it a flat mirror at 45
        degrees: the image is 40 mm from the mirror, straight up."""
        lens = lens_of(
            [
                surface(surface_type="paraxial", focal_length=0.1, thickness=60 * MM, is_stop=True),
                surface(
                    thickness=-40 * MM, material="MIRROR", tilt_x=math.pi / 4, axis_after="bend"
                ),
            ],
            field=0.02,
        )
        seq = rt.build_sequence(ld.to_system(lens))
        np.testing.assert_allclose(seq.image_origin, [0, 40 * MM, 60 * MM], atol=1e-16)
        points, directions, _, fo = traced(lens)
        assert fo.efl == pytest.approx(0.1, rel=1e-12)
        assert fo.image_z == pytest.approx(20 * MM, rel=1e-12)
        # as without the mirror, seen in the mirror
        for p, h in zip(points, [(0, 0), (0, 1), (0, -1), (1, 0)]):
            expected = 0.1 * math.tan(0.02) * np.array(h)
            np.testing.assert_allclose(p[:, :2], np.broadcast_to(expected, (10, 2)), atol=1e-14)
        np.testing.assert_allclose(directions[0][0], [0, 0, -1], atol=1e-15)
        lens.surfaces = lens.surfaces[:1]
        lens.surfaces[0].thickness = 0.1
        np.testing.assert_allclose(traced(lens)[0], points * [1, 1, 0], atol=1e-14)

    def test_a_mirror_that_returns_deflects_by_twice_its_tilt(self):
        tilt = 0.03
        lens = lens_of([surface(thickness=-50 * MM, material="MIRROR", tilt_x=tilt, is_stop=True)])
        points, directions, _, _ = traced(lens)
        # light leaves towards -z, tilted up as the mirror looks up
        assert points[0][0, 1] == pytest.approx(50 * MM * math.tan(2 * tilt), rel=1e-12)
        np.testing.assert_allclose(
            directions[0], np.broadcast_to([0, math.sin(2 * tilt), -math.cos(2 * tilt)], (10, 3)),
            atol=1e-15,
        )

    def test_a_decentered_ideal_lens_moves_the_image_with_it(self):
        lens = lens_of(
            [
                surface(thickness=5 * MM, is_stop=True),
                surface(
                    surface_type="paraxial", focal_length=0.1, thickness=0.1,
                    decenter_x=1 * MM, decenter_y=-2 * MM,
                ),
            ]
        )
        points, _, _, _ = traced(lens)
        np.testing.assert_allclose(
            points[0][:, :2], np.broadcast_to([1 * MM, -2 * MM], (10, 2)), atol=1e-16
        )

    def test_a_ball_does_not_notice_a_tilt_about_its_centre(self):
        """Decentering a sphere by R sin a and moving it along by
        R (1 - cos a) is undone by tilting it by a."""
        R, a = 40 * MM, 0.1
        ball = dict(radius=R, thickness=70 * MM, material="N-BK7")
        plain = lens_of([surface(thickness=3 * MM, is_stop=True), surface(**ball)])
        turned = lens_of(
            [
                surface(thickness=3 * MM, is_stop=True),
                surface(
                    **ball, tilt_x=a, decenter_y=R * math.sin(a),
                    decenter_z=R * (1 - math.cos(a)),
                ),
            ]
        )
        for x, y in zip(traced(plain)[:3], traced(turned)[:3]):
            np.testing.assert_allclose(x, y, atol=1e-15)

    def test_a_tilted_plate_moves_the_beam_aside(self):
        """Snell at both faces: t sin(a - a') / cos a'."""
        a, t, n = 0.5, 10 * MM, 1.5168
        plate = dict(tilt_x=a)
        lens = lens_of(
            [
                surface(thickness=20 * MM, is_stop=True),
                surface(thickness=t, material=f"MODEL:{n}:64", **plate),
                # the second face stands t further along the tilted normal
                surface(
                    thickness=50 * MM, **plate,
                    decenter_y=-t * math.sin(a), decenter_z=t * (math.cos(a) - 1),
                ),
            ],
            epd=2 * MM,
        )
        points, directions, _, _ = traced(lens)
        inside = math.asin(math.sin(a) / n)
        aside = t * math.sin(a - inside) / math.cos(inside)
        assert abs(points[0][0, 1]) == pytest.approx(aside, rel=1e-11)
        np.testing.assert_allclose(directions[0], np.broadcast_to([0, 0, 1.0], (10, 3)), atol=1e-14)

    @pytest.mark.parametrize("bend", [False, True])
    def test_an_off_axis_paraboloid_focuses_perfectly(self, bend):
        """The part of a paraboloid h beside its axis, tilted so that its own
        vertex normal is the tangent there, focuses an on-axis beam on the
        parent's focus."""
        f, h = 100 * MM, 60 * MM
        lens = lens_of(
            [
                surface(thickness=20 * MM, is_stop=True),
                surface(
                    radius=-2 * f, conic=-1.0, material="MIRROR", decenter_y=-h, thickness=-f
                ),
            ],
            epd=20 * MM,
        )
        if bend:  # the same mirror, with a flat fold in the way to the focus
            lens.surfaces[1].thickness = -60 * MM
            lens.surfaces.append(
                surface(
                    material="MIRROR", tilt_x=0.4, axis_after="bend", thickness=40 * MM,
                )
            )
            fold = lens.surfaces[2]
            fold.decenter_y = 0.0
        points, _, paths, _ = traced(lens)
        focus = points[0][:, :2]
        assert np.ptp(focus, axis=0).max() < 1e-15
        assert np.ptp(paths[0]) < 1e-15
        if not bend:
            np.testing.assert_allclose(focus[0], [0, -h], atol=1e-15)


class TestModel:
    def test_only_a_mirror_bends(self):
        with pytest.raises(ValueError, match="Only a mirror can bend the axis"):
            surface(radius=50 * MM, material="N-BK7", tilt_x=0.1, axis_after="bend")

    def test_an_element_with_a_moved_surface_is_two_surfaces(self):
        pair = dict(element="L1")
        lens = lens_of(
            [
                surface(radius=50 * MM, thickness=4 * MM, material="N-BK7", is_stop=True, **pair),
                surface(radius=-50 * MM, thickness=45 * MM, tilt_x=0.01, **pair),
            ]
        )
        assert_same_optics(lens, with_coordinate_breaks(lens)[0])

    def test_there_and_back_through_the_component_model(self):
        for i in range(1, 5):
            lens = two_mirrors_and_a_lens(moved("bend"), moved(), moved())
            for k, s in enumerate(lens.surfaces):
                s.is_stop = k == i
            back = ld.from_system(ld.to_system(lens))
            pa, da, la, _ = traced(lens)
            pb, db, lb, _ = traced(back)
            np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-13)
            np.testing.assert_allclose(la, lb, rtol=0, atol=1e-13)

    def test_no_tilt_is_no_tilt(self):
        """A bend without a tilt, and a surface moved by nothing, are the
        plain surfaces, bit for bit."""
        plain = two_mirrors_and_a_lens({}, {}, {})
        bend = two_mirrors_and_a_lens(dict(axis_after="bend"), dict(axis_after="bend"), {})
        for x, y in zip(traced(plain)[:3], traced(bend)[:3]):
            np.testing.assert_array_equal(x, y)
