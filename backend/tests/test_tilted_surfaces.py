"""
Surfaces tilted and decentered by themselves: decenter-and-return, and
mirrors that bend the axis (OPTICS.md, "Tilted and decentered surfaces").

Checked against the same systems written with coordinate breaks, which go
through other code (every break is a frame of its own), against closed forms,
and in test_reference_tilts.py against ray-optics and Optiland.
"""

import math
import re

import numpy as np
import pytest

import kestrova as ks
from optics import _fasttrace
from optics import lens_data as ld
from optics import raytrace as rt
from optics import tolerancing as tl
from optics.fields import resolve_fields
from optics.cad.lens_mesh import system_meshes
from optics.environment import environment_lens
from optics.io import cad_export
from optics.io.breaks import with_coordinate_breaks
from optics.io.lensfile import read_codev, read_zemax, write_codev, write_zemax
from optics.lens_data import LensData, LensSurface, Pickup, Solve, ZoomRow
from optics.io.element_drawing import element_drawings
from optics.lens_layout import lens_layout
from optics.lens_optimize import optimize
from optics.lens_report import _position_notes
from optics.models import AnalysisSettings, FieldPoint
from optics.placement import angles, bent, rotation
from tests.test_tolerance_pairs import cross, traced_pair, wavefronts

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
            surface(radius=110 * MM, thickness=5 * MM, material="N-BK7", **glass),
            surface(radius=-190 * MM, conic=-0.4, thickness=40 * MM),
            surface(radius=-3000 * MM, conic=-1.2, thickness=-35 * MM, material="MIRROR", **first),
            surface(radius=900 * MM, thickness=36 * MM, material="MIRROR", **second),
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


class TestTolerancing:
    """Errors of moved surfaces are those of the same system in breaks: about
    the surface's own vertex, along its own axes, and nothing behind it moves."""

    def lens(self):
        lens = two_mirrors_and_a_lens(moved("bend"), moved(), {})
        # a lens that is tilted as a whole: both its surfaces about one point
        turn = rotation(0.06, -0.04, 0.0)
        front, back = lens.surfaces[1:3]
        for s, at in ((front, 0.0), (back, front.thickness)):
            shift = turn @ [0, 0, at] - [0, 0, at]
            s.decenter_x, s.decenter_y, s.decenter_z = (float(v) for v in shift)
            s.tilt_x, s.tilt_y = 0.06, -0.04
        return lens

    def errors(self, rows):
        one = [(k, i, None) for i in (1, 3, 4) for k in ("DSX", "DSY", "TRX", "TRY")]
        one += [("DLT", i, None) for i in (1, 2, 3)]
        two = [(k, 1, 2) for k in ("DLX", "DLY", "BTX", "BTY")]
        out = []
        for kind, i, last in one + two:
            first = rows[i]
            if kind == "DLT":  # the break behind a surface has its thickness
                first += rows[i] != i
            out.append(
                tl.Tolerance(
                    kind=kind,
                    surface=first,
                    last_surface=None if last is None else rows[last],
                    limit=2e-5 if kind[0] == "D" else 1e-4,
                )
            )
        return out

    def test_each_error_as_with_breaks(self):
        lens = tl.freeze(self.lens())
        breaks, rows, _ = with_coordinate_breaks(lens)
        for a, b in zip(self.errors(range(5)), self.errors(rows)):
            assert_same_optics(tl.apply(lens, [(a, a.limit)]), tl.apply(breaks, [(b, b.limit)]))

    def test_errors_together(self):
        """An element's own errors and those of one of its surfaces, and a
        mirror's, add up in either way of writing the lens."""
        lens = tl.freeze(self.lens())
        breaks, rows, _ = with_coordinate_breaks(lens)
        a = [(t, t.limit) for t in self.errors(range(5))]
        b = [(t, t.limit) for t in self.errors(rows)]
        assert_same_optics(tl.apply(lens, a), tl.apply(breaks, b))

    def test_a_tilted_element_is_an_element_tilted_more(self):
        """The error of an element tilted by a adds to a."""
        lens = tl.freeze(self.lens())
        lens.surfaces[1].tilt_y = lens.surfaces[2].tilt_y = 0.0
        turned = lens.model_copy(deep=True)
        t = lens.surfaces[1].thickness
        for one, a in ((lens, 0.06), (turned, 0.061)):
            for s, at in zip(one.surfaces[1:3], (0.0, t)):
                s.tilt_x = a
                s.decenter_x = 0.0
                s.decenter_y, s.decenter_z = -at * math.sin(a), at * (math.cos(a) - 1)
        error = tl.Tolerance(kind="BTX", surface=1, last_surface=2, limit=1e-3)
        # (not the first-order data: z decenters count as lengths in them)
        for x, y in zip(traced(tl.apply(lens, [(error, 1e-3)]))[:3], traced(turned)[:3]):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-13)

    @pytest.mark.parametrize("metric", [None, tl.ToleranceMetric(kind="mtf_average", frequency=20)])
    @pytest.mark.parametrize("centred", [False, True])
    def test_analysis_as_with_breaks(self, metric, centred):
        """The whole run, its cross terms and its compensators included. The
        focus is found to rounding; where a mirror is tilted too, the search
        ends anywhere in a flat valley."""
        lens = self.lens()
        breaks, rows, _ = with_coordinate_breaks(tl.freeze(lens))
        out = []
        for one, where in ((lens, list(range(5))), (breaks, rows)):
            out.append(
                tl.analyze(
                    one,
                    self.errors(where),
                    trials=200,
                    seed=3,
                    metric=metric,
                    compensators=[tl.Compensator()]
                    + centred * [tl.Compensator(kind="tilt", surface=where[4])],
                )
            )
        a, b = out
        assert a.nominal_rms == pytest.approx(b.nominal_rms, rel=1e-3 if centred else 1e-9)
        # rounding of the paths, 1e-13 m, is 2e-7 waves
        near = 1e-3 if centred else 1e-6
        assert len(a.sensitivities) == len(b.sensitivities) == 19
        for x, y in zip(a.sensitivities, b.sensitivities):
            for name in ("change_plus", "change_minus"):
                assert x[name] == pytest.approx(y[name], rel=near, abs=near), x["kind"]
        assert a.predicted["mean"] == pytest.approx(b.predicted["mean"], rel=near)

    def test_cross_terms_are_those_of_two_errors_traced_together(self):
        """Every pair of errors, some within a group that others move, on
        surfaces that are moved by design (as TestTracedPairs does)."""
        tolerances = self.errors(range(5))
        for t in tolerances:
            t.limit *= 50
        run, model = wavefronts(self.lens(), tolerances, [tl.Compensator()])
        assert model.pairs.without == []
        K = len(tolerances)
        off, size = np.zeros((2, K, K))
        for j in range(K):
            for k in range(j):
                c = traced_pair(run, model.start, j, k)
                size[j, k] = np.linalg.norm(c)
                off[j, k] = np.linalg.norm(cross(model, j, k) - c)
        assert size.max() > 1e-3  # waves
        worst = np.max(off / np.maximum(0.03 * size, 0.01 * size.max()))
        assert worst < 1.0, off / size.max()
        assert np.linalg.norm(off) < 0.02 * np.linalg.norm(size)


class TestDrawing:
    """Elements are drawn, and written for CAD, where the trace has them."""

    def lens(self):
        lens = TestTolerancing().lens()
        lens.surfaces[1].element = lens.surfaces[2].element = "L1"
        return lens

    def test_frames_are_those_of_the_trace(self):
        for lens in (self.lens(), with_coordinate_breaks(self.lens())[0]):
            lens = ld.resolve(lens)
            system, labels, rows = ld._build_rows(
                lens, lens.surfaces[lens.stop_index].semi_diameter, True, keep_dummies=True
            )
            seq = {s.label: s for s in rt.build_sequence(system).surfaces}
            frames = cad_export.vertex_frames(lens)
            assert len(rows) == 5
            for i, label in rows.items():
                np.testing.assert_allclose(frames[i][0], seq[label].origin, atol=1e-15)
                np.testing.assert_allclose(frames[i][1], seq[label].rotation, atol=1e-15)

    @pytest.mark.parametrize("breaks", [False, True])
    def test_rays_meet_the_drawn_surfaces(self, breaks):
        lens = self.lens()
        if breaks:
            lens = with_coordinate_breaks(lens)[0]
        out = lens_layout(lens, rays=5, pupil="ring")
        assert out["warnings"] == [] and len(out["elements"]) == 3
        # rays: start, stop, front, back, mirror, mirror, image
        hits = np.array([r["points"] for r in out["rays"]])
        for element, at in zip(out["elements"], ((2, 3), (4,), (5,))):
            frame = element["frame"]
            z, r = np.array(element["outline"]).T
            for k in at:
                p = (hits[:, k] - frame["origin"]) @ np.array(frame["rotation"])
                h = np.hypot(p[:, 0], p[:, 1])
                # on one of the outline's faces (sampled: to a micrometre)
                gap = [
                    min(
                        abs(z0 + (z1 - z0) * (hh - r0) / (r1 - r0) - zz)
                        for z0, r0, z1, r1 in zip(z, r, z[1:], r[1:])
                        if r0 != r1 and min(r0, r1) - 1e-9 <= hh <= max(r0, r1) + 1e-9
                    )
                    for hh, zz in zip(h, p[:, 2])
                ]
                assert max(gap) < 2e-6
        image = out["image"]["frame"]
        p = (hits[:, -1] - image["origin"]) @ np.array(image["rotation"])
        np.testing.assert_allclose(p[:, 2], 0, atol=1e-15)
        assert np.hypot(p[:, 0], p[:, 1]).max() == pytest.approx(out["image"]["half_height"])

    def test_cad_files_put_the_bodies_there(self):
        """The rim of every face in the STEP file, and the ends of every IGES
        axis, are the points of the body, turned and moved."""
        lens = self.lens()
        bodies, _ = cad_export.lens_bodies(lens)
        text = cad_export.write_step(lens)[0]
        points = np.array(
            [
                [float(v) for v in m.split(",")]
                for m in re.findall(r"CARTESIAN_POINT\('',\(([^)]*)\)\)", text)
            ]
        )
        iges = cad_export.write_iges(lens)[0]
        assert "110," in iges
        for body in bodies:
            assert not body.on_axis
            for face in body.faces:
                for z, r in (face.a, face.b):
                    at = body.origin + body.rotation @ [r, 0, z]
                    if r > 0:
                        assert np.linalg.norm(points - at, axis=1).min() < 1e-6

    def test_a_wedge_is_left_out(self):
        lens = self.lens()
        lens.surfaces[2].tilt_x += 1e-3
        out = lens_layout(lens)
        assert len(out["elements"]) == 2
        assert "decentred or tilted against each other" in out["warnings"][0]


class TestLensFiles:
    """Files have coordinate breaks in place of a surface's own tilts, and
    say so."""

    @pytest.mark.parametrize("write, read", [(write_codev, read_codev), (write_zemax, read_zemax)])
    @pytest.mark.parametrize("order", ["decenter_then_tilt", "tilt_then_decenter"])
    def test_a_file_has_the_same_lens(self, write, read, order):
        lens = two_mirrors_and_a_lens(
            moved("bend", order), moved(order=order), moved(order=order)
        )
        text, warnings = write(lens)
        assert [w.split(":")[0] for w in warnings] == [
            f"Surface {i} is tilted or decentered by itself" for i in (1, 3, 4)
        ]
        back = read(text).lens
        assert_same_optics(lens, back.model_copy(update={"analysis_settings": lens.analysis_settings}))

    def test_a_break_that_tilts_first_in_code_v(self):
        """Its decenter comes first in the file: it is turned to fit (the
        order was lost before, and the lens was another)."""
        lens = lens_of(
            [
                surface(thickness=10 * MM, is_stop=True),
                surface(
                    surface_type="coordinate_break",
                    **{**moved(order="tilt_then_decenter"), "axis_after": "return"},
                ),
                surface(radius=60 * MM, thickness=5 * MM, material="N-BK7"),
                surface(radius=-90 * MM, thickness=50 * MM),
            ],
            field=0.02,
        )
        back = read_codev(write_codev(lens)[0]).lens
        assert_same_optics(lens, back.model_copy(update={"analysis_settings": lens.analysis_settings}))

    def test_zoomed_tilts(self):
        """A scan mirror: its angle zooms, and the axis behind it follows."""
        lens = lens_of(
            [
                surface(thickness=30 * MM, is_stop=True, semi_diameter=4 * MM),
                surface(thickness=-40 * MM, material="MIRROR", tilt_x=0.7, axis_after="bend"),
            ],
        )
        lens.zoom = [ZoomRow(surface=1, parameter="tilt_x", values=[0.7, 0.8])]
        lens.configuration_names = ["a", "b"]
        lens = LensData.model_validate(lens.model_dump())
        back = read_codev(write_codev(lens)[0]).lens
        for k in range(2):
            one = ld.configured(back, k)
            one.analysis_settings = lens.analysis_settings
            assert_same_optics(ld.configured(lens, k), one)


class TestDrawingsAndReport:
    def test_a_wedge_is_on_its_drawing(self):
        lens = TestDrawing().lens()
        (plain,) = element_drawings(lens)
        assert plain["center_thickness"] == pytest.approx(5 * MM, rel=1e-12)
        assert not any("Against" in label for label, _ in plain["right"])
        lens.surfaces[1].tilt_x = lens.surfaces[1].tilt_y = 0.0
        lens.surfaces[1].decenter_y = 0.0
        lens.surfaces[2].tilt_x = math.radians(0.5)
        lens.surfaces[2].tilt_y = lens.surfaces[2].decenter_y = 0.0
        lens.surfaces[2].decenter_x = lens.surfaces[2].decenter_z = 0.0
        (wedge,) = element_drawings(lens)
        assert dict(wedge["right"])["Against the left surface"] == "tilt x 0.5000°"

    def test_the_report_says_where_a_surface_is(self):
        lens = lens_of(
            [
                surface(thickness=10 * MM, is_stop=True),
                surface(
                    material="MIRROR",
                    thickness=-20 * MM,
                    tilt_x=math.radians(30),
                    decenter_y=1 * MM,
                    axis_after="bend",
                ),
            ]
        )
        notes = _position_notes(lens.surfaces[1])
        assert notes == ["decenter y 1.0000", "tilt x 30°", "axis bent"]
        assert _position_notes(lens.surfaces[0]) == []


class TestOtherUses:
    """What walks the geometry by its own way."""

    def test_meshes_stand_where_the_trace_has_them(self):
        lens = TestDrawing().lens()
        lens.surfaces[2].conic = 0.0
        system = ld.to_system(lens)
        seq = rt.build_sequence(system)
        meshes, _ = system_meshes(system)
        found = 0
        for mesh in meshes:
            s = next(s for s in seq.surfaces if s.component_id == mesh.name)
            points = np.array([[v.x, v.y, v.z] for t in mesh.triangles for v in (t.v0, t.v1, t.v2)])
            local = (points * MM - s.origin) @ s.rotation
            on = np.abs(local[:, 2] - s.shape.sag(local[:, 0], local[:, 1])) < 1e-12
            found += 1
            assert on.sum() > 1000 and np.linalg.norm(local, axis=1).min() < 1e-15
        assert found >= 2

    def test_warm_mount_moves_decenters_with_it(self):
        lens = two_mirrors_and_a_lens(moved("bend"), moved(), moved())
        warm = environment_lens(lens, 70.0, mount_cte=20.0)
        for s, w in zip(lens.surfaces, warm.surfaces):
            assert w.decenter_y == pytest.approx(s.decenter_y * 1.001, rel=1e-12)
            assert w.tilt_x == s.tilt_x
        assert environment_lens(lens, 70.0).surfaces[3].decenter_y == lens.surfaces[3].decenter_y

    def test_optimizing_a_tilt(self):
        """A fold mirror's tilt and a lens's decenter are found again from a
        ray's place in the image."""
        lens = lens_of(
            [
                surface(thickness=20 * MM, is_stop=True),
                surface(
                    surface_type="paraxial",
                    focal_length=100 * MM,
                    thickness=40 * MM,
                    decenter_x=0.1 * MM,
                ),
                surface(material="MIRROR", thickness=-60 * MM, tilt_x=0.31),
            ]
        )
        lens.surfaces[1].variables = ["decenter_x"]
        lens.surfaces[2].variables = ["tilt_x"]
        # without a decenter the chief ray meets the centre of the lens; at
        # tilt t the ray leaves at 2 t: y = 60 mm tan 2t on the image
        lens.merit.image_weight = 0.0
        lens.merit.operands = [
            ld.Operand(kind="ray_x", target=0.0, weight=1.0),
            ld.Operand(kind="ray_y", target=60 * MM * math.tan(0.6), weight=1.0),
        ]
        best = optimize(LensData.model_validate(lens.model_dump()))["lens"]
        assert abs(best.surfaces[2].tilt_x) == pytest.approx(0.3, abs=1e-6)
        assert best.surfaces[1].decenter_x == pytest.approx(0.0, abs=1e-9)

    def test_every_analysis_as_with_breaks(self):
        """All that a script can ask of a lens, but for the rows' numbers."""
        lens = ld.resolve(two_mirrors_and_a_lens(moved("bend"), moved(), moved()))
        breaks, rows, _ = with_coordinate_breaks(lens)
        a, b = ks.Lens(lens), ks.Lens(breaks)

        def numbers(value) -> list:
            if isinstance(value, dict):
                return [
                    n
                    for k, v in value.items()
                    if k not in ("surface", "surface_name", "label", "labels")
                    for n in numbers(v)
                ]
            if isinstance(value, (list, tuple, np.ndarray)):
                return [n for v in value for n in numbers(v)]
            return [value]

        def assert_same(x: list, y: list, rel: float, note) -> None:
            assert len(x) == len(y) > 3
            for p, q in zip(x, y):
                if isinstance(p, (int, float)) and not isinstance(p, bool):
                    assert p == pytest.approx(q, rel=rel, abs=1e-12, nan_ok=True), note
                else:
                    assert p == q, note

        for name, options in (
            ("first_order", {}),
            ("fields", {}),
            ("mtf", {"field": 1}),
            ("line_spread", {"field": 1}),
            ("distortion_grid", {}),
            ("seidel", {}),
            ("merit", {}),
            ("ghosts", {}),
            ("polarization", {"field": 1}),
            ("beam", {"waist_radius": 1e-3}),
        ):
            x, y = (numbers(getattr(one, name)(**options)) for one in (a, b))
            assert_same(x, y, 1e-7, name)
        # sums whose smallest values, near the MTF's cutoff, hold fewer digits
        for name in ("huygens_mtf", "huygens_psf"):
            x, y = (numbers(getattr(one, name)(1)) for one in (a, b))
            assert len(x) == len(y) > 100
            for p, q in zip(x, y):
                same = p == q or p == pytest.approx(q, rel=1e-6, abs=1e-6)
                assert same, (name, p, q)
        for i, k in enumerate([*rows, len(breaks.surfaces)]):
            x, y = numbers(a.footprint(i)), numbers(b.footprint(k))
            assert_same(x, y, 1e-9, i)

    def test_the_compiled_trace(self, monkeypatch):
        if not _fasttrace.AVAILABLE:
            pytest.skip("numba is not installed")
        lens = two_mirrors_and_a_lens(moved("bend"), moved(), moved())
        assert _fasttrace.supports(rt.build_sequence(ld.to_system(lens)))
        fast = traced(lens)
        monkeypatch.setattr(_fasttrace, "supports", lambda seq: False)
        slow = traced(lens)
        for x, y in zip(fast[:3], slow[:3]):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-15)
