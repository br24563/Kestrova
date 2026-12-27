"""
Tilt and decenter compensators (optics.tolerance_centring and
optics.tolerancing): against closed forms, against a direct minimisation with
traced lenses, and in the estimate against builds traced exactly.
"""

import math

import numpy as np
import pytest
from scipy.optimize import least_squares, lsq_linear

from optics import tolerancing as tl
from optics.lens_data import LensData, LensSurface
from optics.models import FieldPoint
from optics.tolerance_centring import ALIKE, Hold, all_sides, bounded
from optics.tolerance_metric import ToleranceMetric
from tests.corpus import all_lenses
from tests.test_irregularity import one_surface
from tests.test_tolerance_pairs import singlet, triplet
from tests.test_tolerancing_zoom import glass_zoom

WL = 587.5618e-9
Comp = tl.Compensator
FOCUS = Comp()


def tol(kind, surface, limit, last=None, **kw) -> tl.Tolerance:
    return tl.Tolerance(
        kind=kind, surface=surface, limit=limit, last_surface=last, **kw
    )


def middle(kind="decenter", **kw) -> tl.Compensator:
    """The middle element of a triplet."""
    return Comp(kind=kind, surface=2, last_surface=3, **kw)


def runs(lens, tolerances, compensators, metric=tl.RMS_WAVEFRONT, **kw) -> tl._Builds:
    """What traces builds of the lens exactly."""
    options = {"rings": 6, "configuration": 0, "configurations": None} | kw
    builds, _ = tl._begin(
        lens, tolerances, tl._adjustments(compensators), metric, **options
    )
    for run in builds.runs:
        run.finish()
    builds.find_alike()
    return builds


class TestCompensator:
    def test_two_directions_unless_one_is_asked_for(self):
        both = tl._adjustments([FOCUS, middle(limit=1e-5), Comp(kind="image_tilt")])
        assert [c.label for c in both] == [
            "back_focus",
            "decenter x S2..S3",
            "decenter y S2..S3",
            "image tilt x",
            "image tilt y",
        ]
        assert [c.limit for c in both] == [None, 1e-5, 1e-5, None, None]
        assert [c.units for c in both] == ["m", "m", "m", "rad", "rad"]
        (one,) = tl._adjustments([Comp(kind="tilt", surface=1, axis="y")])
        assert one.label == "tilt y S1"
        assert [c.label for c in tl._adjustments(None)] == ["back_focus"]

    @pytest.mark.parametrize(
        "wrong, said",
        [
            ({"kind": "decenter"}, "needs a surface"),
            ({"kind": "image_tilt", "surface": 2}, "takes no surface"),
            ({"kind": "thickness"}, "needs a surface"),
            ({"kind": "back_focus", "axis": "x"}, "no axis"),
            ({"kind": "thickness", "surface": 1, "last_surface": 2}, "last_surface"),
            ({"kind": "tilt", "surface": 3, "last_surface": 2}, "precedes"),
        ],
    )
    def test_what_makes_no_sense(self, wrong, said):
        with pytest.raises(ValueError, match=said):
            Comp(**wrong)

    @pytest.mark.parametrize(
        "wrong, said",
        [
            (Comp(kind="decenter", surface=2), "give last_surface"),
            (Comp(kind="tilt", surface=4, last_surface=9), "the lens has 6"),
            (Comp(kind="tilt", surface=1, last_surface=2), "share some surfaces"),
        ],
    )
    def test_what_this_lens_has_no_place_for(self, wrong, said):
        error = tol("DLX", 2, 1e-5, 3)
        for call in (tl.analyze, tl.monte_carlo):
            with pytest.raises(ValueError, match=said):
                call(triplet(), [error], [wrong], trials=1)

    @pytest.mark.parametrize("span", [(2, 3), (3, 3)])
    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_moves_as_the_error_does(self, span, axis):
        lens, kinds = tl.freeze(triplet()), {"decenter": "DL", "tilt": "BT"}
        if span[0] == span[1]:
            kinds = {"decenter": "DS", "tilt": "TR"}
        for kind, name in kinds.items():
            c = Comp(kind=kind, surface=span[0], last_surface=span[1], axis=axis)
            last = span[1] if name in ("DL", "BT") else None
            error = tol(name + axis.upper(), span[0], 1.0, last)
            assert tl.apply(lens, [], [(c, 1e-3)]) == tl.apply(lens, [(error, 1e-3)])
            # and adds to an error of the same surfaces
            both = tl.apply(lens, [(error, 3e-4)], [(c, 7e-4)])
            for a, b in zip(both.surfaces, tl.apply(lens, [(error, 1e-3)]).surfaces):
                for of in ("decenter_x", "decenter_y", "decenter_z", "thickness"):
                    assert getattr(a, of) == pytest.approx(getattr(b, of), abs=1e-15)

    @pytest.mark.parametrize("axis, across", [("x", 1), ("y", 0)])
    def test_a_tilted_image(self, axis, across):
        """A height h on an image turned by t is h sin t nearer or farther,
        which defocuses the ideal lens by that."""
        t, field = 2e-3, math.radians(4.0)
        lens = singlet()
        at = {"x": field} if across == 0 else {"y": field}
        lens = lens.model_copy(
            update={"fields": [FieldPoint(), FieldPoint(**at)]}, deep=True
        )
        moved = Comp(kind="image_tilt", axis=axis)
        builds = runs(lens, [], [moved], whole_field=False)
        run = builds.runs[0]
        focus = runs(lens, [], [FOCUS], whole_field=False).runs[0]
        tilted = run.residuals([], [t]) - run.residuals([], [0.0])
        nearer = focus.residuals([], [1e-5]) - focus.residuals([], [-1e-5])
        fidx = tl._field_index(run.probe)
        assert np.linalg.norm(tilted[fidx == 0]) < 1e-4 * np.linalg.norm(tilted)
        slope = nearer[fidx == 1] / 2e-5
        z = float(tilted[fidx == 1] @ slope / (slope @ slope))
        height = 0.0999 * math.tan(field)
        sign = 1.0 if axis == "x" else -1.0
        assert z == pytest.approx(sign * height * t, rel=0.02)


def table(lens) -> list[tuple]:
    return [(round(f.x, 9), round(f.y, 9), round(f.weight, 9)) for f in lens.fields]


class TestAllSides:
    def test_a_list_along_one_line_is_a_round_field(self):
        lens = triplet()
        size = [f.y for f in lens.fields]
        whole, images = all_sides(tl.freeze(lens))
        assert [f.y for f in whole.fields[: len(size)]] == size
        assert images == [1] * 3 + [2] * 3
        last = [f for f, i in zip(whole.fields[len(size) :], images) if i == 2]
        at = np.array([[f.x, f.y] for f in last]) / size[2]
        np.testing.assert_allclose(at, [[-1, 0], [0, -1], [1, 0]], atol=1e-15)
        shares = [f.weight for f in whole.fields]
        assert shares[0] == lens.fields[0].weight
        assert sum(shares) == pytest.approx(sum(f.weight for f in lens.fields))

    def test_a_field_in_x_and_y_is_a_sensor(self):
        points = [FieldPoint(), FieldPoint(x=0.03, y=0.02), FieldPoint(x=0.03)]
        lens = singlet().model_copy(update={"fields": points})
        whole, images = all_sides(tl.freeze(lens))
        assert set(table(whole)) == {
            (0.0, 0.0, 1.0),
            *((x, y, 0.25) for x in (0.03, -0.03) for y in (0.02, -0.02)),
            (0.03, 0.0, 0.5),
            (-0.03, 0.0, 0.5),
        }
        assert images == [1, 1, 1, 2]

    def test_points_that_are_listed_are_not_added(self):
        points = [FieldPoint(y=0.02, weight=3.0), FieldPoint(y=-0.02, weight=1.0)]
        lens = singlet().model_copy(update={"fields": points})
        whole, images = all_sides(tl.freeze(lens))
        assert len(whole.fields) == 4 and len(images) == 2
        assert [f.weight for f in whole.fields] == [1.0] * 4

    def test_the_pupil_turns_with_the_field(self):
        point = FieldPoint(y=0.02, vux=0.1, vlx=0.2, vuy=0.3, vly=0.4)
        lens = singlet().model_copy(update={"fields": [point]})
        builds = runs(lens, [], [FOCUS], whole_field=True)
        r = builds.runs[0].residuals([], [0.0])
        fidx = tl._field_index(builds.runs[0].probe)
        sizes = [np.linalg.norm(r[fidx == k]) for k in range(4)]
        # of the lens as designed all are alike
        np.testing.assert_allclose(sizes, sizes[0], rtol=1e-9)
        opposite = all_sides(tl.freeze(lens))[0].fields[2]
        assert (opposite.vux, opposite.vlx) == (0.2, 0.1)
        assert (opposite.vuy, opposite.vly) == (0.4, 0.3)

    def test_a_lens_with_less_symmetry(self):
        fields = [FieldPoint(), FieldPoint(x=0.01, y=0.02)]
        lens = tl.freeze(singlet().model_copy(update={"fields": fields}))
        # a cylinder is its own image in x and in y, but not turned by 90 degrees
        rows = [s.model_copy() for s in lens.surfaces]
        rows[1] = LensSurface(
            surface_type="toroid", radius=0.1, thickness=0.006, material="N-BK7"
        )
        cylinder = lens.model_copy(update={"surfaces": rows})
        assert len(all_sides(cylinder)[1]) == 3
        line = cylinder.model_copy(update={"fields": [FieldPoint(y=0.02)]})
        assert table(all_sides(line)[0]) == [(0.0, 0.02, 0.5), (0.0, -0.02, 0.5)]
        # moved up it has only the left and the right alike
        moved = tl.apply(lens, [(tol("DLY", 1, 1e-3, 2), 1e-3)])
        assert table(all_sides(moved)[0]) == [
            (0.0, 0.0, 1.0),
            (0.01, 0.02, 0.5),
            (-0.01, 0.02, 0.5),
        ]
        both = tl.apply(moved, [(tol("DLX", 1, 1e-3, 3), 1e-3)])
        assert all_sides(both) == (both, [])

    def test_no_table_and_no_field(self):
        lens = singlet().model_copy(update={"fields": [FieldPoint()]})
        assert all_sides(lens) == (lens, [])
        whole, images = all_sides(tl.freeze(LensData.model_validate(one_surface())))
        assert not images or len(images) % 3 == 0

    @pytest.mark.parametrize(
        "metric",
        [
            tl.RMS_WAVEFRONT,
            ToleranceMetric(kind="spot_rms"),
            ToleranceMetric(kind="mtf_tangential", frequency=30.0),
            ToleranceMetric(kind="mtf_sagittal", frequency=30.0, over_fields="worst"),
            ToleranceMetric(kind="mtf_average", frequency=30.0, over_fields="average"),
            ToleranceMetric(kind="image_height", field=1),
        ],
        ids=lambda m: f"{m.kind}-{m.over_fields}",
    )
    def test_the_lens_as_designed_is_as_good(self, metric):
        """Nothing about the nominal lens changes, nor which field is the last."""
        errors = [tol("DLT", 1, 1e-5)]
        listed, whole = (
            tl.analyze(
                triplet(), errors, trials=100, metric=metric, check=0, whole_field=w
            )
            for w in (False, True)
        )
        assert whole.nominal == pytest.approx(listed.nominal, rel=1e-5)
        assert not listed.added_fields and len(whole.added_fields) == 6
        assert whole.added_fields[-1]["of"] == 2

    def test_one_side_alone_would_tilt_the_image(self):
        """The field of an ordinary triplet is curved: with the fields listed on
        one side only, tilting the image follows them there and doubles the
        error on the other side. On all sides it does not move."""
        image = [FOCUS, Comp(kind="image_tilt")]
        errors = [tol("DLT", 1, 1e-6)]
        one_side = tl.analyze(triplet(), errors, image, trials=50, whole_field=False)
        whole = tl.analyze(triplet(), errors, image, trials=50)
        assert abs(one_side.compensators[1]["nominal"]) > 1e-3
        assert one_side.nominal < 0.98 * whole.nominal
        assert whole.compensators[1]["nominal"] == pytest.approx(0.0, abs=1e-9)
        assert whole.nominal == pytest.approx(
            tl.analyze(triplet(), errors, trials=50).nominal, rel=1e-6
        )
        # where that image is on all sides
        run = runs(triplet(), errors, image).runs[0]
        z = [c["nominal"] for c in one_side.compensators]
        assert np.linalg.norm(run.residuals([0.0], z)) > 1.02 * whole.nominal


class TestClosedForms:
    def test_a_tilt_undoes_a_decentered_sphere(self):
        """A sphere moved by h and turned about its vertex so that its center
        is on the axis again is where it was, but for the h^2 / 2R by which it
        comes nearer, which the focus takes out."""
        R, h = 0.1, 2e-4
        c = Comp(kind="tilt", surface=1, last_surface=1)
        errors = [tol("DSY", 1, h), tol("DSX", 1, h)]
        builds = runs(singlet(), errors, [FOCUS, c])
        run = builds.runs[0]
        (z0,) = builds.refocus([0.0, 0.0])
        nominal = run.residuals([0.0, 0.0], z0)
        for d, about, sign in (([h, 0.0], 1, 1.0), ([0.0, h], 2, -1.0)):
            (z,) = builds.refocus(d)
            # to a part of the order of h / R
            assert z[about] == pytest.approx(sign * math.asin(h / R), rel=5e-3)
            assert z[3 - about] == pytest.approx(0.0, abs=1e-7)
            alone = np.linalg.norm(run.residuals(d, z0) - nominal)
            assert alone > 0.02
            assert np.linalg.norm(run.residuals(d, z) - nominal) < 5e-3 * alone
        # and so in the estimate, in the table and for errors together
        a = tl.analyze(singlet(), errors, [FOCUS, c], trials=400, check=10)
        row = a.sensitivities[0]
        assert row["compensation_plus"][1] == pytest.approx(h / R, rel=5e-3)
        assert abs(row["change_plus"]) < 1e-4
        moves = a.compensators[1]
        assert moves["max_change"] == pytest.approx(h / R, rel=0.02)
        assert moves["typical_change"] == pytest.approx(h / R / math.sqrt(3), rel=0.05)

    def test_the_coma_of_a_decentered_element(self):
        """Third-order theory: an element at the stop with the spherical
        aberration S_I / 8 rho^4, moved aside by h, has the coma
        (S_I / 2) (h / a) rho^3 cos(theta) on the axis, a being half its
        aperture. Another element elsewhere undoes it by its own."""
        from optics.raytrace import seidel_sums

        a = 0.0125
        lens = singlet().model_copy(update={"fields": [FieldPoint()]})
        rows = [s.model_copy() for s in lens.surfaces]
        rows[0].thickness = 0.0
        lens = lens.model_copy(update={"surfaces": rows})
        c = Comp(kind="decenter", surface=1, last_surface=2)
        run = runs(lens, [], [c]).runs[0]
        total = seidel_sums(tl._merit_system(lens)).S1
        coma = total / 2.0 / WL / a / math.sqrt(72.0)  # RMS, tilt removed, by h
        slope = np.linalg.norm(run.slopes, axis=0)
        np.testing.assert_allclose(slope, coma, rtol=0.05)

    def test_one_plate_undoes_the_coma_of_another(self):
        """Two plates with r^4 on them, in the parallel light before an ideal
        lens: moved by h each adds 4 (n - 1) A h r^3 cos(theta) to the
        wavefront, so the second has to go by -h A1 / A2."""
        A1, A2 = 1000.0, -800.0
        lens = plates(A1, A2)
        h = 1e-4
        mover = Comp(kind="decenter", surface=3, last_surface=4)
        errors = [tol("DLX", 1, h, 2), tol("DLY", 1, h, 2)]
        builds = runs(lens, errors, [FOCUS, mover])
        (z,) = builds.refocus([h, -h / 2])
        assert z[1] == pytest.approx(-h * A1 / A2, rel=0.01)
        assert z[2] == pytest.approx(h / 2 * A1 / A2, rel=0.01)
        run = builds.runs[0]
        (z0,) = builds.refocus([0.0, 0.0])
        nominal = run.residuals([0.0, 0.0], z0)
        left = run.residuals([h, -h / 2], z) - nominal
        before = run.residuals([h, -h / 2], z0) - nominal
        assert np.linalg.norm(before) > 0.03
        # what is left are the terms in h^2, astigmatism and focus
        assert np.linalg.norm(left) < 0.03 * np.linalg.norm(before)
        a = tl.analyze(lens, errors, [FOCUS, mover], trials=100, check=10)
        row = a.sensitivities[0]
        assert row["compensation_plus"][1] == pytest.approx(-h * A1 / A2, rel=0.01)
        assert row["change_plus"] < 0.03 * np.linalg.norm(before)

    def test_a_mirror_by_itself(self):
        """A Cassegrain is collimated by its secondary: turning that undoes the
        coma of having it off the axis, and leaves some astigmatism."""
        lens = dict(all_lenses())["hubble-ota"]
        errors = [tol("DSY", 1, 1e-4), tol("TRX", 0, 2e-5)]
        turned = Comp(kind="tilt", surface=1)
        focused = tl.analyze(lens, errors, trials=200, check=0, whole_field=True)
        both = tl.analyze(lens, errors, [FOCUS, turned], trials=200, check=10)
        for before, after in zip(focused.sensitivities, both.sensitivities):
            assert before["change_plus"] > 1e-3
            assert after["change_plus"] < 0.15 * before["change_plus"]
        assert both.check["relative_difference"] < 0.05


def _size(run, d, z) -> float:
    return float(np.linalg.norm(run.residuals(d, z)))


def plates(a1: float, a2: float) -> LensData:
    """Two plates in parallel light behind the stop and an ideal lens, f/5,
    on axis."""

    def plate(a):
        return [
            LensSurface(
                surface_type="even_asphere",
                aspheric_coefficients=[a],
                thickness=1e-3,
                material="N-BK7",
            ),
            LensSurface(thickness=1e-3),
        ]

    return LensData(
        surfaces=[
            LensSurface(is_stop=True, thickness=1e-3),
            *plate(a1),
            *plate(a2),
            LensSurface(surface_type="paraxial", focal_length=0.1, thickness=0.1),
        ],
        entrance_pupil_diameter=0.02,
        object_distance=None,
        fields=[FieldPoint()],
        field_type="angle",
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )


class TestAlike:
    """Compensators that do nothing, or the same as another."""

    def sphere(self, **kw):
        return [
            FOCUS,
            Comp(kind="decenter", surface=1, last_surface=1, **kw),
            Comp(kind="tilt", surface=1, last_surface=1),
        ]

    def test_a_sphere_decentered_and_tilted(self):
        """Both do the same: each does half, for all the errors there are."""
        R, h = 0.1, 2e-4
        builds = runs(singlet(), [tol("DSY", 1, h)], self.sphere())
        assert builds.runs[0].hold.alike == [[1, 4], [2, 3]]
        (z,) = builds.refocus([h])
        assert z[2] == pytest.approx(-h / 2, rel=0.02)
        assert z[3] == pytest.approx(h / 2 / R, rel=0.02)
        errors = [tol("DSY", 1, h), tol("DLT", 1, 1e-4), tol("TRY", 2, 1e-3)]
        a = tl.analyze(singlet(), errors, self.sphere(), trials=500, check=10)
        turned = [FOCUS, self.sphere()[2]]
        one = tl.analyze(singlet(), errors, turned, trials=500, check=0)
        both, alone = a.compensators, one.compensators
        assert [c["same_as"] for c in both] == [
            [],
            ["tilt y S1"],
            ["tilt x S1"],
            ["decenter y S1"],
            ["decenter x S1"],
        ]
        assert not any(c["same_as"] for c in alone)
        # no better than with one of them, and no farther
        assert a.predicted["mean"] == pytest.approx(one.predicted["mean"], rel=1e-3)
        for k in (0, 1):
            assert both[3 + k]["max_change"] == pytest.approx(
                alone[1 + k]["max_change"] / 2, rel=0.05
            )
        assert a.check["relative_difference"] < 0.02

    def test_one_goes_on_where_the_other_is_at_its_limit(self):
        R, h, most = 0.1, 2e-4, 3e-5
        errors = [tol("DSY", 1, h)]
        builds = runs(singlet(), errors, self.sphere(limit=most))
        (z,) = builds.refocus([h])
        assert z[2] == pytest.approx(-most, rel=1e-5)
        assert z[3] == pytest.approx((h - most) / R, rel=0.01)
        a = tl.analyze(singlet(), errors, self.sphere(limit=most), trials=500)
        assert a.sensitivities[0]["at_limit"] == ["decenter y S1"]
        rows = a.compensators
        assert rows[2]["max_abs"] == pytest.approx(most, rel=1e-6)
        assert rows[2]["at_limit"] == pytest.approx(1 - 2 * most / h, abs=0.06)
        assert rows[3]["at_limit"] == 0.0

    def test_a_compensator_that_does_nothing(self):
        """A plate in parallel light can be anywhere: it is left alone."""
        lens = plates(40.0, 0.0)
        errors = [tol("DLX", 1, 1e-4, 2), tol("TRY", 2, 1e-4)]
        idle = [Comp(kind=k, surface=3, last_surface=4) for k in ("decenter", "tilt")]
        a = tl.analyze(lens, errors, [FOCUS, *idle], trials=200, check=5)
        b = tl.analyze(lens, errors, trials=200, check=0, whole_field=True)
        for row in a.compensators[1:]:
            assert row["idle"] and row["max_abs"] == 0.0
        assert not a.compensators[0]["idle"]
        np.testing.assert_allclose(a.predicted["mean"], b.predicted["mean"], rtol=1e-9)
        exact = tl.monte_carlo(lens, errors, [FOCUS, *idle], trials=3)
        assert np.all(np.array(exact["compensation"])[:, 1:] == 0.0)
        assert exact["compensators"][1]["idle"]

    def test_the_same_compensator_twice(self):
        errors = [tol("DLY", 0, 2e-5, 1)]
        once = tl.analyze(triplet(), errors, [middle()], trials=100, check=0)
        twice = tl.analyze(triplet(), errors, [middle(), middle()], trials=100, check=3)
        assert twice.predicted["mean"] == pytest.approx(once.predicted["mean"])
        half = once.compensators[1]["max_change"] / 2
        for k in (1, 3):
            assert twice.compensators[k]["max_change"] == pytest.approx(half, rel=1e-6)

    def test_what_is_held(self):
        """Two columns at an angle phi do less together than 2 sin(phi/2)."""
        rng = np.random.default_rng(3)
        Q = np.linalg.qr(rng.normal(size=(50, 4)))[0]
        for phi in (0.5 * ALIKE, 3.0 * ALIKE):
            G = np.stack(
                [
                    1e4 * Q[:, 0],
                    2e3 * (Q[:, 1] + 0.7 * Q[:, 0]),
                    50.0 * (Q[:, 1] * math.cos(phi) + Q[:, 2] * math.sin(phi)),
                    1e-9 * Q[:, 3],
                ],
                axis=1,
            )
            hold = Hold(G, [None, 1e-3, 1e-2, 1e-2])
            assert hold.idle.tolist() == [False, False, False, True]
            same = phi < ALIKE
            assert hold.alike == ([[1, 2]] if same else [])
            r = rng.normal(size=50)
            z = hold.solve((G.T @ G)[None], (G.T @ r)[None], [None] * 4)[0]
            assert z[3] == 0.0
            free = np.linalg.lstsq(G[:, :3], -r, rcond=None)[0]
            if same:
                assert np.all(np.abs(z[1:3]) < np.abs(free[1:3]))
                np.testing.assert_allclose(hold.along(z), z, atol=1e-12)
            else:
                np.testing.assert_allclose(z[:3], free, rtol=1e-6)

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_bounded_least_squares(self, n):
        rng = np.random.default_rng(n)
        A = rng.normal(size=(200, n + 1, n)) + rng.normal(size=(200, n + 1, 1))
        b = 3 * rng.normal(size=(200, n + 1))
        most = np.where(np.arange(n) == 1, np.inf, rng.uniform(0.2, 1.0, n))
        H = np.einsum("nij,nik->njk", A, A)
        y = bounded(H, np.einsum("nij,ni->nj", A, b), most)
        for k in range(200):
            best = lsq_linear(A[k], -b[k], bounds=(-most, most), tol=1e-14).x
            np.testing.assert_allclose(y[k], best, atol=1e-6)


#: Errors that need centring, and focus.
ERRORS = [
    tol("DLT", 1, 2e-5),
    tol("DLY", 0, 3e-5, 1),
    tol("BTX", 4, 5e-4, 5),
    tol("TRY", 3, 4e-4),
    tol("DFA", 2, 1.5),
]
EVERY = [FOCUS, middle(), Comp(kind="tilt", surface=4, last_surface=5), "image"]
EVERY = [Comp(kind="image_tilt") if c == "image" else c for c in EVERY]


def directly(builds, d, limits=None) -> np.ndarray:
    """The compensators of a build by a general search on traced lenses that
    knows nothing of slopes or of what does the same."""
    run = builds.runs[0]
    scale = np.array([1e-4 if c.units == "m" else 1e-3 for c in run.compensators])
    most = np.inf if limits is None else np.array(limits) / scale
    found = least_squares(
        lambda y: run.residuals(d, y * scale),
        np.zeros(len(scale)),
        bounds=(-most, most) if limits is not None else (-np.inf, np.inf),
        jac="3-point",
        diff_step=1e-3,
        xtol=1e-14,
        ftol=1e-15,
        gtol=1e-14,
    )
    return found.x * scale


class TestDirectMinimisation:
    @pytest.mark.parametrize("limited", [False, True])
    def test_a_random_build(self, limited):
        compensators = EVERY
        if limited:
            compensators = [c.model_copy() for c in EVERY]
            compensators[1].limit = 1e-6
            compensators[3].limit = 1e-4
        errors = tl._Errors(ERRORS)
        builds = runs(triplet(), errors.terms, compensators)
        assert not builds.runs[0].hold.matters
        for d in errors.draw(np.random.default_rng(2), 3):
            (z,) = builds.refocus(d)
            limits = [c.limit or 1.0 for c in builds.runs[0].compensators]
            best = directly(builds, d, limits if limited else None)
            run = builds.runs[0]
            assert _size(run, d, z) == pytest.approx(_size(run, d, best), abs=1e-7)
            if limited:
                assert np.any(np.abs(z) > 0.999999 * np.array(limits))
                assert np.all(np.abs(z) <= limits)
            units = np.array(
                [1e-6 if c.units == "m" else 1e-5 for c in builds.runs[0].compensators]
            )
            assert np.all(np.abs(z - best) < 0.2 * units), (z, best)

    def test_the_sensitivity_table(self):
        a = tl.analyze(triplet(), ERRORS[:4], EVERY, trials=100, check=0)
        builds = runs(triplet(), ERRORS[:4], EVERY)
        for k, row in enumerate(a.sensitivities):
            d = np.zeros(4)
            d[k] = ERRORS[k].limit
            best = _size(builds.runs[0], d, directly(builds, d))
            assert row["plus"] == pytest.approx(best, abs=2e-5)


METRICS = {
    "rms": None,
    "mtf": ToleranceMetric(
        kind="mtf_average", frequency=20.0, over_fields="worst", minimum=0.6
    ),
    "spot": ToleranceMetric(kind="spot_rms"),
    "efl": ToleranceMetric(kind="efl"),
}


class TestEstimate:
    @pytest.mark.parametrize("metric", METRICS)
    def test_against_builds_traced_exactly(self, metric):
        """With the errors of an ordinary triplet, one of them an irregularity
        of any direction."""
        a = tl.analyze(
            triplet(), ERRORS, EVERY, trials=2000, check=20, metric=METRICS[metric]
        )
        assert a.check["relative_difference"] < 0.05
        assert not a.without_cross_terms

    @pytest.mark.parametrize("metric", ["rms", "mtf"])
    def test_with_limits_that_are_reached(self, metric):
        some = [FOCUS, middle(limit=1e-6), Comp(kind="image_tilt", limit=5e-4)]
        a = tl.analyze(
            triplet(), ERRORS, some, trials=2000, check=20, metric=METRICS[metric]
        )
        rows = a.compensators
        assert [r["limit"] for r in rows] == [None, 1e-6, 1e-6, 5e-4, 5e-4]
        assert all(0.05 < r["at_limit"] < 0.95 for r in rows[1:])
        assert all(r["max_abs"] <= r["limit"] for r in rows[1:])
        assert a.check["relative_difference"] < 0.05

    def test_centring_helps_and_costs_nothing_elsewhere(self):
        lens = triplet()
        errors = tl.default_tolerances(lens)
        whole = {"trials": 3000, "whole_field": True, "check": 0}
        focused = tl.analyze(lens, errors, [FOCUS], **whole)
        centred = tl.analyze(lens, errors, [FOCUS, middle()], **whole)
        assert centred.predicted["mean"] < focused.predicted["mean"]
        for before, after in zip(focused.sensitivities, centred.sensitivities):
            assert after["loss"] <= before["loss"] + 1e-6

    def test_monte_carlo_reports_how_far_they_went(self):
        a = tl.analyze(triplet(), ERRORS, EVERY, trials=4000, check=0)
        exact = tl.monte_carlo(triplet(), ERRORS, EVERY, trials=40)
        assert exact["mean"] == pytest.approx(
            a.predicted["mean"], abs=0.15 * exact["std"] + 3 * exact["std"] / 40**0.5
        )
        assert len(exact["added_fields"]) == 6
        for ours, theirs in zip(a.compensators, exact["compensators"]):
            assert ours["compensator"] == theirs["compensator"]
            assert theirs["typical_change"] == pytest.approx(
                ours["typical_change"], rel=0.4
            )
            assert theirs["max_change"] < 1.2 * ours["max_change"]

    def test_inverse_limits_of_a_lens_traced_with_them(self):
        some, budget = [FOCUS, middle(), Comp(kind="image_tilt")], 0.002
        a = tl.analyze(triplet(), ERRORS, some, trials=200, check=0)
        limits = [r["limit"] for r in tl.inverse_limits(a, budget)]
        again = [t.model_copy(update={"limit": v}) for t, v in zip(ERRORS, limits)]
        b = tl.analyze(triplet(), again, some, trials=200, check=0)
        for row in b.sensitivities:
            share = budget / math.sqrt(len(ERRORS))
            assert row["loss"] == pytest.approx(share, rel=0.03)

    def test_an_element_that_is_straightened_may_be_tilted(self):
        """What a compensator undoes is no error, however large."""
        a = tl.analyze(triplet(), ERRORS[2:3], EVERY, trials=200, check=0)
        assert a.sensitivities[0]["loss"] == pytest.approx(0.0, abs=1e-6)
        assert a.sensitivities[0]["compensation_plus"][3] == pytest.approx(
            -ERRORS[2].limit, rel=1e-4
        )

    def test_the_desensitizing_term(self):
        """The root of the mean increase of the mean square at the limits."""
        r = tl.sensitivity_residuals(triplet(), ERRORS[:4], EVERY, rings=6)
        a = tl.analyze(triplet(), ERRORS[:4], EVERY, trials=100, check=0)
        for got, row in zip(r, a.sensitivities):
            mean = (row["plus"] ** 2 + row["minus"] ** 2) / 2 - a.nominal**2
            assert got**2 == pytest.approx(mean, rel=5e-3, abs=3e-6)

    @pytest.mark.parametrize("metric", ["rms", "mtf"])
    def test_the_same_on_any_number_of_processes(self, metric):
        some = [FOCUS, middle(limit=2e-6), *EVERY[2:]]
        results = [
            tl.analyze(
                triplet(),
                ERRORS,
                some,
                trials=300,
                check=4,
                metric=METRICS[metric],
                workers=n,
            ).to_dict()
            for n in (1, 2)
        ]
        assert results[0] == results[1]
        exact = [
            tl.monte_carlo(
                triplet(), ERRORS, some, trials=4, metric=METRICS[metric], workers=n
            )
            for n in (1, 2)
        ]
        assert exact[0] == exact[1]


class TestZoom:
    #: the second group of the zoom lens
    GROUP = Comp(kind="decenter", surface=3, last_surface=4)

    def lens(self) -> LensData:
        return glass_zoom()

    def errors(self) -> list[tl.Tolerance]:
        first, last = tl.elements(self.lens())[0]
        return [tol("DLY", first, 5e-5, last), tol("BTY", first, 1e-3, last)]

    def group(self, **kw) -> tl.Compensator:
        first, last = tl.elements(self.lens())[1]
        return Comp(kind="decenter", surface=first, last_surface=last, **kw)

    def test_set_once_for_all_positions(self):
        """One centring for both positions, the best for their mean square by a
        direct search, while the focus is set at each."""
        focus = Comp(per_position=True)
        some = [focus, self.group()]
        a = tl.analyze(
            self.lens(), self.errors(), some, trials=300, check=8, configurations="all"
        )
        once = [c for c in a.compensators if c["configuration"] is None]
        assert [c["compensator"][:10] for c in once] == ["decenter x", "decenter y"]
        plus = [p.sensitivities[0]["compensation_plus"][1:] for p in a.positions]
        assert plus[0] == plus[1] and abs(plus[0][1]) > 1e-6
        assert a.check["relative_difference"] < 0.05
        builds = runs(self.lens(), self.errors(), some, configurations="all")
        d = np.array([5e-5, 0.0])

        def of_all(y):
            z = y * 1e-4
            return np.concatenate(
                [
                    run.residuals(d, [z[p], *z[-2:]]) / math.sqrt(len(builds.runs))
                    for p, run in enumerate(builds.runs)
                ]
            )

        n = len(builds.runs)

        def slopes(y, h=1e-2):  # over 1 um: far more than rounding, still linear
            steps = h * np.eye(n + 2)
            return np.stack(
                [(of_all(y + e) - of_all(y - e)) / (2 * h) for e in steps], axis=1
            )

        options = {"xtol": 1e-14, "ftol": 1e-15, "gtol": 1e-14}
        best = least_squares(of_all, np.zeros(n + 2), jac=slopes, **options).x
        # nothing is wrong across x
        assert best[-2] * 1e-4 == pytest.approx(0.0, abs=1e-8)
        # the engine stops where a step gains less than 1e-5 waves
        np.testing.assert_allclose(plus[0], best[-2:] * 1e-4, rtol=0, atol=3e-7)
        foci = [p.sensitivities[0]["compensation_plus"][0] for p in a.positions]
        ours = np.linalg.norm(of_all(np.array([*foci, *plus[0]]) / 1e-4))
        assert ours == pytest.approx(np.linalg.norm(of_all(best)), abs=1e-6)

    def test_at_each_position_as_alone(self):
        some = [Comp(per_position=True), self.group(per_position=True)]
        options = {"trials": 200, "check": 0}
        a = tl.analyze(
            self.lens(), self.errors(), some, configurations="all", **options
        )
        for k, p in enumerate(a.positions):
            alone = tl.analyze(
                self.lens(), self.errors(), some, configurations=[k], **options
            )
            assert p.predicted == alone.predicted
            assert p.compensators == alone.compensators


class TestInterfaces:
    def test_over_the_api(self):
        from fastapi.testclient import TestClient

        from api.main import app

        client = TestClient(app)
        body = {
            "lens": triplet().model_dump(mode="json"),
            "tolerances": [t.model_dump() for t in ERRORS[:2]],
            "compensators": [
                {"kind": "back_focus"},
                {"kind": "decenter", "surface": 2, "last_surface": 3, "limit": 1e-6},
            ],
            "trials": 100,
        }
        out = client.post("/api/lens/tolerance", json=body)
        assert out.status_code == 200, out.text
        rows = out.json()["compensators"]
        assert [r["units"] for r in rows] == ["m"] * 3
        assert rows[2]["at_limit"] > 0.3
        assert len(out.json()["added_fields"]) == 6
        listed = client.post("/api/lens/tolerance", json=body | {"whole_field": False})
        assert listed.json()["added_fields"] == []
        exact = client.post(
            "/api/lens/tolerance/monte-carlo", json=body | {"trials": 2}
        )
        assert len(exact.json()["compensators"]) == 3
        body["compensators"][1].pop("last_surface")
        wrong = client.post("/api/lens/tolerance", json=body)
        assert wrong.status_code in (400, 422)
        assert "last_surface" in wrong.text

    def test_the_python_package(self):
        import kestrova

        lens = kestrova.Lens(triplet())
        moves = [{"kind": "decenter", "surface": 2, "last_surface": 3}]
        errors = [t.model_dump() for t in ERRORS[:2]]
        out = lens.tolerance(errors, trials=100, compensators=moves)
        assert [c["kind"] for c in out["compensators"]] == ["decenter"] * 2
        out = lens.monte_carlo(errors, trials=2, compensators=moves)
        assert len(out["compensation"][0]) == 2
