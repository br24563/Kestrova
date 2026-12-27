"""
Surface irregularity as a tolerance (DFA astigmatic, DFS symmetric): its
definition, the wavefront it gives against closed forms, builds with random
directions, and the estimate against builds traced exactly. Optiland traces the
same shapes in test_reference_tolerances.
"""

import math

import numpy as np
import pytest

from optics import _fasttrace
from optics import raytrace as rt
from optics import tolerancing as tl
from optics.lens_data import LensData, LensSurface, surface_shape, to_system
from optics.materials import refractive_index
from optics.models import FieldPoint
from optics.tolerance_metric import ToleranceMetric
from tests.corpus import all_lenses, build_lens, corpus_entries
from tests.test_tolerance_pairs import tol, triplet

WL = 587.5618e-9
FRINGE = 546.07e-9 / 2  # of sag
#: RMS over the unit circle of the shape of a fringe, whose highest and lowest
#: point are 1 apart, piston and tilt removed.
RMS_OF = {"DFA": 1 / (2 * math.sqrt(6)), "DFS": 2 / (3 * math.sqrt(5))}


def disc(n=60):
    """Points and weights that integrate over the unit circle."""
    x, w = np.polynomial.legendre.leggauss(n)
    r = np.repeat(np.sqrt((x + 1) / 2), 2 * n)
    a = np.tile(np.arange(2 * n) * np.pi / n, n)
    return r * np.cos(a), r * np.sin(a), np.repeat(w / 2, 2 * n) / (2 * n)


def plate(semi=0.01, beam=0.01, focal=2.0) -> LensData:
    """A plane-parallel plate in front of an ideal lens; the stop is its
    first surface."""
    return LensData(
        surfaces=[
            LensSurface(is_stop=True),
            LensSurface(thickness=0.005, material="N-BK7", semi_diameter=semi),
            LensSurface(thickness=0.005, semi_diameter=semi),
            LensSurface(
                surface_type="paraxial",
                # long: what an ideal lens does to a wavefront is right but
                # for the square of the aperture it sees
                focal_length=focal,
                semi_diameter=0.02,
                thickness=focal,
            ),
        ],
        entrance_pupil_diameter=2 * beam,
        object_distance=None,
        fields=[FieldPoint()],
        field_type="angle",
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )


def paraboloid() -> LensData:
    """f/10, on the axis, where it is perfect; the mirror is the stop."""
    return LensData(
        surfaces=[
            LensSurface(
                radius=-2.0,
                conic=-1.0,
                thickness=-1.0,
                material="MIRROR",
                semi_diameter=0.05,
                is_stop=True,
            )
        ],
        entrance_pupil_diameter=0.1,
        object_distance=None,
        fields=[FieldPoint()],
        field_type="angle",
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )


def one_surface(**kw) -> LensData:
    return LensData(surfaces=[LensSurface(is_stop=True, material="N-BK7", **kw)],
                    entrance_pupil_diameter=0.01)  # fmt: skip


class TestDefinition:
    @pytest.mark.parametrize("kind", ["DFA", "DFS"])
    def test_sag(self, kind):
        """N fringes: N half waves between the highest and the lowest point,
        no piston at the vertex, no tilt, and no power by least squares."""
        semi, N = 0.012, 3.0
        t = tl.Tolerance(kind=kind, surface=0, limit=N, test_diameter=2 * semi)
        if kind == "DFA":
            t.orientation = math.radians(25.0)
        lens = one_surface(radius=0.05)
        shapes = [surface_shape(one.surfaces[0]) for one in
                  (lens, tl.apply(lens, [(t, N)]))]  # fmt: skip

        def error(x, y):
            return shapes[1].sag(x, y) - shapes[0].sag(x, y)

        a = np.radians(np.arange(0.0, 360.0, 0.5))
        r = np.linspace(0.0, semi, 401)[:, None]
        z = error(r * np.cos(a), r * np.sin(a))
        assert np.ptp(z) == pytest.approx(N * FRINGE, rel=1e-5)
        assert abs(z[0]).max() < 1e-18
        if kind == "DFA":
            # highest along the orientation, lowest across it
            assert a[np.argmax(z[-1])] % math.pi == pytest.approx(t.orientation)
            assert z[-1].max() == pytest.approx(-z[-1].min())
        else:
            assert np.abs(z[-1]).max() < 1e-15
            assert r[np.argmin(z[:, 0]), 0] == pytest.approx(semi / 2**0.5, abs=1e-4)
        x, y, w = disc()
        z = error(semi * x, semi * y)
        fit = np.stack([np.ones_like(x), x, y, x * x + y * y], axis=1)
        c = np.linalg.lstsq(fit * np.sqrt(w)[:, None], z * np.sqrt(w), rcond=None)[0]
        assert np.abs(c[1:]).max() < 1e-9 * N * FRINGE
        rms = math.sqrt(np.sum(w * (z - np.sum(w * z)) ** 2))
        assert rms == pytest.approx(N * FRINGE * RMS_OF[kind], rel=1e-9)

    def test_counts_over_the_clear_aperture_or_a_given_diameter(self):
        lens = tl.freeze(plate(semi=0.013))
        t = tl.Tolerance(kind="DFS", surface=1, limit=1.0)
        for more, semi in (({}, 0.013), ({"test_diameter": 0.014}, 0.007)):
            one = tl.apply(lens, [(t.model_copy(update=more), 1.0)])
            z = surface_shape(one.surfaces[1]).sag(semi / 2**0.5, 0.0)
            assert z == pytest.approx(-FRINGE)

    def test_has_no_power(self):
        """The first-order properties stay those of the design."""
        lens = tl.freeze(triplet())
        apertures = [0.01] * 6
        built = tl.apply(
            lens,
            [
                (tol("DFA", 1, 1.0, orientation=0.3), 5.0),
                (tol("DFS", 4, 1.0), 5.0),
            ],
            apertures=apertures,
        )
        a, b = (rt.first_order(tl._merit_system(one)) for one in (lens, built))
        assert (a.efl, a.image_z, a.exit_pupil_z) == (b.efl, b.image_z, b.exit_pupil_z)

    def test_errors_of_one_surface_add_up(self):
        lens = one_surface(semi_diameter=0.01)
        some = [
            (tol("DFA", 0, 1.0, orientation=0.4), 0.7),
            (tol("DFA", 0, 1.0, orientation=1.3), -0.2),
            (tol("DFS", 0, 1.0), 0.5),
        ]
        x, y = np.array([0.003, -0.008]), np.array([0.005, 0.001])

        def sag(errors):
            return surface_shape(tl.apply(lens, errors).surfaces[0]).sag(x, y)

        np.testing.assert_allclose(
            sag(some), sum(sag([one]) for one in some), rtol=1e-12
        )

    def test_what_it_applies_to(self):
        with pytest.raises(ValueError, match="no orientation"):
            tl.Tolerance(kind="DFS", surface=0, limit=1.0, orientation=0.0)
        with pytest.raises(ValueError, match="one surface"):
            tl.Tolerance(kind="DFA", surface=0, last_surface=1, limit=1.0)
        with pytest.raises(ValueError, match="needs its orientation"):
            tl.apply(tl.freeze(plate()), [(tol("DFA", 1, 1.0), 1.0)])
        with pytest.raises(ValueError, match="has no figure"):
            tl.apply(tl.freeze(plate()), [(tol("DFS", 3, 1.0), 1.0)])
        with pytest.raises(ValueError, match="test diameter"):
            tl.apply(one_surface(), [(tol("DFS", 0, 1.0), 1.0)])

    def test_a_built_lens_is_not_a_prescription(self):
        """No file has a place for the error: none is written without it."""
        built = tl.apply(tl.freeze(plate()), [(tol("DFS", 1, 1.0), 1.0)])
        for one in (built, built.model_copy(deep=True)):
            with pytest.raises(ValueError, match="cannot be saved"):
                one.model_dump()
            with pytest.raises(ValueError, match="cannot be saved"):
                one.model_dump_json()

    def test_defaults_have_none_unless_asked_for(self):
        lens = triplet()
        plain = tl.default_tolerances(lens)
        assert not {t.kind for t in plain} & set(tl.FIGURE_KINDS)
        more = tl.default_tolerances(
            lens, irregularity=tl.IRREGULARITY, symmetric_irregularity=0.5
        )
        assert [t for t in more if t.kind not in tl.FIGURE_KINDS] == plain
        found = {(t.kind, t.surface, t.limit) for t in more} - {
            (t.kind, t.surface, t.limit) for t in plain
        }
        assert found == {
            (kind, i, v) for kind, v in (("DFA", 1.0), ("DFS", 0.5)) for i in range(6)
        }
        # mirrors too, which have no other default tolerances
        assert [
            t.label for t in tl.default_tolerances(paraboloid(), irregularity=0.25)
        ] == ["DFA S0"]


#: One row of every type of surface with a shape.
TYPES = {
    "standard": {},
    "conic": {"conic": -0.7},
    "flat": {"radius": 0.0},
    "even_asphere": {"aspheric_coefficients": [10.0, 1e4]},
    "odd_asphere": {"odd_coefficients": [0.3]},
    "q_asphere": {"norm_radius": 0.011, "q_coefficients": [1e-5, 2e-6]},
    "toroid": {"radius_x": 0.07},
    "zernike": {"norm_radius": 0.01, "zernike_coefficients": [0, 0, 0, 1e-6, 2e-6]},
    "xy_polynomial": {"norm_radius": 0.01, "xy_coefficients": {"x1y2": 1e-6}},
    "diffractive": {"phase_coefficients": [1e5]},
}


@pytest.mark.parametrize("material", ["N-BK7", "MIRROR"])
@pytest.mark.parametrize("name", TYPES)
def test_every_type_of_surface_is_traced_with_it(name, material):
    """By the compiled and by the NumPy trace, exactly on the surface; and the
    path changes by what Fermat's principle says."""
    if (name, material) == ("diffractive", "MIRROR"):
        pytest.skip("no such surface")
    kind = {"conic": "standard", "flat": "standard"}.get(name, name)
    back = -1.0 if material == "MIRROR" else 1.0
    lens = LensData(
        surfaces=[
            LensSurface(is_stop=True, semi_diameter=0.008, thickness=0.01),
            LensSurface(
                **{"radius": 0.05, **TYPES[name]},
                surface_type=kind,
                material=material,
                semi_diameter=0.012,
                thickness=back * 0.05,
            ),
        ],
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )
    errors = [(tol("DFA", 1, 1.0, orientation=0.5), 1.0), (tol("DFS", 1, 1.0), 0.5)]
    built = tl.apply(lens, errors)
    rng = np.random.default_rng(0)
    p = np.zeros((300, 3))
    p[:, :2] = rng.uniform(-0.005, 0.005, (300, 2))
    p[:, 2] = -0.01
    d = np.ones((300, 3))
    d[:, :2] = rng.uniform(-0.1, 0.1, (300, 2))
    d /= np.linalg.norm(d, axis=1)[:, None]
    nominal, seq = (rt.build_sequence(to_system(one)) for one in (lens, built))
    a = rt.trace_bundle(seq, p, d)
    b = rt._trace_bundle(seq, p, d, True)
    if _fasttrace.AVAILABLE:
        assert _fasttrace.supports(seq)
    assert a.valid.all() and b.valid.all()
    np.testing.assert_allclose(a.opl, b.opl, rtol=0, atol=1e-15)
    np.testing.assert_allclose(a.points, b.points, rtol=0, atol=1e-15)
    k = next(i for i, s in enumerate(seq.surfaces) if s.kind in ("refract", "reflect"))
    s = seq.surfaces[k]
    x, y, z = (a.points[:, k + 1] - s.origin).T
    np.testing.assert_allclose(z, s.shape.sag(x, y), rtol=0, atol=1e-16)
    # to a plane across each ray far behind, its path changes by
    # (n u - n' u') . (0, 0, sag) and by nothing of first order besides
    c = rt.trace_bundle(nominal, p, d)
    q = c.points[:, k + 1]
    u, v = d, c.directions
    sag = rt.FiguredShape.added(built.surfaces[1]._figure, q[:, 0], q[:, 1])
    end = q + 0.05 * v

    def path(traced):
        at = traced.points[:, k + 1]
        way = np.einsum("ij,ij->i", end - at, traced.directions)
        across = np.einsum("ij,ij->i", traced.directions, v)
        return traced.surface_opl[:, k] + s.n_after * (
            way + (1 - across) * 0
        )  # to first order the plane may be that of either ray

    expected = sag * (s.n_before * u[:, 2] - s.n_after * v[:, 2])
    if name != "diffractive":
        off = path(a) - path(c) - expected
        assert np.abs(off).max() < 2e-3 * np.abs(expected).max() + 2e-12


class TestClosedForms:
    """The wavefront error is (n - 1) times the error of the sag, and at a
    mirror twice."""

    @pytest.mark.parametrize("focus", [[], None], ids=["fixed", "refocused"])
    @pytest.mark.parametrize("kind", ["DFA", "DFS"])
    @pytest.mark.parametrize("make", [plate, paraboloid])
    def test_at_the_stop(self, make, kind, focus):
        lens, N = make(), 0.8
        mirror = make is paraboloid
        i = 0 if mirror else 1
        a = tl.analyze(lens, [tol(kind, i, N)], focus, trials=20000, check=40)
        path = 2.0 if mirror else refractive_index("N-BK7", WL) - 1.0
        full = path * N * FRINGE / WL * RMS_OF[kind]
        (row,) = a.sensitivities
        assert a.nominal < 1e-9
        # the slope of the f/10 mirror's surface at its edge is 1/40
        near = {"rel": 1e-3 if mirror else 1e-4}
        assert row["plus"] == pytest.approx(full, **near)
        assert row["minus"] == pytest.approx(full, **near)
        # its size is spread evenly, whatever its direction
        assert a.predicted["mean"] == pytest.approx(full / 2, rel=0.01)
        assert a.predicted["std"] == pytest.approx(full / math.sqrt(12), rel=0.01)
        assert a.check["relative_difference"] < 1e-4
        (limit,) = tl.inverse_limits(a, full / 4)
        assert limit["limit"] == pytest.approx(N / 4, rel=1e-3)

    @pytest.mark.parametrize("kind", ["DFA", "DFS"])
    def test_where_the_beam_covers_a_part(self, kind):
        """A beam of a part b of the aperture sees b^2 of the astigmatism. Of
        the symmetric error it sees b^4 and a defocus, which refocusing takes
        out."""
        b = 0.4
        lens = plate(semi=0.01, beam=b * 0.01)
        (row,) = tl.analyze(lens, [tol(kind, 1, 2.0)], trials=100).sensitivities
        full = (refractive_index("N-BK7", WL) - 1) * 2 * FRINGE / WL * RMS_OF[kind]
        power = 2 if kind == "DFA" else 4
        assert row["plus"] == pytest.approx(full * b**power, rel=1e-4)

    def test_two_surfaces_with_directions_of_their_own(self):
        """Astigmatism adds up as a vector: on the average over independent
        directions the mean squares add."""
        lens = plate()
        T = [tol("DFA", 1, 0.8), tol("DFA", 2, 0.6, distribution="end_point")]
        one = (refractive_index("N-BK7", WL) - 1) * FRINGE / WL * RMS_OF["DFA"]
        expected = one**2 * (0.8**2 / 3 + 0.6**2)
        a = tl.analyze(lens, T, [], trials=100_000)
        found = a.predicted["mean"] ** 2 + a.predicted["std"] ** 2
        assert found == pytest.approx(expected, rel=0.01)
        # and those of a pair along given directions as these say: 45 degrees
        # apart they are the two independent terms of astigmatism
        for angle, factor in ((0.0, 2.0), (45.0, 1.0), (90.0, 0.0)):
            built = tl.apply(
                tl.freeze(lens),
                [
                    (tol("DFA", 1, 1.0, orientation=0.2), 1.0),
                    # the back of the plate has the other sign
                    (tol("DFA", 2, 1.0, orientation=0.2 + math.radians(angle)), -1.0),
                ],
            )
            r = tl.residuals(built, tl._Probe(built, 6))
            assert np.sum(r**2) == pytest.approx(
                one**2 * 2 * factor, rel=1e-3, abs=1e-7
            )

    def test_the_zernike_terms(self):
        """The metric sees the astigmatism along the direction of the error."""
        lens = plate()
        for term, along in ((6, 0.0), (5, 45.0)):
            metric = ToleranceMetric(kind="zernike", term=term, field=0)
            a = tl.analyze(lens, [tol("DFA", 1, 0.8)], [], trials=2000, metric=metric)
            (row,) = a.sensitivities
            full = (refractive_index("N-BK7", WL) - 1) * 0.8 * FRINGE / WL
            full *= RMS_OF["DFA"]
            assert abs(row["change_plus"]) == pytest.approx(full, rel=1e-4)
            assert row["change_minus"] == pytest.approx(-row["change_plus"], rel=1e-4)
            assert math.degrees(row["orientation"]) % 90 == pytest.approx(
                along, abs=0.51
            )
            assert a.check["relative_difference"] < 1e-3


def one_position(lens, tolerances, focus=()):
    builds, _ = tl._begin(
        lens, tolerances, list(focus), tl.RMS_WAVEFRONT, 6, 0, None
    )  # fmt: skip
    return builds.runs[0]


class TestDirections:
    def test_draws(self):
        """The size as asked for, the direction even over all."""
        errors = tl._Errors([tol("DLR", 0, 1e-4), tol("DFA", 1, 2.0), tol("DFS", 1, 1)])
        assert [t.orientation for t in errors.terms] == [None, 0, math.pi / 4, None]
        assert errors.named([2, 0]) == ["DLR S0", "DFA S1"]
        D = errors.draw(np.random.default_rng(3), 200_000)
        size = np.hypot(D[:, 1], D[:, 2])
        assert size.max() <= 2.0 + 1e-12
        assert np.mean(size**2) == pytest.approx(4 / 3, rel=0.01)
        direction = np.arctan2(D[:, 2], D[:, 1])
        counts, _ = np.histogram(direction, 12, (-np.pi, np.pi))
        assert np.ptp(counts) < 0.05 * counts.mean()
        # a run without it draws what it always did
        before = tl._Errors([tol("DLR", 0, 1e-4)]).draw(np.random.default_rng(3), 50)
        rng = np.random.default_rng(3)
        assert np.array_equal(before[:, 0], rng.uniform(-1e-4, 1e-4, 50))

    def test_two_parts_are_the_error_along_any_direction(self):
        lens = tl.freeze(triplet())
        for phi in (0.0, 0.3, 1.2, 2.9):
            t = tol("DFA", 3, 1.0)
            errors = tl._Errors([t])
            parts = list(zip(errors.terms, errors.alone(0, [0.7], phi)[0]))
            whole = [(t.model_copy(update={"orientation": phi}), 0.7)]
            semis = [0.01] * 6
            a, b = (
                tl.apply(lens, e, apertures=semis).surfaces[3]._figure
                for e in (parts, whole)
            )
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-18)

    @pytest.mark.parametrize(
        "metric",
        [
            None,
            ToleranceMetric(kind="mtf_tangential", frequency=30.0, field=1),
            ToleranceMetric(kind="image_height", field=1),
        ],
        ids=lambda m: m.kind if m else "rms",
    )
    def test_the_table_has_the_worst_direction_traced(self, metric):
        lens, t = triplet(), tol("DFA", 4, 2.0)
        a = tl.analyze(lens, [t, tol("DLT", 1, 5e-5)], metric=metric, trials=200)
        row = a.sensitivities[0]
        assert -math.pi / 2 < row["orientation"] <= math.pi / 2
        assert "orientation" not in a.sensitivities[1]
        builds, _ = tl._begin(
            lens, tl._Errors([t]).terms, [tl.Compensator()],
            metric or tl.RMS_WAVEFRONT, 6, 0, None,
        )  # fmt: skip
        builds.runs[0].finish()

        def traced(phi, d=2.0):
            ((value, _, why),) = builds.build(tl._Errors([t]).alone(0, [d], phi)[0])
            assert not why
            return value

        # refocused by one linear step in the table and to the end here
        close = {"rel": 1e-4, "abs": 1e-4 * abs(row["change_plus"])}
        assert row["plus"] == pytest.approx(traced(row["orientation"]), **close)
        assert row["minus"] == pytest.approx(traced(row["orientation"], -2.0), **close)
        rule = a.metric
        around = [
            rule.loss(traced(phi), a.nominal) for phi in np.radians(range(0, 180, 30))
        ]
        assert row["loss"] >= max(around) * (1 - 1e-3)
        assert row["loss"] == rule.loss(row["plus"], a.nominal)
        # one of a given direction is that row
        fixed = t.model_copy(update={"orientation": row["orientation"]})
        b = tl.analyze(lens, [fixed], metric=metric, trials=200).sensitivities[0]
        # to what the numerical derivatives leave in where it is refocused
        assert b["plus"] == pytest.approx(row["plus"], rel=1e-6)
        assert b["orientation"] == row["orientation"]

    def test_inverse_limits_hold_along_every_direction(self):
        lens = triplet()
        T = [tol("DFA", 0, 2.0), tol("DFA", 4, 2.0)]
        a = tl.analyze(lens, T, trials=200)
        budget = 0.02
        run = one_position(lens, tl._Errors(T).terms, [tl.Compensator()])
        zero = np.zeros(4)
        base = np.linalg.norm(run.residuals(zero, run.refocus(zero)))
        for k, row in enumerate(tl.inverse_limits(a, budget)):
            assert not row["extrapolated"]
            loss = []
            for phi in np.radians(np.arange(0, 180, 10)):
                d = tl._Errors(T).alone(k, [row["limit"]], phi)[0]
                loss.append(np.linalg.norm(run.residuals(d, run.refocus(d))) - base)
            assert max(loss) == pytest.approx(budget / math.sqrt(2), rel=0.02)

    def test_the_desensitizing_term_is_the_mean_over_directions(self):
        lens, t = triplet(), tol("DFA", 5, 1.0)  # far from the stop
        (one,) = tl.sensitivity_residuals(lens, [t])
        some = [
            tl.sensitivity_residuals(
                lens, [t.model_copy(update={"orientation": phi})]
            )[0] ** 2
            for phi in np.radians(np.arange(0, 90, 15))
        ]  # fmt: skip
        # directions differ little for a nearly round beam, but by enough to
        # tell their mean from any one of them
        assert np.ptp(some) > 1e-3 * np.mean(some)
        assert one**2 == pytest.approx(np.mean(some), rel=1e-4)


#: Irregularities among other errors.
MIXED = [
    tol("DFA", 0, 1.0),
    tol("DFA", 3, 1.0),
    tol("DFS", 2, 1.0),
    tol("DFA", 5, 2.0),
    tol("DLF", 2, 4.0),
    tol("DLY", 2, 6e-5, last=3),
    tol("BTX", 2, 1e-3, last=3),
    tol("DLT", 1, 5e-5),
]


class TestEstimate:
    @pytest.mark.parametrize(
        "metric",
        [
            None,
            ToleranceMetric(kind="wavefront_rms", field=1),
            ToleranceMetric(kind="spot_rms", over_fields="average"),
            ToleranceMetric(kind="mtf_average", frequency=20.0, over_fields="worst"),
            ToleranceMetric(kind="zernike", term=5, field=1),
            ToleranceMetric(kind="distortion", field=1),
        ],
        ids=lambda m: m.kind if m else "rms",
    )
    def test_against_builds_traced_exactly(self, metric):
        a = tl.analyze(triplet(), MIXED, metric=metric, trials=500, check=12)
        assert a.without_cross_terms == [] and not a.check["failed"]
        assert a.check["relative_difference"] < 0.01

    @pytest.mark.parametrize("name", ["phone-camera-us7535658", "hubble-ota"])
    def test_aspheres_and_mirrors(self, name):
        lens = dict(all_lenses())[name]
        T = tl.default_tolerances(
            lens, fringes=0.5, irregularity=0.3, symmetric_irregularity=0.2
        )
        T = [t for t in T if t.kind in ("DLF", "DFA", "DFS")]
        a = tl.analyze(lens, T, trials=500, check=8)
        assert a.without_cross_terms == [] and not a.check["failed"]
        assert a.check["relative_difference"] < 0.01

    def test_the_mean_of_exact_builds(self):
        """The same 100 builds, estimated and traced."""
        a = tl.analyze(triplet(), MIXED, trials=100)
        exact = tl.monte_carlo(triplet(), MIXED, trials=100)
        assert exact["mean"] == pytest.approx(a.predicted["mean"], rel=1e-4)
        assert exact["std"] == pytest.approx(a.predicted["std"], rel=2e-3)

    @pytest.mark.parametrize(
        "metric",
        [None, ToleranceMetric(kind="mtf_average", frequency=20.0, minimum=0.4)],
        ids=["wavefront_rms", "mtf_average"],
    )
    def test_the_same_on_any_number_of_processes(self, metric):
        lens = triplet()
        one, two = (
            tl.analyze(lens, MIXED, metric=metric, trials=300, check=3, workers=n)
            for n in (1, 2)
        )
        assert one.to_dict() == two.to_dict()
        one, two = (
            tl.monte_carlo(lens, MIXED, trials=4, metric=metric, workers=n)
            for n in (1, 2)
        )
        assert one == two

    def test_named_when_it_has_no_cross_terms(self):
        a = tl.analyze(triplet(), MIXED[:3], trials=100, cross_terms=False)
        assert a.without_cross_terms == ["DFA S0", "DFA S3", "DFS S2"]


def zoom() -> LensData:
    (entry,) = [e for e in corpus_entries() if e["id"] == "us8154801-ex1"]
    return build_lens(entry).model_copy(
        update={"wavelengths": [WL], "wavelength_weights": None}
    )


class TestZoom:
    T = [
        tol("DFA", 0, 1.0),
        tol("DFA", 11, 0.4),
        tol("DFS", 5, 0.5),
        tol("DLT", 4, 1e-5),
    ]

    def test_each_position_as_alone(self):
        """One error for all positions, along one direction, each focused by
        itself: every position is as in a run on it alone."""
        lens = zoom()
        focus = [tl.Compensator(per_position=True)]
        whole = tl.analyze(lens, self.T, focus, trials=200, configurations="all")
        for k, one in enumerate(whole.positions):
            alone = tl.analyze(lens, self.T, focus, trials=200, configurations=[k])
            assert one.predicted == alone.predicted
            assert one.sensitivities == alone.sensitivities
        # the table of the whole has the direction at the worst position
        for k, row in enumerate(whole.sensitivities):
            assert row in [
                p.sensitivities[k] | {"configuration": p.configuration}
                for p in whole.positions
            ]

    def test_one_focus_for_all(self):
        lens = zoom()
        a = tl.analyze(lens, self.T, trials=200, check=6, configurations="all")
        assert a.without_cross_terms == []
        assert a.check["relative_difference"] < 0.02
        # and the table against builds with that error only
        t = self.T[0]
        errors = tl._Errors([t])
        builds, _ = tl._begin(
            lens, errors.terms, [tl.Compensator()], tl.RMS_WAVEFRONT, 6, 0, "all"
        )
        for p, one in enumerate(a.positions):
            row = one.sensitivities[0]
            d = errors.alone(0, [t.limit], row["orientation"])[0]
            assert row["plus"] == pytest.approx(builds.build(d)[p][0], rel=1e-4)
