"""
Cross terms between tolerances (optics.tolerance_pairs): against interactions
known in closed form, against pairs of errors traced together, and in the
estimate against builds traced exactly.
"""

import math

import numpy as np
import pytest

from optics import tolerance_pairs as tp
from optics import python_targets
from optics import tolerancing as tl
from optics.lens_data import LensData, LensSurface, PythonTarget
from optics.models import FieldPoint
from optics.reference_lenses import SASIAN_TRIPLET
from optics.tolerance_metric import ToleranceMetric
from tests.corpus import all_lenses

WL = 587.5618e-9


def tol(kind, surface, limit, last=None, **kw) -> tl.Tolerance:
    return tl.Tolerance(
        kind=kind, surface=surface, limit=limit, last_surface=last, **kw
    )


def wavefronts(lens, tolerances, compensators=()):
    """(run, its wavefront model with cross terms) about the best focus."""
    builds, _ = tl._begin(
        lens, tolerances, list(compensators), tl.RMS_WAVEFRONT, 6, 0, None
    )
    run, start = builds.runs[0], builds.best_focus()
    model = tl._Wavefronts.traced(run, 1e-5, start)
    run.finish()
    (pairs,) = tp.pair_terms([run], [start], [model.A])
    model.join(pairs, run.probe)
    return run, model


def cross(model, k, j) -> np.ndarray:
    """The residuals that errors k and j at their limits have only together."""
    d = np.zeros((1, len(model.A)))
    d[0, [k, j]] = model.pairs.limits[[k, j]]
    return (model.pairs.amounts(d) @ model.C)[0]


def singlet(**kw) -> LensData:
    """f/4, a biconvex lens behind the stop, on axis and at 3 degrees."""
    return LensData(
        surfaces=[
            LensSurface(is_stop=True, thickness=0.01),
            LensSurface(radius=0.1, thickness=0.006, material="N-BK7"),
            LensSurface(radius=-0.1, thickness=0.0965),
        ],
        entrance_pupil_diameter=0.025,
        object_distance=None,
        fields=[FieldPoint(), FieldPoint(y=math.radians(3.0))],
        field_type="angle",
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
        **kw,
    )


class TestClosedForms:
    def test_a_sphere_decentered_and_tilted_about_its_center(self):
        """A sphere moved aside by h and turned by h / R is the same sphere:
        its coma and all else cancel, which neither error alone shows."""
        R, h = 0.1, 2e-4
        lens = singlet()
        # both ways round: one of the two pairs cancels, the other adds up
        run, model = wavefronts(lens, [tol("DSY", 1, h), tol("TRX", 1, h / R)])
        single = model.A * model.pairs.limits[:, None]
        curved = model.B * model.pairs.limits[:, None] ** 2
        assert np.linalg.norm(single[0]) > 0.03  # waves
        sign = -np.sign(single[0] @ single[1])
        # W = f(y + s R t): the slopes are the same, and what is quadratic is
        # (y + s R t)^2, whose product term is twice either square
        np.testing.assert_allclose(single[1], -sign * single[0], atol=2e-4)
        size = np.linalg.norm(curved[0])
        assert size > 5e-4
        off = cross(model, 0, 1) + sign * 2.0 * curved[0]
        assert np.linalg.norm(off) < 0.01 * size
        # so the build in which they cancel is the nominal lens again, but for
        # the h^2 / 2 R by which the turned center comes nearer
        d = np.array([h, sign * h / R])
        traced = run.residuals(d, [])
        assert np.linalg.norm(traced - model.r0) < 0.2 * size
        assert np.linalg.norm(model.builds(d[None])[0] - traced) < 0.01 * size

    def test_two_gaps_that_add_up(self):
        """An air space in two parts: only their sum counts, and at f/1.7 the
        wavefront is not linear in it."""
        lens = dict(all_lenses())["double-gauss-us2784643"]
        image = lens.surfaces[-1].thickness or tl.freeze(lens).surfaces[-1].thickness
        rows = [s.model_copy() for s in tl.freeze(lens).surfaces]
        rows[-1].thickness = 0.4 * image
        rows.append(LensSurface(thickness=0.6 * image))
        lens = tl.freeze(lens).model_copy(update={"surfaces": rows})
        last = len(rows) - 1
        L = 2e-4
        _, model = wavefronts(lens, [tol("DLT", last - 1, L), tol("DLT", last, L)])
        assert not model.pairs.without
        square = model.B[0] * L**2
        size = np.linalg.norm(square)
        assert size > 1e-3
        np.testing.assert_allclose(model.A[0], model.A[1], rtol=1e-3, atol=1.0)
        assert np.linalg.norm(cross(model, 0, 1) - 2.0 * square) < 0.02 * size

    def test_a_radius_and_its_curvature_in_fringes(self):
        """The same surface's radius named twice: DLF is linear in the sag at
        the edge, DLR in the radius, and both change the one curvature."""
        lens = singlet()
        fringes, dr = 20.0, 4e-4
        _, model = wavefronts(lens, [tol("DLF", 1, fringes), tol("DLR", 1, dr)])
        run, _ = wavefronts(lens, [tol("DLF", 1, fringes), tol("DLR", 1, dr)])
        c = traced_pair(run, np.zeros(0), 0, 1)
        assert np.linalg.norm(cross(model, 0, 1) - c) < 0.01 * np.linalg.norm(c)


def traced_pair(run, z, j, k) -> np.ndarray:
    """The product term of the errors j and k at their limits, from the lenses
    with both."""
    limits = np.array([t.limit for t in run.tolerances])
    out = 0.0
    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        d = np.zeros(len(limits))
        d[j], d[k] = a * limits[j], b * limits[k]
        out = out + a * b * run.residuals(d, z) / 4.0
    return out


def triplet(colours: int = 1) -> LensData:
    """The Geiser triplet, for speed at its middle wavelength alone."""
    lens = SASIAN_TRIPLET.build()
    if colours == 1:
        lens = lens.model_copy(
            update={"wavelengths": lens.wavelengths[1:2], "wavelength_weights": None}
        )
    return lens


def finite_mirrors() -> LensData:
    """A Mangin mirror, a lens and a finite object: light goes through glass
    both ways, and the stop is the mirror."""
    return LensData(
        surfaces=[
            LensSurface(radius=-0.2, thickness=0.004, material="N-BK7"),
            LensSurface(radius=-0.3, thickness=-0.004, material="MIRROR", is_stop=True),
            LensSurface(radius=-0.2, thickness=-0.12),
            LensSurface(radius=-0.15, thickness=-0.003, material="N-SF6"),
            LensSurface(radius=0.4, thickness=-0.03),
        ],
        entrance_pupil_diameter=0.03,
        object_distance=2.0,
        fields=[FieldPoint(), FieldPoint(y=0.02)],
        field_type="object_height",
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )


def aspheric_phone():
    lens = dict(all_lenses())["phone-camera-us7535658"]
    return lens.model_copy(
        update={"wavelengths": lens.wavelengths[1:2], "wavelength_weights": None}
    )


class TestTracedPairs:
    """All pairs of a few errors of every kind."""

    CASES = {
        "triplet": (
            triplet,
            [
                tol("DLF", 0, 4.0),
                tol("DLR", 5, 1e-4),
                tol("DLT", 1, 5e-5),
                tol("DLN", 2, 5e-4),
                tol("DLV", 4, 0.3),
                tol("DSX", 1, 4e-5),
                tol("DSY", 3, 4e-5),
                tol("TRX", 2, 5e-4),
                tol("TRY", 5, 5e-4),
                tol("DLX", 2, 4e-5, last=3),
                tol("DLY", 0, 4e-5, last=1),
                tol("BTX", 2, 5e-4, last=3),
                tol("BTY", 4, 5e-4, last=5),
                # a group with others in it
                tol("BTX", 0, 3e-4, last=3),
                tol("DLY", 0, 3e-5, last=5),
                # irregularities of one direction, and round ones
                tol("DFA", 0, 2.0, orientation=0.3),
                tol("DFA", 5, 2.0, orientation=2.0),
                tol("DFS", 2, 1.0),
                tol("DFS", 4, 1.0),
            ],
        ),
        "mirrors": (
            finite_mirrors,
            [
                # large: a tilt of the mirror moves the image by hundreds of
                # wavelengths, and what is left of that by rounding is 1e-4
                tol("DLF", 1, 16.0),
                tol("DLT", 0, 4e-4),
                tol("DLT", 2, 1.2e-3),
                tol("DLN", 0, 8e-3),
                tol("DLN", 3, 8e-3),
                tol("TRX", 1, 4e-3),
                tol("DSY", 2, 1.2e-3),
                tol("DLY", 3, 1.2e-3, last=4),
                tol("BTX", 3, 1.2e-2, last=4),
                tol("DFA", 1, 8.0, orientation=0.7),
                tol("DFS", 2, 8.0),
            ],
        ),
        "aspheres": (
            aspheric_phone,
            [
                tol("DLF", 1, 1.0),
                tol("DLT", 1, 2e-6),
                tol("DLN", 3, 5e-4),
                tol("DSY", 4, 1e-6),
                tol("TRX", 5, 3e-4),
                tol("DLY", 3, 1e-6, last=4),
                tol("BTX", 5, 3e-4, last=6),
                tol("DFA", 2, 0.5, orientation=1.1),
                tol("DFS", 5, 0.5),
            ],
        ),
    }

    @pytest.mark.parametrize("name", CASES)
    def test_every_pair(self, name):
        make, tolerances = self.CASES[name]
        run, model = wavefronts(make(), tolerances, [tl.Compensator()])
        assert model.pairs.without == []
        K, z = len(tolerances), model.start
        off = np.zeros((K, K))
        size = np.zeros((K, K))
        for j in range(K):
            for k in range(j):
                c = traced_pair(run, z, j, k)
                size[j, k] = np.linalg.norm(c)
                off[j, k] = np.linalg.norm(cross(model, j, k) - c)
        assert size.max() > 1e-3  # waves
        # each to a few percent of itself or a hundredth of the largest
        worst = np.max(off / np.maximum(0.03 * size, 0.01 * size.max()))
        assert worst < 1.0, off / size.max()
        assert np.linalg.norm(off) < 0.02 * np.linalg.norm(size)

    def test_errors_and_the_focus(self):
        """The defocus of a build depends on its errors, and is not linear."""
        make, tolerances = self.CASES["triplet"]
        run, model = wavefronts(make(), tolerances, [tl.Compensator()])
        h, zero = 2e-4, np.zeros(len(tolerances))
        at = [run.residuals(zero, model.start + s * h) for s in (1, 0, -1)]
        bend = (at[0] - 2 * at[1] + at[2]) / h**2
        assert np.linalg.norm(model.H[0, 0] - bend) < 0.02 * np.linalg.norm(bend)
        total, off = 0.0, 0.0
        for k, t in enumerate(tolerances):
            c = 0.0
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                d = zero.copy()
                d[k] = a * t.limit
                c = c + a * b * run.residuals(d, model.start + b * h) / 4.0
            total += np.sum(c**2)
            off += np.sum((model.F[k, 0] * h - c) ** 2)
        assert math.sqrt(off) < 0.02 * math.sqrt(total)


def test_an_error_whose_slope_is_not_the_traced_one_has_no_cross_terms():
    """Off axis no wavefront belongs to the rays behind an ideal lens."""
    lens = LensData(
        surfaces=[
            LensSurface(is_stop=True, thickness=0.02),
            LensSurface(surface_type="paraxial", focal_length=0.05, semi_diameter=0.02,
                        thickness=0.03),
            LensSurface(radius=0.06, thickness=0.004, material="N-BK7"),
            LensSurface(radius=0.0, thickness=0.02),
        ],
        entrance_pupil_diameter=0.012,
        object_distance=None,
        fields=[FieldPoint(), FieldPoint(y=0.3)],
        field_type="angle",
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )  # fmt: skip
    tolerances = [tol("DLY", 1, 1e-4, last=1), tol("DLT", 1, 1e-4), tol("DLF", 2, 5.0)]
    a = tl.analyze(lens, tolerances, trials=200, check=4)
    b = tl.analyze(lens, tolerances, trials=200, check=4, cross_terms=False)
    assert "DLY S1..S1" in a.without_cross_terms or "DLT S1" in a.without_cross_terms
    assert b.without_cross_terms == [t.label for t in tolerances]
    assert a.to_dict()["without_cross_terms"] == a.without_cross_terms
    assert a.check["rms_difference"] <= b.check["rms_difference"] * 1.01


#: Errors that matter together: aligned elements of a triplet.
ALIGNMENT = [
    tol("DLY", 0, 6e-5, last=1),
    tol("DLY", 2, 6e-5, last=3),
    tol("DLX", 2, 6e-5, last=3),
    tol("BTX", 2, 1e-3, last=3),
    tol("TRX", 5, 1e-3),
    tol("DLT", 1, 5e-5),
    tol("DLT", 3, 5e-5),
    tol("DLF", 2, 4.0),
]


class TestEstimate:
    METRICS = [
        None,
        ToleranceMetric(kind="wavefront_rms", field=1),
        ToleranceMetric(kind="spot_rms", over_fields="average"),
        ToleranceMetric(kind="mtf_average", frequency=20.0, over_fields="worst"),
        ToleranceMetric(kind="mtf_tangential", frequency=40.0, field=1, wavelength=0),
    ]

    @pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.kind if m else "rms")
    def test_nearer_to_exact_builds(self, metric):
        """The same builds, estimated with and without cross terms."""
        colours = 3 if metric and metric.kind == "mtf_average" else 1
        lens = triplet(colours)
        off = {}
        for on in (True, False):
            a = tl.analyze(lens, ALIGNMENT, metric=metric, trials=500, check=12,
                           cross_terms=on)  # fmt: skip
            assert not a.check["failed"]
            off[on] = a.check["relative_difference"]
        # what is left of an MTF is how the sheared pupils depend on two errors
        part = 0.5 if metric and metric.kind.startswith("mtf") else 0.25
        assert off[True] < part * off[False], off
        assert off[True] < 0.01

    @pytest.mark.parametrize("limit", [None, 4e-5])
    def test_inverse_limits_of_a_lens_traced_with_them(self, limit):
        lens = triplet()
        focus = [tl.Compensator(limit=limit)]
        a = tl.analyze(lens, ALIGNMENT, focus, trials=100)
        builds, _ = tl._begin(lens, ALIGNMENT, focus, tl.RMS_WAVEFRONT, 6, 0, None)
        run = builds.runs[0]
        base = np.linalg.norm(run.residuals(np.zeros(8), run.refocus(np.zeros(8))))
        budget = 0.02
        for k, row in enumerate(tl.inverse_limits(a, budget)):
            if row["limit"] > ALIGNMENT[k].limit * 2:
                continue  # beyond what was traced
            loss = []
            for sign in (1, -1):
                d = np.zeros(8)
                d[k] = sign * row["limit"]
                loss.append(np.linalg.norm(run.residuals(d, run.refocus(d))) - base)
            assert max(loss) == pytest.approx(budget / math.sqrt(8), rel=0.02)

    def test_a_compensator_keeps_its_limit(self):
        lens = triplet()
        limit = 6e-5
        a = tl.analyze(
            lens, ALIGNMENT, [tl.Compensator(limit=limit)], trials=2000, check=12
        )
        assert a.compensators[0]["max_abs"] == pytest.approx(limit, rel=1e-12)
        assert a.check["relative_difference"] < 0.01

    def test_two_compensators(self):
        lens = triplet()
        both = [tl.Compensator(), tl.Compensator(kind="thickness", surface=1)]
        off = [
            tl.analyze(lens, ALIGNMENT, both, trials=200, check=12,
                       cross_terms=on).check["relative_difference"]  # fmt: skip
            for on in (True, False)
        ]
        assert off[0] < 0.005 and off[0] < 0.1 * off[1]

    @pytest.mark.parametrize(
        "metric", [None, METRICS[3]], ids=["wavefront_rms", "mtf_average"]
    )
    def test_the_same_on_any_number_of_processes(self, metric):
        lens = triplet()
        one, two = (
            tl.analyze(lens, ALIGNMENT, metric=metric, trials=300, check=2, workers=n)
            for n in (1, 2)
        )
        assert one.to_dict() == two.to_dict()

    def test_does_not_depend_on_how_dummies_divide_the_lens(self):
        lens = tl.freeze(triplet())
        rows = [s.model_copy() for s in lens.surfaces]
        rows[1].thickness /= 2
        rows.insert(2, LensSurface(thickness=rows[1].thickness))
        divided = lens.model_copy(update={"surfaces": rows})
        a = tl.analyze(
            lens, [tol("DLF", 0, 4.0), tol("DLY", 2, 6e-5, last=3)], trials=200
        )
        b = tl.analyze(
            divided, [tol("DLF", 0, 4.0), tol("DLY", 3, 6e-5, last=4)], trials=200
        )
        assert a.without_cross_terms == b.without_cross_terms == []
        assert a.predicted["mean"] == pytest.approx(b.predicted["mean"], rel=1e-9)
        assert a.predicted["std"] == pytest.approx(b.predicted["std"], rel=1e-7)


class TestValues:
    """Metrics that are no matter of the wavefront."""

    LIMITS = np.array([1.0, 2.0, 0.5, 3.0, 1.0, 4.0])

    def lacks(self, H):
        self.traced = 0

        def missing(D):
            self.traced += 2 * len(D)
            return np.stack(
                [0.5 * np.einsum("nj,jk,nk->n", D, h, D) for h in H], axis=1
            )

        return missing

    def terms(self, H, spread, floor=0.0):
        D = np.random.default_rng(0).uniform(-1, 1, (8, 6)) * self.LIMITS
        ones = np.ones(len(H))
        return D, tp.value_terms(
            self.lacks(H), self.LIMITS, D, spread * ones, floor * ones
        )

    def test_finds_the_pairs_that_matter(self):
        H = np.zeros((2, 6, 6))
        H[0, 1, 3] = H[0, 3, 1] = 0.7
        H[1, 3, 4] = H[1, 4, 3] = -0.4
        D, (terms, complete) = self.terms(H, spread=1.0)
        assert complete
        expected = H * self.LIMITS[:, None] * self.LIMITS
        np.testing.assert_allclose(terms.forms, expected, atol=1e-12)
        # 8 builds, 4 x 7 to find the errors, and the pairs of three of them
        assert self.traced == 2 * (8 + 28 + 3)

    def test_leaves_what_does_not_matter(self):
        H = np.zeros((1, 6, 6))
        H[0, 1, 3] = H[0, 3, 1] = 0.001
        _, found = self.terms(H, spread=1.0)
        assert found == (None, True) and self.traced == 16
        # a value that no error moves
        H[0, 1, 3] = H[0, 3, 1] = 1e-9
        _, found = self.terms(H, spread=0.0, floor=1e-6)
        assert found == (None, True)

    def test_says_when_products_of_two_do_not_explain_it(self):
        def missing(D):
            return np.sign(D[:, :1] * D[:, 1:2] * D[:, 2:3] * D[:, 3:4])

        D = np.random.default_rng(0).uniform(-1, 1, (8, 6)) * self.LIMITS
        terms, complete = tp.value_terms(
            missing, self.LIMITS, D, np.ones(1), np.zeros(1)
        )
        assert terms is None and not complete

    def test_the_focal_length_of_two_thin_lenses(self):
        """1 / f = 1/f1 + 1/f2 - t / (f1 f2): a stronger lens and a longer
        space act together."""
        r1, r2, t, n = 0.0104, 0.026, 0.02, 1.5168

        def lens():
            glass = "MODEL:1.5168:64.17"
            flat = 1e-7  # thin
            return LensData(
                surfaces=[
                    LensSurface(
                        radius=r1, thickness=flat, material=glass, is_stop=True
                    ),
                    LensSurface(radius=0.0, thickness=t),
                    LensSurface(radius=r2, thickness=flat, material=glass),
                    LensSurface(radius=0.0, thickness=0.005),
                ],
                entrance_pupil_diameter=0.0005,
                object_distance=None,
                wavelengths=[WL],
                analysis_settings={"wavelength": WL},
            )

        def focal(dr, dt):
            f1, f2 = (r1 + dr) / (n - 1), r2 / (n - 1)
            return 1 / (1 / f1 + 1 / f2 - (t + dt) / (f1 * f2))

        metric = ToleranceMetric(kind="efl")
        dr, dt = 1e-3, 5e-3
        both = [tol("DLR", 0, dr), tol("DLT", 1, dt)]
        a = tl.analyze(lens(), both, [], metric=metric, trials=20000, check=20)
        assert a.nominal == pytest.approx(focal(0, 0), rel=1e-3)
        rng = np.random.default_rng(5)
        D = rng.uniform(-1, 1, (200_000, 2)) * (dr, dt)
        exact = focal(D[:, 0], D[:, 1])
        assert a.predicted["mean"] == pytest.approx(exact.mean(), rel=2e-3)
        assert a.predicted["std"] == pytest.approx(exact.std(), rel=0.03)
        assert a.without_cross_terms == []

    def test_a_python_target_of_two_errors_together(self, tmp_path, monkeypatch):
        """Two errors that matter only together: neither alone does anything."""
        monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.delenv("KESTROVA_DISABLE_SCRIPTING", raising=False)
        lens = SASIAN_TRIPLET.build().model_copy(deep=True)
        t1, t3 = (tl.freeze(lens).surfaces[i].thickness for i in (1, 3))
        code = (
            "def target(lens):\n"
            "    a, b = lens.get(1, 'thickness'), lens.get(3, 'thickness')\n"
            f"    return 1e8 * (a - {t1!r}) * (b - {t3!r})\n"
        )
        lens.python_targets = [PythonTarget(name="target", code=code)]
        python_targets.approve(code)
        metric = ToleranceMetric(kind="python", function="target")
        both = [tol("DLT", i, 1e-4) for i in (1, 3)]
        a = tl.analyze(lens, both, [], trials=20000, metric=metric)
        # of two uniform errors the product has a third of the product of limits
        assert a.predicted["std"] == pytest.approx(1 / 3, rel=0.03)
        assert a.check["relative_difference"] < 1e-9 and not a.check["poor"]
        b = tl.analyze(lens, both, [], trials=1000, metric=metric, cross_terms=False)
        assert b.predicted["std"] < 1e-9 and b.check["poor"]
