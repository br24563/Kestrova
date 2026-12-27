"""
Tests for tolerancing any merit target (optics.tolerance_metric and the
``metric`` of optics.tolerancing), against independent references:

- an ideal lens whose only error is the distance to the image has the MTF of
  a defocused circular pupil (Hopkins' integral, one-dimensional), so that
  the share of builds above a limit follows from the distribution alone;
- the value at a tolerance limit is that of the perturbed prescription,
  refocused with a general-purpose minimiser and evaluated as a merit target;
- a target on a surface behind a tilted one is that surface's in the
  prescription, found by its position in the perturbed one;
- first-order changes of a focal length follow from its derivative;
- the estimate agrees with builds traced exactly, and says so where not;
- every lens that cannot be measured counts as a build that fails.

MTFs of perturbed lenses against Optiland: tests/test_reference_tolerances.py.
"""

import math
import multiprocessing
import os

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.optimize import brentq, minimize_scalar

from optics import python_targets as pt
from optics import tolerancing as tl
from optics.lens_data import LensData, LensSurface, PythonTarget, Solve, Target
from optics.materials import C_LINE, D_LINE, F_LINE, refractive_index
from optics.targets import LensState, target_value
from optics.tolerance_metric import RMS_WAVEFRONT, ToleranceMetric
from tests.corpus import all_lenses

WL = 587.56e-9


def doublet() -> LensData:
    """Cemented N-BK7 / N-SF5 achromat, f ~ 100 mm, f/5, +-1 degree."""
    return LensData(
        surfaces=[
            LensSurface(is_stop=True, semi_diameter=0.01, thickness=0.002),
            LensSurface(radius=0.06131, thickness=0.006, material="N-BK7"),
            LensSurface(radius=-0.04385, thickness=0.0025, material="N-SF5"),
            LensSurface(
                radius=-0.12886,
                thickness=0.095,
                solves={"thickness": Solve(kind="marginal_height")},
            ),
        ],
        object_distance=None,
        field_angle=math.radians(1),
        wavelengths=[F_LINE, D_LINE, C_LINE],
        analysis_settings={"wavelength": D_LINE},
    )


TOLERANCES = [
    tl.Tolerance(kind="DLF", surface=1, limit=3.0, test_diameter=0.02),
    tl.Tolerance(kind="DLT", surface=1, limit=1e-4),
    tl.Tolerance(kind="DLN", surface=2, limit=5e-4),
    tl.Tolerance(kind="TRX", surface=3, limit=4e-4),
    tl.Tolerance(kind="BTY", surface=1, last_surface=3, limit=1e-3),
    tl.Tolerance(kind="DLY", surface=1, last_surface=3, limit=1e-4),
]
MTF = ToleranceMetric(kind="mtf_tangential", frequency=50.0, field=2)


def with_python(code: str, approve: bool = True) -> tuple[LensData, ToleranceMetric]:
    lens = doublet()
    lens.python_targets = [PythonTarget(name="mine", code=code)]
    if approve:
        pt.approve(code)
    return lens, ToleranceMetric(kind="python", function="mine")


@pytest.fixture(autouse=True)
def data_folder(tmp_path, monkeypatch):
    """An empty data folder, so nothing is approved."""
    monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("KESTROVA_DISABLE_SCRIPTING", raising=False)


# =============================================================================
# The metric itself
# =============================================================================


class TestMetric:
    @pytest.mark.parametrize(
        "settings, better",
        [
            ({"kind": "mtf_sagittal", "frequency": 30.0}, "larger"),
            ({"kind": "mtf_average", "frequency": 30.0, "maximum": 0.9}, "larger"),
            ({"kind": "spot_rms"}, "smaller"),
            ({"kind": "wavefront_rms", "field": 0}, "smaller"),
            ({"kind": "efl"}, "nominal"),
            ({"kind": "efl", "minimum": 0.09}, "larger"),
            ({"kind": "distortion", "maximum": 0.01}, "smaller"),
            ({"kind": "efl", "minimum": 0.09, "maximum": 0.11}, "nominal"),
        ],
    )
    def test_which_way_is_better(self, settings, better):
        assert ToleranceMetric(**settings).better == better

    @pytest.mark.parametrize(
        "settings, message",
        [
            ({"kind": "mtf_tangential"}, "frequency"),
            ({"kind": "efl", "field": 1}, "not measured at a field"),
            ({"kind": "efl", "over_fields": "average"}, "not measured at a field"),
            (
                {"kind": "spot_rms", "field": 1, "over_fields": "worst"},
                "one field, or",
            ),
            ({"kind": "efl", "minimum": 0.2, "maximum": 0.1}, "exceeds"),
            ({"kind": "distortion", "over_fields": "worst"}, "minimum or a maximum"),
        ],
    )
    def test_settings_that_make_no_sense(self, settings, message):
        with pytest.raises(ValidationError, match=message):
            ToleranceMetric(**settings)

    def test_larger_and_smaller_mirror_each_other(self):
        v = np.random.default_rng(1).normal(0.5, 0.1, 999)
        up = ToleranceMetric(kind="efl", minimum=0.4)
        down = ToleranceMetric(kind="efl", maximum=-0.4)
        assert np.array_equal(up.passes(v), down.passes(-v))
        assert np.allclose(up.loss(v, 0.5), down.loss(-v, -0.5), rtol=1e-12)
        for p in tl.PERCENTILES:
            q = up.percentile(v, p, 0.5)
            assert q == pytest.approx(-down.percentile(-v, p, -0.5), rel=1e-12)
            # p percent of the builds do at least as well
            assert np.mean(v >= q) == pytest.approx(p / 100, abs=2e-3)

    def test_departures_either_way_are_losses_without_a_direction(self):
        m = ToleranceMetric(kind="efl")
        v = np.array([0.8, 1.0, 1.1])
        assert m.loss(v, 1.0) == pytest.approx([0.2, 0.0, 0.1])
        assert m.percentile(v, 100, 1.0) == pytest.approx(0.2)

    def test_a_value_that_is_not_finite_never_passes(self):
        m = ToleranceMetric(kind="efl", minimum=0.0)
        assert m.passes([1.0, math.nan, math.inf, -1.0]).tolist() == [
            True,
            False,
            False,
            False,
        ]

    def test_average_and_worst_field(self):
        v, w = np.array([[0.6, 0.2, 0.4]]), np.array([1.0, 1.0, 2.0])
        mtf = {"kind": "mtf_average", "frequency": 10.0}
        rms = {"kind": "spot_rms"}

        def of(**settings):
            return ToleranceMetric(**settings).combine(v, w)[0]

        assert of(**mtf, over_fields="average") == pytest.approx(0.4)
        assert of(**mtf, over_fields="worst") == 0.2
        assert of(**rms, over_fields="worst") == 0.6
        assert of(**rms, over_fields="average") == pytest.approx(
            math.sqrt((0.36 + 0.04 + 2 * 0.16) / 4)
        )

    def test_what_the_lens_must_have(self):
        lens = doublet()
        with pytest.raises(ValueError, match="surface"):
            tl.analyze(
                lens, TOLERANCES, metric=ToleranceMetric(kind="ray_y", surface=9)
            )
        with pytest.raises(ValueError, match='no Python target "gone"'):
            tl.monte_carlo(
                lens,
                TOLERANCES,
                metric=ToleranceMetric(kind="python", function="gone"),
            )
        with pytest.raises(ValueError, match="configuration"):
            tl.analyze(
                lens, TOLERANCES, metric=ToleranceMetric(kind="efl", configuration=1)
            )


# =============================================================================
# RMS wavefront: what tolerancing measured before there was a choice
# =============================================================================


#: The doublet with its starting tolerances, from the exact best focus of the
#: nominal lens (from a focus of 0, as before, all agree to 1e-5).
FROZEN = {
    "nominal": 0.08191075876262693,
    "mean": 0.08339366746865423,
    "std": 0.003925424579918614,
    "rss": 0.008744611816860984,
}


class TestDefault:
    def test_naming_the_default_changes_nothing(self):
        lens = doublet()
        a = tl.analyze(lens, TOLERANCES, trials=300)
        b = tl.analyze(lens, TOLERANCES, trials=300, metric=RMS_WAVEFRONT)
        assert a.to_dict() == b.to_dict()
        assert a.check is None and a.predicted["yield"] is None
        x = tl.monte_carlo(lens, TOLERANCES, trials=3)
        assert x == tl.monte_carlo(lens, TOLERANCES, trials=3, metric=RMS_WAVEFRONT)

    def test_values_from_before(self):
        """With the starting tolerances."""
        lens = doublet()
        a = tl.analyze(lens, tl.default_tolerances(lens), cross_terms=False)
        # the same start on every machine, or the last digits of these spread
        assert a._start[0] == pytest.approx(-8.2583e-6, rel=1e-14)
        assert a.nominal_rms == pytest.approx(FROZEN["nominal"], rel=1e-9)
        assert a.predicted["mean"] == pytest.approx(FROZEN["mean"], rel=1e-9)
        assert a.predicted["std"] == pytest.approx(FROZEN["std"], rel=1e-9)
        assert a.rss_increase == pytest.approx(FROZEN["rss"], rel=1e-9)

    def test_cross_terms_hardly_change_a_slow_doublet(self):
        lens = doublet()
        a = tl.analyze(lens, tl.default_tolerances(lens))
        assert a.nominal_rms == pytest.approx(FROZEN["nominal"], rel=1e-9)
        assert a.predicted["mean"] == pytest.approx(FROZEN["mean"], rel=1e-5)
        assert a.predicted["std"] == pytest.approx(FROZEN["std"], rel=1e-3)

    def test_the_same_through_the_path_of_the_other_metrics(self):
        """The RMS wavefront of the one field of a lens is the whole RMS."""
        lens = doublet().model_copy(update={"field_angle": 0.0})
        one = ToleranceMetric(kind="wavefront_rms", field=0)
        a = tl.analyze(lens, TOLERANCES, trials=2000)
        b = tl.analyze(lens, TOLERANCES, trials=2000, metric=one, check=0)
        assert b.nominal == pytest.approx(a.nominal, rel=1e-3)
        for x, y in zip(a.sensitivities, b.sensitivities):
            assert y["plus"] == pytest.approx(x["plus"], rel=1e-3)
            assert y["minus"] == pytest.approx(x["minus"], rel=1e-3)
        assert b.predicted["mean"] == pytest.approx(a.predicted["mean"], rel=2e-3)


# =============================================================================
# Closed forms
# =============================================================================


def defocused_mtf(delta: float, na: float, frequency: float) -> float:
    """MTF of a perfect lens in focus error ``delta``: over the overlap of
    two unit circles s apart, the phase of the difference of W20 r^2."""
    s = frequency * WL / na
    w20 = delta * na**2 / 2 / WL
    x, w = np.polynomial.legendre.leggauss(400)
    a = 1 - s / 2
    x, w = a * x, a * w
    chord = 2 * np.sqrt(np.maximum(1 - (np.abs(x) + s / 2) ** 2, 0))
    return abs(float(np.sum(w * chord * np.cos(4 * np.pi * w20 * s * x)))) / np.pi


NA = math.sin(math.atan(0.005 / 0.1))


class TestDefocusedIdealLens:
    """f/10, 50 cycles/mm, the distance to the image toleranced and nothing
    to refocus with."""

    LIMIT = 0.16e-3
    LEAST = 0.55

    def lens(self):
        return LensData(
            surfaces=[
                LensSurface(
                    surface_type="paraxial",
                    focal_length=0.1,
                    is_stop=True,
                    semi_diameter=0.005,
                    thickness=0.1,
                )
            ],
            object_distance=None,
            field_angle=0.0,
            wavelengths=[WL],
            analysis_settings={"wavelength": WL},
        )

    def run(self, call, distribution="uniform", **kw):
        metric = ToleranceMetric(
            kind="mtf_tangential", frequency=50.0, minimum=self.LEAST
        )
        tolerance = tl.Tolerance(
            kind="DLT", surface=0, limit=self.LIMIT, distribution=distribution
        )
        return call(self.lens(), [tolerance], [], metric=metric, **kw)

    def edge(self) -> float:
        """The focus error at which the MTF falls to the limit."""
        return brentq(lambda d: defocused_mtf(d, NA, 50e3) - self.LEAST, 0, self.LIMIT)

    def test_sensitivity(self):
        a = self.run(tl.analyze, trials=100, check=0)
        assert a.nominal == pytest.approx(defocused_mtf(0, NA, 50e3), abs=1e-4)
        (row,) = a.sensitivities
        at_limit = defocused_mtf(self.LIMIT, NA, 50e3)
        assert row["plus"] == pytest.approx(at_limit, abs=1e-3)
        assert row["minus"] == pytest.approx(at_limit, abs=1e-3)
        assert row["loss"] == pytest.approx(a.nominal - at_limit, abs=1e-3)

    @pytest.mark.parametrize("distribution", ["uniform", "gaussian"])
    def test_estimated_yield(self, distribution):
        n = 100_000
        a = self.run(tl.analyze, distribution, trials=n, check=10)
        edge = self.edge() / self.LIMIT
        expected = edge
        if distribution == "gaussian":  # sigma half the limit, cut off there
            expected = math.erf(edge * math.sqrt(2)) / math.erf(math.sqrt(2))
        assert 0.3 < expected < 0.9
        noise = math.sqrt(expected * (1 - expected) / n)
        assert a.predicted["yield"] == pytest.approx(expected, abs=4 * noise + 1e-3)
        assert not a.check["poor"] and a.check["rms_difference"] < 1e-3

    def test_monte_carlo_measures_every_build(self):
        n = 60
        out = self.run(tl.monte_carlo, trials=n, seed=4)
        errors = np.random.default_rng(4).uniform(-self.LIMIT, self.LIMIT, n)
        exact = [defocused_mtf(d, NA, 50e3) for d in errors]
        assert out["values"] == pytest.approx(exact, abs=1e-3)
        passed = np.sum(np.abs(errors) <= self.edge())
        assert out["yield"] == passed / n
        low, high = out["yield_range"]
        assert low < passed / n < high and high - low < 0.27
        assert out["compensation"] == [[]] * n

    def test_inverse_limit(self):
        a = self.run(tl.analyze, trials=100, check=0)
        budget = a.nominal - self.LEAST
        (row,) = tl.inverse_limits(a, budget)
        assert row["limit"] == pytest.approx(self.edge(), rel=2e-3)


def test_focal_length_follows_its_derivative():
    """A radius error of a singlet in air: dF / dc by the thick-lens formula;
    without limits a change either way counts."""
    r1, r2, t = 0.05, -0.08, 0.004
    n = refractive_index("N-BK7", WL) / refractive_index("Air", WL)

    def efl(c1):
        return 1 / ((n - 1) * (c1 - 1 / r2 + (n - 1) * t * c1 / (n * r2)))

    lens = LensData(
        surfaces=[
            LensSurface(
                radius=r1, thickness=t, material="N-BK7", is_stop=True,
                semi_diameter=0.004,
            ),
            LensSurface(radius=r2, thickness=0.06),
        ],
        object_distance=None,
        field_angle=0.0,
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )  # fmt: skip
    tolerance = tl.Tolerance(kind="DLR", surface=0, limit=5e-4, distribution="uniform")
    metric = ToleranceMetric(kind="efl")
    a = tl.analyze(lens, [tolerance], trials=20000, metric=metric)
    assert a.nominal == pytest.approx(efl(1 / r1), rel=1e-6)
    (row,) = a.sensitivities
    plus, minus = efl(1 / (r1 + 5e-4)), efl(1 / (r1 - 5e-4))
    assert row["plus"] == pytest.approx(plus, rel=1e-6)
    assert row["minus"] == pytest.approx(minus, rel=1e-6)
    assert row["loss"] == pytest.approx(
        max(abs(plus - a.nominal), abs(minus - a.nominal)), rel=1e-4
    )
    # a uniform error: 84.13 % are within that part of the limit
    reach = 0.8413 * abs(plus - minus) / 2
    assert a.predicted["percentiles"]["84.13"] == pytest.approx(reach, rel=0.02)
    assert a.check["relative_difference"] < 0.01


# =============================================================================
# Sensitivities and builds against the perturbed lens itself
# =============================================================================


def refocused(lens: LensData, errors) -> LensData:
    """The lens with its errors, its image where the mean square of the
    fields' RMS wavefronts is least by a general-purpose search."""
    built = tl.apply(tl.freeze(lens), errors)

    def at(z):
        moved = built.model_copy(deep=True)
        moved.surfaces[-1].thickness += z
        return moved

    def merit(z):
        state = LensState(at(z))
        return sum(
            f.weight * state.value(Target(kind="wavefront_rms", field=k)) ** 2
            for k, f in enumerate(state.fields)
        )

    best = minimize_scalar(
        merit, bounds=(-1e-3, 1e-3), method="bounded", options={"xatol": 1e-8}
    )
    return at(best.x)


#: One metric of each kind that takes its own way to the value.
METRICS = [
    (MTF, 2e-3),
    (ToleranceMetric(kind="mtf_average", frequency=80.0, over_fields="worst"), 2e-3),
    (ToleranceMetric(kind="mtf_sagittal", frequency=30.0, over_fields="average"), 2e-3),
    (ToleranceMetric(kind="spot_rms", field=1), 2e-8),
    (ToleranceMetric(kind="zernike", term=8, field=0), 2e-3),
    (ToleranceMetric(kind="image_height"), 2e-8),
]


def value_at(metric: ToleranceMetric, lens: LensData) -> float:
    state = LensState(lens)
    fields = metric.fields_of(state)
    values = np.array([state.value(metric.at_field(k)) for k in fields])
    weights = np.array([1.0 if k is None else state.fields[k].weight for k in fields])
    return float(metric.combine(values, weights))


class TestAgainstThePerturbedLens:
    @pytest.fixture(scope="class")
    def lenses(self):
        """The nominal lens and those at each limit, refocused."""
        lens = doublet()
        return [
            refocused(lens, errors)
            for errors in [[]]
            + [[(t, sign * t.limit)] for t in TOLERANCES for sign in (1, -1)]
        ]

    @pytest.mark.parametrize(
        "metric, near", METRICS, ids=lambda m: getattr(m, "kind", "")
    )
    def test_sensitivities(self, lenses, metric, near):
        a = tl.analyze(doublet(), TOLERANCES, trials=100, metric=metric, check=0)
        zero, *ends = [value_at(metric, lens) for lens in lenses]
        assert a.nominal == pytest.approx(zero, abs=near)
        for row, plus, minus in zip(a.sensitivities, ends[::2], ends[1::2]):
            assert row["plus"] == pytest.approx(plus, abs=near), row["tolerance"]
            assert row["minus"] == pytest.approx(minus, abs=near), row["tolerance"]
            assert row["change_plus"] == row["plus"] - a.nominal

    def test_a_random_build(self):
        lens = doublet()
        out = tl.monte_carlo(lens, TOLERANCES, trials=2, metric=MTF, seed=3)
        rng = np.random.default_rng(3)
        draws = np.stack([tl._draw(t, rng, 2) for t in TOLERANCES], axis=1)
        for value, d in zip(out["values"], draws):
            built = refocused(lens, list(zip(TOLERANCES, map(float, d))))
            assert value == pytest.approx(target_value(MTF, built), abs=1e-3)

    def test_a_worse_mtf_is_a_loss(self):
        a = tl.analyze(doublet(), TOLERANCES, trials=2000, metric=MTF, check=0)
        for row in a.sensitivities:
            assert row["loss"] == pytest.approx(
                -min(row["change_plus"], row["change_minus"])
            )
        p = a.predicted["percentiles"]
        assert p["50.0"] > p["84.13"] > p["97.72"]
        curve = a.predicted["cumulative"]["values"]
        assert curve == sorted(curve, reverse=True)
        assert a.predicted_fields[0]["50.0"] == p["50.0"]

    def test_inverse_limits_use_up_the_budget(self):
        a = tl.analyze(doublet(), TOLERANCES, trials=100, metric=MTF, check=0)
        budget = 0.01
        share = budget / math.sqrt(len(TOLERANCES))
        within = [
            t.model_copy(update={"limit": row["limit"]})
            for t, row in zip(TOLERANCES, tl.inverse_limits(a, budget))
            if row["limit"] < 4 * t.limit
        ]
        assert len(within) >= 3
        b = tl.analyze(doublet(), within, trials=100, metric=MTF, check=0)
        for row in b.sensitivities:
            assert row["loss"] == pytest.approx(share, rel=0.1), row["tolerance"]


class TestCompensators:
    def test_they_minimise_the_rms_wavefront_of_the_whole_field(self):
        """Whatever the metric: an MTF at one field is not what they serve."""
        lens = doublet()
        plain = tl.analyze(lens, TOLERANCES, trials=500)
        for metric in (MTF, ToleranceMetric(kind="efl")):
            a = tl.analyze(lens, TOLERANCES, trials=500, metric=metric, check=0)
            (x,), (y,) = a.compensators, plain.compensators
            assert x["compensator"] == y["compensator"]
            for name in ("nominal", "mean", "std", "max_abs"):
                assert x[name] == pytest.approx(y[name], rel=1e-9)
            for x, y in zip(a.sensitivities, plain.sensitivities):
                assert x["compensation_plus"] == pytest.approx(
                    y["compensation_plus"], rel=1e-9
                )
        exact = tl.monte_carlo(lens, TOLERANCES, trials=4)
        other = tl.monte_carlo(lens, TOLERANCES, trials=4, metric=MTF)
        assert np.ravel(other["compensation"]) == pytest.approx(
            np.ravel(exact["compensation"]), abs=2e-7
        )

    def test_a_compensator_at_its_limit(self):
        """The estimate still follows the traced builds when the focus cannot
        go as far as it would."""
        lens = doublet()
        free = tl.analyze(lens, TOLERANCES, trials=500, metric=MTF, check=0)
        reach = abs(free.compensators[0]["nominal"]) + free.compensators[0]["std"]
        held = [tl.Compensator(limit=reach)]
        a = tl.analyze(lens, TOLERANCES, held, trials=200, metric=MTF, check=20)
        assert a.compensators[0]["max_abs"] == pytest.approx(reach, rel=1e-6)
        assert not a.check["poor"]
        assert a.predicted["mean"] < free.predicted["mean"]


# =============================================================================
# Surface numbers
# =============================================================================


class TestSurfaceNumbers:
    """Tilts and decenters insert rows; targets keep the prescription's
    numbers."""

    TILT = tl.Tolerance(kind="TRX", surface=1, limit=2e-3)

    def test_a_ray_behind_a_tilted_surface(self):
        lens = doublet()
        where = {"kind": "ray_y", "field": 0, "pupil_y": 0.8}
        for surface in (1, 2, 3):
            metric = ToleranceMetric(**where, surface=surface)
            a = tl.analyze(lens, [self.TILT], [], trials=100, metric=metric, check=0)
            built = tl.apply(tl.freeze(lens), [(self.TILT, 2e-3)])
            # one row before surface 1 and two behind it
            row = {1: 2, 2: 5, 3: 6}[surface]
            assert built.surfaces[row].radius == pytest.approx(
                lens.surfaces[surface].radius
            )
            expected = target_value(Target(**where, surface=row), built)
            assert a.sensitivities[0]["plus"] == pytest.approx(expected, abs=1e-12)

    def test_a_thickness_behind_a_tilted_surface(self):
        thick = tl.Tolerance(kind="DLT", surface=2, limit=1e-4)
        metric = ToleranceMetric(kind="center_thickness", surface=2, maximum=2.55e-3)
        out = tl.monte_carlo(
            doublet(), [self.TILT, thick], trials=6, metric=metric, seed=2
        )
        rng = np.random.default_rng(2)
        tl._draw(self.TILT, rng, 6)
        assert out["values"] == pytest.approx(2.5e-3 + tl._draw(thick, rng, 6))

    def test_python_code_sees_the_prescription(self):
        lens, metric = with_python(
            "def target(lens):\n"
            "    assert len(lens) == 4\n"
            "    return (lens.get(2, 'thickness')\n"
            "            + lens.value('ray_y', surface=3, field=0, pupil_y=0.8))\n"
        )
        a = tl.analyze(lens, [self.TILT], [], trials=100, metric=metric, check=2)
        built = tl.apply(tl.freeze(lens), [(self.TILT, 2e-3)])
        ray = Target(kind="ray_y", surface=6, field=0, pupil_y=0.8)
        assert a.sensitivities[0]["plus"] == pytest.approx(
            2.5e-3 + target_value(ray, built), abs=1e-12
        )
        assert a.check["failed"] == 0


# =============================================================================
# Python targets, and builds without a value
# =============================================================================


class TestPythonTargets:
    CODE = "def target(lens):\n    return lens.value('efl') * 1000\n"

    @pytest.mark.parametrize("call", [tl.analyze, tl.monte_carlo])
    def test_not_run_without_approval(self, call):
        lens, metric = with_python(self.CODE, approve=False)
        with pytest.raises(pt.TargetNotRun, match='"mine" was not run'):
            call(lens, TOLERANCES, trials=2, metric=metric)

    def test_measures_like_the_built_in_target(self):
        lens, metric = with_python(self.CODE)
        a = tl.monte_carlo(lens, TOLERANCES, trials=3, metric=metric)
        b = tl.monte_carlo(
            lens, TOLERANCES, trials=3, metric=ToleranceMetric(kind="efl")
        )
        assert a["values"] == pytest.approx(np.array(b["values"]) * 1000, rel=1e-12)
        assert a["units"] == "" and b["units"] == "m"

    def test_is_told_the_configuration(self):
        lens, metric = with_python("def target(lens):\n    return lens.configuration\n")
        out = tl.monte_carlo(lens, TOLERANCES, trials=2, metric=metric, configuration=3)
        assert out["values"] == [3.0, 3.0]


class TestFailedBuilds:
    THICK = tl.Tolerance(kind="DLT", surface=1, limit=1e-4, distribution="uniform")

    def test_they_do_not_pass_and_are_counted(self):
        """A target without a value where the glass is too thick."""
        lens, metric = with_python(
            "def target(lens):\n"
            "    if lens.get(1, 'thickness') > 6.03e-3:\n"
            "        raise ValueError('too thick')\n"
            "    return 1.0\n"
        )
        metric = metric.model_copy(update={"minimum": 0.5})
        n = 40
        out = tl.monte_carlo(lens, [self.THICK], [], trials=n, metric=metric, seed=5)
        errors = np.random.default_rng(5).uniform(-1e-4, 1e-4, n)
        failed = int(np.sum(errors > 0.03e-3))
        assert 5 < failed < 25
        assert out["failed_trials"] == failed and out["trials"] == n - failed
        assert out["yield"] == (n - failed) / n
        assert sum(f["builds"] for f in out["failures"]) == failed
        assert "too thick" in out["failures"][0]["reason"]
        assert out["mean"] == 1.0 and out["std"] == 0.0

    def test_a_ray_that_misses(self):
        """The ray at the rim of a ball meets it only while the ball is
        centred well enough."""
        ball = LensData(
            surfaces=[
                LensSurface(is_stop=True, semi_diameter=4.9e-3, thickness=2e-3),
                LensSurface(radius=5e-3, thickness=0.01, material="N-BK7"),
                LensSurface(radius=-5e-3, thickness=2e-3),
            ],
            object_distance=None,
            field_angle=0.0,
            wavelengths=[WL],
            analysis_settings={"wavelength": WL},
        )
        shift = tl.Tolerance(
            kind="DLY", surface=1, last_surface=2, limit=2e-4, distribution="uniform"
        )
        metric = ToleranceMetric(kind="ray_y", surface=1, pupil_y=1.0, minimum=0.0)
        n = 40
        out = tl.monte_carlo(ball, [shift], [], trials=n, metric=metric, seed=1)
        d = np.random.default_rng(1).uniform(-2e-4, 2e-4, n)
        misses = int(np.sum(d < -1e-4))  # 4.9 mm + 0.1 mm is the ball's edge
        assert misses > 3
        assert out["failed_trials"] == misses and out["yield"] == 1 - misses / n
        # the fast analysis says which limit is too large for the lens
        with pytest.raises(ValueError, match="DLY S1..S2 at -0.0002: .*smaller limit"):
            tl.analyze(ball, [shift], [], trials=100, metric=metric)

    def test_no_build_left(self):
        lens, metric = with_python("def target(lens):\n    raise ValueError('never')\n")
        metric = metric.model_copy(update={"maximum": 1.0})
        out = tl.monte_carlo(lens, [self.THICK], [], trials=4, metric=metric)
        assert out["yield"] == 0.0 and out["failed_trials"] == 4
        assert out["percentiles"] == {} and out["values"] == []
        with pytest.raises(ValueError, match="nominal lens: .*never"):
            tl.analyze(lens, [self.THICK], [], trials=100, metric=metric)


# =============================================================================
# How good the estimate is
# =============================================================================


class TestEstimate:
    @pytest.mark.parametrize(
        "metric",
        [
            MTF.model_copy(update={"minimum": 0.6}),
            ToleranceMetric(kind="mtf_average", frequency=50.0, over_fields="worst"),
            ToleranceMetric(kind="spot_rms", over_fields="average"),
        ],
        ids=lambda m: m.kind,
    )
    def test_agrees_with_builds_traced_exactly(self, metric):
        lens = doublet()
        kw = {"metric": metric, "rings": 4}
        a = tl.analyze(lens, TOLERANCES, trials=5000, **kw)
        assert a.check["builds"] == tl.CHECK_BUILDS and a.check["failed"] == 0
        assert not a.check["poor"] and a.check["relative_difference"] < 0.15
        n = 40
        exact = tl.monte_carlo(lens, TOLERANCES, trials=n, seed=9, **kw)
        noise = a.predicted["std"] / math.sqrt(n)
        assert a.predicted["mean"] == pytest.approx(exact["mean"], abs=4 * noise)
        assert a.predicted["std"] == pytest.approx(exact["std"], rel=0.4)
        if metric.has_limits:
            low, high = exact["yield_range"]
            assert low - 0.05 < a.predicted["yield"] < high + 0.05

    def test_says_when_it_is_poor(self):
        """Three errors that matter only together: the estimate has the
        products of two errors, so it sees none of it. (Of two errors it sees
        all: tests/test_tolerance_pairs.py.)"""
        lens, metric = with_python(
            "def target(lens):\n"
            "    a, b = lens.get(1, 'thickness'), lens.get(2, 'thickness')\n"
            "    c = lens.get(0, 'thickness')\n"
            "    return 1e12 * (a - 6e-3) * (b - 2.5e-3) * (c - C0)\n".replace(
                "C0", repr(doublet().surfaces[0].thickness)
            )
        )
        three = [tl.Tolerance(kind="DLT", surface=i, limit=1e-4) for i in (0, 1, 2)]
        a = tl.analyze(lens, three, [], trials=1000, metric=metric)
        assert a.predicted["std"] < 1e-9
        assert a.check["poor"] and a.check["relative_difference"] > 0.9
        # as it was of two without cross terms
        lens, metric = with_python(
            "def target(lens):\n"
            "    a, b = lens.get(1, 'thickness'), lens.get(2, 'thickness')\n"
            "    return 1e8 * (a - 6e-3) * (b - 2.5e-3)\n"
        )
        a = tl.analyze(
            lens, three[1:], [], trials=1000, metric=metric, cross_terms=False
        )
        assert a.predicted["std"] < 1e-9
        assert a.check["poor"] and a.check["relative_difference"] > 0.9

    def test_failed_builds_make_it_poor(self):
        """At each limit alone the target has a value, not for both."""
        lens, metric = with_python(
            "def target(lens):\n"
            "    t = lens.get(1, 'thickness') + lens.get(2, 'thickness')\n"
            "    if t > 8.61e-3:\n"
            "        raise ValueError('too thick')\n"
            "    return t\n"
        )
        both = [
            tl.Tolerance(kind="DLT", surface=i, limit=1e-4, distribution="end_point")
            for i in (1, 2)
        ]
        a = tl.analyze(lens, both, [], trials=1000, metric=metric)
        assert a.check["failed"] > 0 and a.check["poor"]
        assert "too thick" in a.check["failures"][0]["reason"]


def test_a_reduced_pupil_is_the_same_for_the_metric():
    """A field the lens does not pass in full is measured over the part it
    does, and is reported, as with the RMS wavefront."""
    lens = dict(all_lenses())["us7239455-ex1"]
    lens = lens.model_copy(
        update={"wavelengths": lens.wavelengths[1:2], "wavelength_weights": None}
    )
    kw = {"tolerances": [tl.Tolerance(kind="DLT", surface=1, limit=2e-5)]}
    plain = tl.analyze(lens, **kw, trials=100)
    assert 3 in plain.reduced_fields
    metric = ToleranceMetric(kind="wavefront_rms", field=2)
    a = tl.analyze(lens, **kw, trials=100, metric=metric, check=3)
    assert a.reduced_fields == plain.reduced_fields and a.vignetting == plain.vignetting
    assert a.nominal == pytest.approx(plain.nominal_field_rms[2], rel=0.02)
    # an MTF needs the pupil free to its very edge
    metric = ToleranceMetric(kind="mtf_sagittal", frequency=20.0, field=2)
    b = tl.analyze(lens, **kw, trials=100, metric=metric, check=3)
    assert b.reduced_fields == plain.reduced_fields
    assert np.array(b.vignetting) == pytest.approx(np.array(plain.vignetting), abs=0.03)
    assert a.check["failed"] == b.check["failed"] == 0


def _ends_its_process(run, item):
    """Module level, so that worker processes can import it."""
    if item == 5 and multiprocessing.parent_process() is not None:
        os._exit(1)
    return item * item


def test_a_process_that_dies_loses_no_build():
    done = list(tl._for_each(_ends_its_process, None, range(9), 2))
    assert done == [i * i for i in range(9)]


def test_processes_give_the_same_numbers():
    lens = doublet()
    kw = {"metric": MTF.model_copy(update={"minimum": 0.6}), "rings": 4}
    a = tl.analyze(lens, TOLERANCES, trials=500, check=6, workers=1, **kw)
    b = tl.analyze(lens, TOLERANCES, trials=500, check=6, workers=2, **kw)
    assert a.to_dict() == b.to_dict()
    x = tl.monte_carlo(lens, TOLERANCES, trials=6, workers=1, **kw)
    assert x == tl.monte_carlo(lens, TOLERANCES, trials=6, workers=2, **kw)


# =============================================================================
# The API and the Python package
# =============================================================================


class TestInterfaces:
    TOLERANCES = [t.model_dump() for t in TOLERANCES[:3]]
    WORST = {
        "kind": "mtf_average",
        "frequency": 50.0,
        "over_fields": "worst",
        "minimum": 0.6,
    }

    @pytest.fixture
    def post(self):
        from fastapi.testclient import TestClient

        from api.main import app

        client = TestClient(app)

        def post(path, **body):
            body = {
                "lens": doublet().model_dump(),
                "tolerances": self.TOLERANCES,
            } | body
            return client.post(f"/api/lens/tolerance{path}", json=body)

        return post

    def test_a_metric_over_the_api(self, post):
        r = post("", trials=500, rings=4, metric=self.WORST, rss_budget=0.05, check=3)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["better"] == "larger" and body["units"] == ""
        assert body["metric"] == self.WORST
        assert body["fields"] == [0, 1, 2] and len(body["nominal_fields"]) == 3
        assert body["nominal"] == min(body["nominal_fields"])
        assert 0 <= body["predicted"]["yield"] <= 1
        assert body["check"]["builds"] == 3 and len(body["inverse_limits"]) == 3
        assert "nominal_rms" not in body and "rms_plus" not in body["sensitivities"][0]

        r = post("/monte-carlo", trials=4, rings=4, metric=self.WORST)
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["values"]) == 4 and body["failed_trials"] == 0
        low, high = body["yield_range"]
        assert low <= body["yield"] <= high

    def test_the_default_keeps_its_names(self, post):
        body = post("", trials=100, rings=3).json()
        assert body["metric"] == {"kind": "wavefront_rms", "over_fields": "average"}
        assert body["nominal_rms"] == body["nominal"] and body["units"] == "waves"
        row = body["sensitivities"][0]
        assert row["rms_plus"] == row["plus"]
        assert body["predicted"]["cumulative"]["rms"]
        body = post("/monte-carlo", trials=2, rings=3).json()
        assert body["rms"] == body["values"] and body["yield"] is None

    def test_what_the_api_refuses(self, post):
        no_frequency = {"kind": "mtf_average"}
        assert post("", metric=no_frequency).status_code == 422
        assert post("", metric={"kind": "ray_y", "surface": 7}).status_code == 400
        lens, metric = with_python(TestPythonTargets.CODE, approve=False)
        for path in ("", "/monte-carlo"):
            r = post(
                path,
                lens=lens.model_dump(),
                metric=metric.model_dump(),
                trials=100 if not path else 1,
            )
            assert r.status_code == 403 and "approve" in r.json()["detail"]

    def test_the_python_package(self):
        import kestrova as ks

        lens = ks.Lens(doublet())
        out = lens.tolerance(self.TOLERANCES, 500, metric=self.WORST, check=0, rings=4)
        assert out["better"] == "larger" and out["check"] is None
        mc = lens.monte_carlo(
            self.TOLERANCES, 2, metric=self.WORST, compensators=[], rings=4
        )
        assert mc["compensation"] == [[], []] and len(mc["values"]) == 2
        assert "rms" in lens.monte_carlo(self.TOLERANCES, 1, rings=3)
