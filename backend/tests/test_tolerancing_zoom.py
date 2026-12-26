"""
Tests for tolerancing several zoom positions in one run (the
``configurations`` of optics.tolerancing), against independent references:

- two ideal lenses whose separation is in error: the focus moves by the square
  of the magnification of the second one, so each position's wavefront, the
  one focus that is best for all of them, and the joint yield (that of the
  worst position, not the product) have a closed form;
- a position toleranced alone gives the same numbers, bit for bit, where the
  focus is set at each position;
- where it is set once, the value of each position is that of the perturbed
  prescriptions, focused together by a general-purpose minimiser.

MTFs of perturbed zoom positions against Optiland:
tests/test_reference_tolerances.py.
"""

import math

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.optimize import minimize_scalar

from optics import python_targets as pt
from optics import tolerancing as tl
from optics.lens_data import (
    LensData,
    LensSurface,
    Pickup,
    PythonTarget,
    Solve,
    Target,
    ZoomRow,
    configured,
    resolve,
)
from optics.materials import C_LINE, D_LINE, F_LINE
from optics.targets import LensState
from optics.tolerance_metric import ToleranceMetric

WL = 587.56e-9
ONCE, EACH = tl.Compensator(), tl.Compensator(per_position=True)


@pytest.fixture(autouse=True)
def data_folder(tmp_path, monkeypatch):
    """An empty data folder, so nothing is approved."""
    monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("KESTROVA_DISABLE_SCRIPTING", raising=False)


# =============================================================================
# Two ideal lenses: closed forms
# =============================================================================

F1, F2 = 0.1, -0.08
GAPS = [0.07, 0.06, 0.05]
#: Magnification of the second lens, and semi-diameters of the stop. (With one
#: stop for all, the cone of light would shrink as the focus error grows, and
#: the wavefront error be the same at every position.)
M = np.array([F2 / (F2 + F1 - d) for d in GAPS])
STOPS = [1.6e-3, 1.8e-3, 2.4e-3]
#: Half the aperture angle at the image.
U = np.array(STOPS) / F1 / M


def ideal_zoom(**kw) -> LensData:
    return LensData(
        surfaces=[
            LensSurface(
                surface_type="paraxial",
                focal_length=F1,
                is_stop=True,
                semi_diameter=STOPS[0],
                thickness=GAPS[0],
            ),
            LensSurface(
                surface_type="paraxial",
                focal_length=F2,
                thickness=0.1,
                solves={"thickness": Solve(kind="marginal_height")},
            ),
        ],
        object_distance=None,
        field_angle=0.0,
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
        configuration_names=["short", "middle", "long"],
        zoom=[
            ZoomRow(surface=0, parameter="thickness", values=GAPS),
            ZoomRow(surface=0, parameter="semi_diameter", values=STOPS),
        ],
        **kw,
    )


def defocus_rms(e):
    """RMS wavefront (waves) of a focus error e at each position."""
    return np.abs(e) * U**2 / 2 / math.sqrt(12) / WL


def best_common_focus(focus, weights=(1, 1, 1)):
    """The one shift of the image that undoes focus errors best."""
    w = np.array(weights) * U**4
    return np.sum(w * focus) / np.sum(w)


GAP_LIMIT = 2e-5
GAP = tl.Tolerance(kind="DLT", surface=0, limit=GAP_LIMIT, distribution="uniform")


class TestIdealZoom:
    def run(self, compensators, call=tl.analyze, **kw):
        kw = {"trials": 20000, "configurations": "all"} | kw
        lens = kw.pop("lens", None) or ideal_zoom()
        return call(lens, [GAP], compensators, **kw)

    def test_no_focus(self):
        """The same error of the gap moves each position's focus by the
        square of its own magnification."""
        a = self.run([])
        assert [p.configuration for p in a.positions] == [0, 1, 2]
        assert [p.name for p in a.positions] == ["short", "middle", "long"]
        expected = defocus_rms(M**2 * GAP_LIMIT)
        assert expected.max() > 1.5 * expected.min()
        for p, e in zip(a.positions, expected):
            (row,) = p.sensitivities
            assert p.nominal == pytest.approx(0, abs=1e-6)
            assert row["plus"] == pytest.approx(e, rel=0.01)
            assert row["minus"] == pytest.approx(e, rel=0.01)

    @pytest.mark.parametrize("weights", [None, [1.0, 0.0, 3.0]])
    def test_focus_set_once(self, weights):
        a = self.run(None, lens=ideal_zoom(configuration_weights=weights))
        focus = M**2 * GAP_LIMIT
        z = best_common_focus(focus, weights or (1, 1, 1))
        expected = defocus_rms(focus - z)
        for p, e in zip(a.positions, expected):
            (row,) = p.sensitivities
            assert row["plus"] == pytest.approx(e, rel=0.02, abs=2e-5)
            # a longer gap brings the image nearer to the second lens
            assert row["compensation_plus"] == [pytest.approx(-z, rel=2e-3)]
            assert row["compensation_minus"] == [pytest.approx(z, rel=2e-3)]
        (c,) = a.compensators
        assert c["compensator"] == "back_focus" and c["configuration"] is None
        assert c["std"] == pytest.approx(z / math.sqrt(3), rel=0.02)

    def test_focus_set_at_each_position(self):
        a = self.run([EACH])
        assert [c["configuration"] for c in a.compensators] == [0, 1, 2]
        for p, c, m in zip(a.positions, a.compensators, M):
            (row,) = p.sensitivities
            assert row["plus"] == pytest.approx(0, abs=1e-6)
            z = [pytest.approx(-(m**2) * GAP_LIMIT, rel=2e-3)]
            assert row["compensation_plus"] == z
            assert c["std"] == pytest.approx(m**2 * GAP_LIMIT / 3**0.5, rel=0.02)

    def test_joint_yield_is_that_of_the_worst_position(self):
        """One error makes the RMS of each position proportional to its size,
        so a build that passes at the worst passes everywhere."""
        slope = defocus_rms(M**2 * GAP_LIMIT)
        limit = 0.6 * slope.min()
        metric = ToleranceMetric(
            kind="wavefront_rms", over_fields="average", maximum=limit
        )
        a = self.run([], metric=metric, check=10)
        expected = limit / slope
        separate = [p.predicted["yield"] for p in a.positions]
        assert separate == pytest.approx(expected, abs=0.012)
        assert a.predicted["yield"] == min(separate)
        assert a.predicted["yield"] > 2 * np.prod(separate)
        # and so do builds traced one by one
        mc = self.run([], tl.monte_carlo, metric=metric, trials=40, seed=3)
        errors = np.random.default_rng(3).uniform(-GAP_LIMIT, GAP_LIMIT, 40)
        passed = np.abs(errors)[:, None] * slope / GAP_LIMIT <= limit
        assert [p["yield"] for p in mc["positions"]] == list(passed.mean(axis=0))
        assert mc["yield"] == passed.all(axis=1).mean()

    def test_overall_is_the_worst_position(self):
        a = self.run([])
        long = a.positions[2]
        assert a.predicted == long.predicted
        assert a.nominal == max(p.nominal for p in a.positions)
        (row,) = a.sensitivities
        assert row == long.sensitivities[0] | {"configuration": 2}
        assert a.rss_increase == long.rss_increase

    def test_inverse_limit(self):
        """The budget holds at the position that suffers most."""
        a = self.run([])
        budget = 0.4 * a.positions[2].sensitivities[0]["loss"]
        (row,) = tl.inverse_limits(a, budget)
        assert row["limit"] == pytest.approx(0.4 * GAP_LIMIT, rel=1e-3)
        assert row["configuration"] == 2
        separate = [tl.inverse_limits(p, budget)[0]["limit"] for p in a.positions]
        assert row["limit"] == pytest.approx(min(separate), rel=1e-9)
        assert separate[0] > 1.2 * separate[2]

    def test_departures_from_the_nominal_value_of_each_position(self):
        """Without a direction the focal lengths themselves cannot be
        compared: what each position is off by can."""
        a = self.run([], metric=ToleranceMetric(kind="efl"), check=5)
        efl = F1 * M
        assert [p.nominal for p in a.positions] == pytest.approx(efl, rel=1e-6)
        assert a.nominal == 0.0 and a.metric.better == "nominal"
        # d efl / d gap = efl * m / f2
        change = np.abs(efl * M / F2) * GAP_LIMIT
        assert a.sensitivities[0]["configuration"] == 2
        assert a.sensitivities[0]["loss"] == pytest.approx(change.max(), rel=1e-2)
        reach = a.predicted["percentiles"]["84.13"]
        assert reach == pytest.approx(0.8413 * change.max(), rel=0.02)
        mc = self.run([], tl.monte_carlo, metric=ToleranceMetric(kind="efl"), trials=9)
        off = [
            np.array(p["values"]) - one.nominal
            for p, one in zip(mc["positions"], a.positions)
        ]
        assert mc["values"] == pytest.approx(np.abs(off).max(axis=0), rel=1e-9)


# =============================================================================
# What an error does at each position
# =============================================================================


def glass_zoom(**changes) -> LensData:
    """An f/8 achromat and a weak negative lens that moves behind it; the
    image follows by a solve."""
    fields = {
        "surfaces": [
            LensSurface(is_stop=True, semi_diameter=0.006, thickness=0.002),
            LensSurface(radius=0.06131, thickness=0.006, material="N-BK7"),
            LensSurface(radius=-0.04385, thickness=0.0025, material="N-SF5"),
            LensSurface(radius=-0.12886, thickness=0.02),
            LensSurface(radius=-0.2, thickness=0.002, material="N-BK7"),
            LensSurface(
                radius=0.2,
                thickness=0.09,
                solves={"thickness": Solve(kind="marginal_height")},
            ),
        ],
        "object_distance": None,
        "field_angle": math.radians(1),
        "wavelengths": [F_LINE, D_LINE, C_LINE],
        "analysis_settings": {"wavelength": D_LINE},
        "configuration_names": ["near", "far"],
        "zoom": [ZoomRow(surface=3, parameter="thickness", values=[0.02, 0.045])],
    }
    return LensData(**(fields | changes))


TOLERANCES = [
    tl.Tolerance(kind="DLF", surface=1, limit=3.0),
    tl.Tolerance(kind="DLT", surface=3, limit=1e-4),
    tl.Tolerance(kind="DLN", surface=4, limit=1e-3),
    tl.Tolerance(kind="TRX", surface=3, limit=4e-4),
    tl.Tolerance(kind="DLY", surface=4, last_surface=5, limit=3e-4),
]
MTF = ToleranceMetric(kind="mtf_tangential", frequency=40.0, field=2)
FAST = {"rings": 4, "trials": 300, "configurations": "all"}


class TestCommonErrors:
    @pytest.mark.parametrize("compensator", [ONCE, EACH])
    def test_an_error_adds_to_the_value_of_each_position(self, compensator):
        """A zoomed space keeps its own length at each position."""
        metric = ToleranceMetric(kind="center_thickness", surface=3)
        a = tl.analyze(
            glass_zoom(), TOLERANCES[:2], [compensator], metric=metric, **FAST
        )
        for p, gap in zip(a.positions, [0.02, 0.045]):
            assert p.nominal == pytest.approx(gap, abs=1e-15)
            other, row = p.sensitivities
            assert other["loss"] == 0
            assert row["plus"] == pytest.approx(gap + 1e-4, abs=1e-15)
            assert row["minus"] == pytest.approx(gap - 1e-4, abs=1e-15)
        assert a.check["relative_difference"] < 1e-9

    def test_one_build_is_the_same_at_every_position(self):
        kw = {"trials": 6, "seed": 5, "rings": 3, "configurations": "all"}
        for t, surface, zero in (
            (TOLERANCES[1], 3, [0.02, 0.045]),
            (tl.Tolerance(kind="DLT", surface=1, limit=1e-4), 1, [0.006, 0.006]),
        ):
            metric = ToleranceMetric(kind="center_thickness", surface=surface)
            mc = tl.monte_carlo(glass_zoom(), [t], metric=metric, **kw)
            near, far = (
                np.array(p["values"]) - z for p, z in zip(mc["positions"], zero)
            )
            assert near == pytest.approx(far, abs=1e-15)
            assert near == pytest.approx(
                tl._draw(t, np.random.default_rng(5), 6), abs=1e-15
            )

    def test_fringes_are_counted_over_the_aperture_of_the_whole_lens(self):
        """The surface is one piece of glass: its radius is off by the same
        amount wherever the lens is zoomed to."""
        lens = glass_zoom(
            zoom=[
                ZoomRow(surface=3, parameter="thickness", values=[0.02, 0.045]),
                ZoomRow(surface=0, parameter="semi_diameter", values=[0.006, 0.003]),
            ]
        )
        semi = resolve(lens).surfaces[1].semi_diameter
        assert resolve(configured(lens, 1)).surfaces[1].semi_diameter < 0.6 * semi
        t = TOLERANCES[0]
        alone = t.model_copy(update={"test_diameter": 2 * semi})
        kw = {"trials": 100, "rings": 4}
        both = tl.analyze(lens, [t], [EACH], configurations="all", **kw)
        for k, p in enumerate(both.positions):
            one = tl.analyze(configured(lens, k), [alone], **kw)
            assert p.sensitivities[0]["plus"] == pytest.approx(
                one.sensitivities[0]["plus"], rel=1e-12
            )
        # a run on one position is of the same glass
        one = tl.analyze(lens, [t], configurations=[1], **kw)
        assert one.sensitivities == both.positions[1].sensitivities

    def test_a_solve_is_that_of_each_position(self):
        """It says where the image is designed to be; in a build it stands
        still there, and only the compensator moves it."""
        lens = glass_zoom()
        image = [resolve(configured(lens, k)).surfaces[-1].thickness for k in (0, 1)]
        assert abs(image[1] - image[0]) > 5e-3
        metric = ToleranceMetric(kind="center_thickness", surface=5)
        thick = tl.Tolerance(kind="DLT", surface=5, limit=1e-4)
        a = tl.analyze(lens, [TOLERANCES[2], thick], [], metric=metric, **FAST)
        for p, designed in zip(a.positions, image):
            index, thickness = p.sensitivities
            assert p.nominal == pytest.approx(designed, rel=1e-12)
            assert index["plus"] == p.nominal
            assert thickness["plus"] == pytest.approx(designed + 1e-4, rel=1e-12)

    def test_a_pickup_is_that_of_each_position(self):
        """The space behind the moving lens makes up for the one before it,
        and has errors of its own."""
        lens = glass_zoom()
        lens.surfaces[5].solves = {}
        lens.surfaces[5].pickups = {
            "thickness": Pickup(source=3, scale=-1.0, offset=0.14)
        }
        metric = ToleranceMetric(kind="center_thickness", surface=5)
        thick = tl.Tolerance(kind="DLT", surface=5, limit=1e-4)
        a = tl.analyze(lens, [TOLERANCES[1], thick], [], metric=metric, **FAST)
        for p, space in zip(a.positions, [0.12, 0.095]):
            source, own = p.sensitivities
            assert p.nominal == pytest.approx(space, rel=1e-12)
            assert source["plus"] == p.nominal  # made without looking at it
            assert own["plus"] == pytest.approx(space + 1e-4, rel=1e-12)


# =============================================================================
# Each position against the lens itself
# =============================================================================


class TestFocusAtEachPosition:
    """Then no position knows of the others."""

    @pytest.mark.parametrize(
        "metric",
        [None, MTF, ToleranceMetric(kind="spot_rms", over_fields="worst")],
        ids=lambda m: getattr(m, "kind", "default"),
    )
    @pytest.mark.parametrize("limit", [None, 2e-5])
    def test_the_same_as_alone(self, metric, limit):
        lens = glass_zoom()
        # so that alone it has the same clear apertures
        tolerances = [
            t.model_copy(update={"test_diameter": 0.02}) if t.kind == "DLF" else t
            for t in TOLERANCES
        ]
        focus = [tl.Compensator(per_position=True, limit=limit)]
        kw = {"trials": 100, "rings": 4, "metric": metric, "check": 3}
        both = tl.analyze(lens, tolerances, focus, configurations="all", **kw)
        alone = [
            tl.analyze(configured(lens, k), tolerances, focus, **kw) for k in (0, 1)
        ]
        names = [{"configuration": k, "name": n} for k, n in enumerate(("near", "far"))]
        for p, one, name in zip(both.positions, alone, names, strict=True):
            assert p.to_dict() == one.to_dict() | name
            assert tl.inverse_limits(p, 0.02) == tl.inverse_limits(one, 0.02)
        kw = {"trials": 3, "rings": 4, "metric": metric}
        both = tl.monte_carlo(lens, tolerances, focus, configurations="all", **kw)
        for k, (p, name) in enumerate(zip(both["positions"], names, strict=True)):
            one = tl.monte_carlo(configured(lens, k), tolerances, focus, **kw)
            assert p == one | name


def focused_once(lens: LensData, errors, weights=(1.0, 1.0)) -> list[LensData]:
    """Both positions with the errors, their images moved together to where
    the weighted mean square of all RMS wavefronts is least."""
    built = [tl.apply(tl.freeze(configured(lens, k)), errors) for k in (0, 1)]

    def at(z):
        out = [b.model_copy(deep=True) for b in built]
        for one in out:
            one.surfaces[-1].thickness += z
        return out

    def merit(z):
        return sum(
            w * LensState(one).value(Target(kind="wavefront_rms", field=k)) ** 2
            for w, one in zip(weights, at(z))
            for k in range(3)
        )

    best = minimize_scalar(
        merit, bounds=(-3e-3, 3e-3), method="bounded", options={"xatol": 1e-8}
    )
    return at(best.x)


def _mean_square(a) -> float:
    """Of the nominal lens's wavefront, over the positions."""
    return float(np.mean([p.nominal**2 for p in a.positions]))


class TestFocusSetOnce:
    TOLERANCES = [
        TOLERANCES[0].model_copy(update={"test_diameter": 0.02}),
        *TOLERANCES[1:],
    ]

    @pytest.mark.parametrize(
        "metric, near",
        [
            (ToleranceMetric(kind="wavefront_rms", field=1), 2e-4),
            (MTF, 2e-3),
            (ToleranceMetric(kind="spot_rms", field=2), 5e-8),
        ],
        ids=lambda m: getattr(m, "kind", ""),
    )
    def test_sensitivities(self, metric, near):
        lens = glass_zoom()
        a = tl.analyze(lens, self.TOLERANCES, metric=metric, check=0, **FAST)
        zero = focused_once(lens, [])
        for p, one in zip(a.positions, zero):
            assert p.nominal == pytest.approx(LensState(one).value(metric), abs=near)
        for k, t in enumerate(self.TOLERANCES):
            for side, sign in (("plus", 1), ("minus", -1)):
                built = focused_once(lens, [(t, sign * t.limit)])
                for p, one in zip(a.positions, built):
                    row = p.sensitivities[k]
                    exact = LensState(one).value(metric)
                    assert row[side] == pytest.approx(exact, abs=near), t.label

    @pytest.mark.parametrize("weights", [None, [5.0, 1.0]])
    def test_a_random_build(self, weights):
        lens = glass_zoom(configuration_weights=weights)
        mc = tl.monte_carlo(
            lens, self.TOLERANCES, trials=1, metric=MTF, seed=2, configurations="all"
        )
        rng = np.random.default_rng(2)
        errors = [(t, float(tl._draw(t, rng, 1)[0])) for t in self.TOLERANCES]
        built = focused_once(lens, errors, weights or (1, 1))
        moved = mc["positions"][0]["compensation"]
        assert mc["positions"][1]["compensation"] == moved
        nominal = [resolve(configured(lens, k)).surfaces[-1].thickness for k in (0, 1)]
        for p, one, before in zip(mc["positions"], built, nominal):
            assert p["values"][0] == pytest.approx(LensState(one).value(MTF), abs=1e-3)
            after = one.surfaces[-1].thickness - before
            assert moved[0][0] == pytest.approx(after, abs=2e-7)

    @pytest.mark.parametrize(
        "metric",
        [
            ToleranceMetric(kind="wavefront_rms", over_fields="average", maximum=0.3),
            MTF.model_copy(update={"minimum": 0.4}),
        ],
        ids=lambda m: m.kind,
    )
    @pytest.mark.parametrize("limit", [None, 3e-5])
    def test_the_estimate_agrees_with_traced_builds(self, metric, limit):
        focus = [tl.Compensator(limit=limit)]
        a = tl.analyze(glass_zoom(), TOLERANCES, focus, metric=metric, **FAST)
        for one in (a, *a.positions):
            assert one.check["builds"] == tl.CHECK_BUILDS and not one.check["failed"]
            assert not one.check["poor"], one.check
        z = [p.compensators for p in a.positions]
        assert z[0] == z[1] and z[0][0]["max_abs"] <= (limit or 1) * (1 + 1e-9)
        # what the estimate is compared with is what monte_carlo gives
        mc = tl.monte_carlo(
            glass_zoom(), TOLERANCES, focus, 3, 4, metric=metric, configurations="all"
        )
        b = tl.analyze(glass_zoom(), TOLERANCES, focus, 3, 4, metric=metric, check=3,
                       configurations="all")  # fmt: skip
        difference = b.predicted["mean"] - mc["mean"]
        assert b.check["mean_difference"] == pytest.approx(difference, abs=1e-12)

    def test_a_focus_that_moves_the_image_past_the_last_surface(self):
        """The image distance, 0.1 mm, is then negative, but still made longer
        by a positive error and by a positive refocus."""
        lens = glass_zoom()
        image = [resolve(configured(lens, k)).surfaces[-1].thickness for k in (0, 1)]
        lens.surfaces[5].solves = {}
        lens.surfaces.append(LensSurface(thickness=1e-4))
        lens = glass_zoom(
            surfaces=lens.surfaces,
            zoom=[
                *lens.zoom,
                ZoomRow(
                    surface=5, parameter="thickness", values=[t + 4e-4 for t in image]
                ),
            ],
        )
        a = tl.analyze(lens, TOLERANCES, metric=MTF, check=4, **FAST)
        assert a.compensators[0]["nominal"] < -2e-4
        assert not a.check["poor"], a.check
        # no more than its place in the prescription has changed
        b = tl.analyze(glass_zoom(), TOLERANCES, metric=MTF, check=0, **FAST)
        for p, q in zip(a.sensitivities, b.sensitivities):
            assert p["compensation_plus"][0] + 5e-4 == pytest.approx(
                q["compensation_plus"][0], abs=1e-6
            )
        assert a.predicted["mean"] == pytest.approx(b.predicted["mean"], abs=2e-3)

    def test_one_set_once_and_one_at_each_position(self):
        """The spacing that zooms may be reset a little, the image not."""
        gap = tl.Compensator(kind="thickness", surface=3, per_position=True, limit=4e-4)
        kw = {"metric": MTF} | FAST
        a = tl.analyze(glass_zoom(), TOLERANCES, [ONCE, gap], check=4, **kw)
        assert [(c["compensator"], c["configuration"]) for c in a.compensators] == [
            ("back_focus", None),
            ("thickness S3", 0),
            ("thickness S3", 1),
        ]
        near, far = (p.compensators for p in a.positions)
        assert near[0] == far[0] and near[1]["mean"] != far[1]["mean"]
        assert max(near[1]["max_abs"], far[1]["max_abs"]) == pytest.approx(4e-4)
        assert not a.check["poor"], a.check
        # one more adjustment only helps
        once = tl.analyze(glass_zoom(), TOLERANCES, [ONCE], check=0, **FAST)
        both = tl.analyze(glass_zoom(), TOLERANCES, [ONCE, gap], check=0, **FAST)
        assert _mean_square(both) < 0.95 * _mean_square(once)

    def test_it_is_never_better_than_a_focus_at_each_position(self):
        once, each = (
            tl.analyze(glass_zoom(), TOLERANCES, [c], **FAST) for c in (ONCE, EACH)
        )
        # the achromat's error of focus is magnified differently
        assert once.predicted["mean"] > 1.05 * each.predicted["mean"]


# =============================================================================
# Which positions
# =============================================================================


class TestPositions:
    def test_a_lens_with_one_position(self):
        lens = configured(glass_zoom(), 0)
        kw = {"trials": 200, "rings": 4}
        a = tl.analyze(lens, TOLERANCES, **kw)
        for positions in ("all", [0]):
            b = tl.analyze(lens, TOLERANCES, configurations=positions, **kw)
            assert b.to_dict() == a.to_dict() and not hasattr(b, "positions")
        kw = {"trials": 2, "rings": 4}
        a = tl.monte_carlo(lens, TOLERANCES, **kw)
        assert a == tl.monte_carlo(lens, TOLERANCES, configurations="all", **kw)

    def test_one_position_of_a_zoom_lens(self):
        lens = glass_zoom()
        t = [t for t in TOLERANCES if t.kind != "DLF"]
        kw = {"trials": 200, "rings": 4, "metric": MTF, "check": 2}
        a = tl.analyze(configured(lens, 1), t, **kw)
        assert tl.analyze(lens, t, configurations=[1], **kw).to_dict() == a.to_dict()

    def test_some_positions(self):
        kw = {"trials": 500, "rings": 4}
        a = tl.analyze(ideal_zoom(), [GAP], [], configurations=[2, 0], **kw)
        assert [p.configuration for p in a.positions] == [0, 2]
        assert a.to_dict()["configurations"] == [0, 2]
        every = tl.analyze(ideal_zoom(), [GAP], [], configurations="all", **kw)
        assert a.positions[1].to_dict() == every.positions[2].to_dict()

    @pytest.mark.parametrize("wrong", [[], [3], [-1], [0, 0]])
    def test_positions_that_do_not_exist(self, wrong):
        for call in (tl.analyze, tl.monte_carlo):
            with pytest.raises(ValueError, match="[Cc]onfiguration"):
                call(ideal_zoom(), [GAP], [], trials=100, configurations=wrong)

    def test_a_metric_of_one_position(self):
        """The others count only for the focus they share with it."""
        metric = MTF.model_copy(update={"configuration": 1, "minimum": 0.4})
        free = metric.model_copy(update={"configuration": None})
        for focus in ([ONCE], [EACH]):
            tied = tl.analyze(glass_zoom(), TOLERANCES, focus, metric=metric, **FAST)
            every = tl.analyze(glass_zoom(), TOLERANCES, focus, metric=free, **FAST)
            (p,), q = tied.positions, every.positions[1]
            assert p.configuration == 1
            assert p.predicted == q.predicted and p.sensitivities == q.sensitivities
            assert tied.predicted == p.predicted and tied.nominal == p.nominal
            assert tl.inverse_limits(tied, 0.02) == [
                r | {"configuration": 1} for r in tl.inverse_limits(q, 0.02)
            ]
            kw = {"trials": 2, "rings": 4, "configurations": "all"}
            mc = tl.monte_carlo(glass_zoom(), TOLERANCES, focus, metric=metric, **kw)
            full = tl.monte_carlo(glass_zoom(), TOLERANCES, focus, metric=free, **kw)
            assert mc["positions"][0]["values"] == full["positions"][1]["values"]
            assert mc["values"] == mc["positions"][0]["values"]

    def test_a_metric_of_a_position_that_is_not_toleranced(self):
        metric = MTF.model_copy(update={"configuration": 1})
        with pytest.raises(ValueError, match="configuration 2 is not toleranced"):
            tl.analyze(glass_zoom(), TOLERANCES, metric=metric, configurations=[0])

    def test_python_code_is_told_the_position(self):
        code = "def target(lens):\n    return 10.0 + lens.configuration\n"
        pt.approve(code)
        lens = glass_zoom(python_targets=[PythonTarget(name="mine", code=code)])
        metric = ToleranceMetric(kind="python", function="mine", minimum=10.5)
        a = tl.analyze(lens, TOLERANCES, metric=metric, **FAST)
        assert [p.nominal for p in a.positions] == [10.0, 11.0]
        assert [p.predicted["yield"] for p in a.positions] == [0.0, 1.0]
        assert a.nominal == 10.0 and a.predicted["yield"] == 0.0


class TestFailures:
    """An outer ray that misses the moving lens at the far position only."""

    CODE = (
        "def target(lens):\n"
        "    if lens.configuration == 1 and lens.get(3, 'thickness') > 45.03e-3:\n"
        "        raise ValueError('too far')\n"
        "    return 1.0\n"
    )

    def test_a_position_without_a_value_fails_the_build(self):
        pt.approve(self.CODE)
        lens = glass_zoom(python_targets=[PythonTarget(name="mine", code=self.CODE)])
        metric = ToleranceMetric(kind="python", function="mine", minimum=0.5)
        gap = tl.Tolerance(kind="DLT", surface=3, limit=1e-4, distribution="uniform")
        n = 30
        kw = {"trials": n, "rings": 3, "metric": metric, "seed": 5}
        out = tl.monte_carlo(lens, [gap], configurations="all", **kw)
        failed = int(np.sum(np.random.default_rng(5).uniform(-1e-4, 1e-4, n) > 3e-5))
        assert 3 < failed < 20
        near, far = out["positions"]
        assert near["failed_trials"] == 0 and near["yield"] == 1.0
        assert far["failed_trials"] == failed == out["failed_trials"]
        assert out["yield"] == far["yield"] == (n - failed) / n
        assert out["failures"] == far["failures"]
        (why,) = out["failures"]
        assert why["builds"] == failed
        assert why["reason"].startswith("far: ") and "too far" in why["reason"]
        with pytest.raises(ValueError, match="far: DLT S3 at 0.0001: .*too far"):
            tl.analyze(lens, [gap], configurations="all", **(kw | {"trials": 100}))

    def test_a_focus_that_one_position_does_not_allow(self):
        """Where no light passes at one position, a lens with one focus for
        all cannot be focused, and has no value at the others either."""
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
            configuration_names=["dark", "bright"],
            zoom=[ZoomRow(surface=0, parameter="semi_diameter", values=[1e-3, 4.9e-3])],
        )
        shift = tl.Tolerance(
            kind="DLY", surface=1, last_surface=2, limit=4e-3, distribution="uniform"
        )
        metric = ToleranceMetric(kind="ray_y", surface=1, pupil_y=1.0, maximum=1.0)
        kw = {"trials": 12, "metric": metric, "configurations": "all", "rings": 3}
        once = tl.monte_carlo(ball, [shift], [ONCE], **kw)
        each = tl.monte_carlo(ball, [shift], [EACH], **kw)
        dark, bright = each["positions"]
        assert dark["failed_trials"] < bright["failed_trials"] < 12
        assert each["failed_trials"] == bright["failed_trials"]
        for p in once["positions"]:
            assert p["failed_trials"] == once["failed_trials"] > 0
            assert p["failures"][0]["reason"].startswith("bright: ")

    def test_the_position_is_named(self):
        too_much = tl.Tolerance(kind="DLR", surface=1, limit=0.0608)
        with pytest.raises(ValueError, match="near: DLR S1 at -0.0608"):
            tl.analyze(glass_zoom(), [too_much], configurations="all")


# =============================================================================
# Processes, the API and the Python package
# =============================================================================


@pytest.mark.parametrize("focus", [ONCE, EACH], ids=["once", "each"])
def test_processes_give_the_same_numbers(focus):
    lens, metric = glass_zoom(), MTF.model_copy(update={"minimum": 0.4})
    kw = {"metric": metric, "rings": 4, "configurations": "all"}
    a, b = (
        tl.analyze(lens, TOLERANCES, [focus], trials=500, check=5, workers=n, **kw)
        for n in (1, 2)
    )
    assert a.to_dict() == b.to_dict()
    x, y = (
        tl.monte_carlo(lens, TOLERANCES, [focus], trials=5, workers=n, **kw)
        for n in (1, 2)
    )
    assert x == y


class TestInterfaces:
    BODY = {"tolerances": [t.model_dump() for t in TOLERANCES[:3]], "rings": 4}

    @pytest.fixture
    def post(self):
        from fastapi.testclient import TestClient

        from api.main import app

        client = TestClient(app)

        def post(path="", **body):
            body = {"lens": glass_zoom().model_dump()} | self.BODY | body
            return client.post(f"/api/lens/tolerance{path}", json=body)

        return post

    def test_all_positions_over_the_api(self, post):
        metric = MTF.model_dump(exclude_none=True) | {"minimum": 0.4}
        kw = {"metric": metric, "configurations": "all"}
        r = post(trials=500, check=2, rss_budget=0.05, **kw)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["configurations"] == [0, 1]
        assert [p["name"] for p in body["positions"]] == ["near", "far"]
        yields = [p["predicted"]["yield"] for p in body["positions"]]
        assert body["predicted"]["yield"] <= min(yields)
        assert body["nominal"] == min(p["nominal"] for p in body["positions"])
        for row in body["sensitivities"] + body["inverse_limits"]:
            assert row["configuration"] in (0, 1)
        r = post("/monte-carlo", trials=2, **kw)
        assert r.status_code == 200, r.text
        assert len(r.json()["positions"]) == 2 and len(r.json()["values"]) == 2

    def test_one_position_over_the_api(self, post):
        for kw in ({"configuration": 1}, {"configurations": [1]}):
            body = post(trials=100, **kw).json()
            assert "positions" not in body
            assert body["nominal"] == pytest.approx(
                tl.analyze(configured(glass_zoom(), 1), TOLERANCES[:1], rings=4).nominal
            )

    def test_what_the_api_refuses(self, post):
        assert post(trials=100, configurations=[2]).status_code == 400
        assert post(trials=100, configurations="some").status_code == 422
        tied = MTF.model_dump() | {"configuration": 0}
        assert post(trials=100, configuration=1, metric=tied).status_code == 400

    def test_the_python_package(self):
        import kestrova as ks

        lens = ks.Lens(glass_zoom())
        kw = {"configurations": "all", "rings": 3}
        out = lens.tolerance(
            self.BODY["tolerances"], 100, compensators=[{"per_position": True}], **kw
        )
        assert [c["configuration"] for c in out["compensators"]] == [0, 1]
        mc = lens.monte_carlo(self.BODY["tolerances"], 2, **kw)
        assert len(mc["positions"]) == 2


def test_a_compensator_is_set_once_unless_told_otherwise():
    assert not tl.Compensator().per_position
    with pytest.raises(ValidationError):
        tl.Compensator(per_position="sometimes")
