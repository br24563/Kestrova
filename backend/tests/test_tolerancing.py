"""
Tests for fast tolerancing of a prescription (optics.tolerancing) and for
perturbed glasses (optics.materials), against independent references:

- a perturbed glass has nd and Vd shifted exactly by dn and dVd and the
  base glass's partial dispersion P_g,F;
- DLF of N fringes changes the exact conic sag at the test radius by
  N lambda / 2;
- a plane-parallel plate tilted by th shifts the axial ray by
  t sin th (1 - cos th / sqrt(n^2 - sin^2 th));
- an ideal lens decentered by d moves the image of an object at infinity by
  d; a fold mirror tilted by th deviates the reflected ray by 2 th;
- the fast (model) prediction agrees with an exact Monte Carlo that traces
  and refocuses every trial; the model reproduces the traced wavefront at
  the analysed limits exactly;
- sampled distributions have their stated moments.
"""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from optics import lens_data as ld
from optics import raytrace as rt
from optics import tolerancing as tl
from optics.lens_data import LensData, LensSurface, Solve
from optics.materials import (
    C_LINE,
    D_LINE,
    F_LINE,
    G_LINE,
    abbe_number,
    get_material,
    parse_perturbed_glass,
    perturbed_glass_name,
    refractive_index,
)

WL = 587.56e-9


def doublet():
    """Cemented N-BK7 / N-SF5 achromat, f ~ 100 mm, f/5, +-1 degree."""
    return LensData(
        surfaces=[
            LensSurface(label="STO", is_stop=True, semi_diameter=0.01, thickness=0.002),
            LensSurface(element="D", radius=0.06131, thickness=0.006, material="N-BK7"),
            LensSurface(element="D", radius=-0.04385, thickness=0.0025, material="N-SF5"),
            LensSurface(element="D", radius=-0.12886, thickness=0.095,
                        solves={"thickness": Solve(kind="marginal_height")}),
        ],
        object_distance=None, field_angle=math.radians(1),
        wavelengths=[F_LINE, D_LINE, C_LINE], analysis_settings={"wavelength": D_LINE},
    )


def chief_image(lens):
    s = ld._merit_system(lens)
    b, _, _ = rt.trace_field_rays(s, 0.0, 0.0, np.zeros(1), np.zeros(1))
    assert b.valid[0]
    return b.image[0]


def ideal_then(*rest, f=0.1, gap=0.05):
    return tl.freeze(LensData(
        surfaces=[LensSurface(label="L", surface_type="paraxial", focal_length=f,
                              is_stop=True, semi_diameter=0.005, thickness=gap), *rest],
        object_distance=None, field_angle=0.01, wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    ))


class TestPerturbedGlass:

    @pytest.mark.parametrize("base", ["N-BK7", "N-SF6", "MODEL:1.6:40"])
    def test_exact_nd_vd_and_partial_dispersion(self, base):
        name = perturbed_glass_name(base, 4e-4, -0.7)
        assert parse_perturbed_glass(name) == (base, 4e-4, -0.7)
        assert refractive_index(name, D_LINE) - refractive_index(base, D_LINE) == \
            pytest.approx(4e-4, abs=1e-12)
        assert abbe_number(name) - abbe_number(base) == pytest.approx(-0.7, abs=1e-9)

        def pgf(m):
            return (refractive_index(m, G_LINE) - refractive_index(m, F_LINE)) / (
                refractive_index(m, F_LINE) - refractive_index(m, C_LINE))

        assert pgf(name) == pytest.approx(pgf(base), abs=1e-12)
        rec = get_material(name)
        assert rec.nd == pytest.approx(refractive_index(base, D_LINE) + 4e-4)

    def test_malformed(self):
        assert parse_perturbed_glass("N-BK7") is None
        with pytest.raises(ValueError):
            parse_perturbed_glass("PERTURB:N-BK7:x")
        with pytest.raises(ValueError):
            refractive_index(perturbed_glass_name("N-BK7", 0.0, -100.0))


class TestPerturbations:

    @pytest.mark.parametrize("deg", [2.0, -5.0])
    def test_element_tilt_of_a_plate(self, deg):
        lens = ideal_then(
            LensSurface(label="P1", radius=0, thickness=0.01, material="N-BK7", element="P"),
            LensSurface(label="P2", radius=0, thickness=0.04),
        )
        th = math.radians(deg)
        p = chief_image(tl.apply(lens, [(tl.Tolerance(kind="BTX", surface=1, limit=1), th)]))
        n = refractive_index("N-BK7", WL)
        shift = 0.01 * math.sin(th) * (1 - math.cos(th) / math.sqrt(n * n - math.sin(th) ** 2))
        assert abs(p[1] - chief_image(lens)[1]) == pytest.approx(abs(shift), rel=1e-9)

    def test_combined_tilts_restore_the_axis(self):
        # tilting a plate about x and y and decentering it: after the inverse
        # breaks a ray far behind leaves along the original axis
        lens = ideal_then(
            LensSurface(label="P1", radius=0, thickness=0.01, material="N-BK7", element="P"),
            LensSurface(label="P2", radius=0, thickness=0.04),
        )
        tols = [(tl.Tolerance(kind="BTX", surface=1, limit=1), 0.03),
                (tl.Tolerance(kind="BTY", surface=1, limit=1), -0.02),
                (tl.Tolerance(kind="DLX", surface=1, limit=1), 1e-4),
                (tl.Tolerance(kind="DSY", surface=2, limit=1), 2e-4)]
        moved = tl.apply(lens, tols)
        seq = rt.build_sequence(ld._merit_system(moved))
        np.testing.assert_allclose(seq.image_rotation, np.eye(3), atol=1e-12)
        assert seq.image_origin[0] == pytest.approx(0.0, abs=1e-15)
        assert seq.image_origin[1] == pytest.approx(0.0, abs=1e-15)
        assert sum(s.thickness for s in moved.surfaces) == pytest.approx(
            sum(s.thickness for s in lens.surfaces))

    @pytest.mark.parametrize("d", [1e-4, -3e-4])
    def test_element_decenter_of_an_ideal_lens(self, d):
        lens = ideal_then(LensSurface(label="I", radius=0, thickness=0.0))
        p = chief_image(tl.apply(lens, [(tl.Tolerance(kind="DLY", surface=0, last_surface=0,
                                                      limit=1), d)]))
        assert p[1] - chief_image(lens)[1] == pytest.approx(d, rel=1e-9)

    def test_fold_mirror_tilt_deviates_by_twice_the_angle(self):
        lens = ideal_then(LensSurface(label="M", radius=0, material="MIRROR", thickness=-0.1),
                          f=0.2, gap=0.1)
        th = math.radians(0.5)
        q = chief_image(tl.apply(lens, [(tl.Tolerance(kind="TRX", surface=1, limit=1), th)]))
        assert abs(q[1] - chief_image(lens)[1]) == pytest.approx(0.1 * math.tan(2 * th),
                                                                rel=1e-9)

    @pytest.mark.parametrize("conic", [0.0, -0.6])
    def test_dlf_changes_the_exact_sag_by_n_half_waves(self, conic):
        lens = tl.freeze(doublet())
        lens.surfaces[1].conic = conic
        semi = 0.01
        t = tl.Tolerance(kind="DLF", surface=1, limit=1, test_diameter=2 * semi)
        R0 = lens.surfaces[1].radius
        R = tl.apply(lens, [(t, -2.5)]).surfaces[1].radius

        def sag(R):
            c = 1 / R
            return c * semi**2 / (1 + math.sqrt(1 - (1 + conic) * c * c * semi**2))

        assert sag(R) - sag(R0) == pytest.approx(-2.5 * 546.07e-9 / 2, rel=1e-9)

    def test_scalar_tolerances(self):
        lens = tl.freeze(doublet())
        out = tl.apply(lens, [(tl.Tolerance(kind="DLT", surface=1, limit=1), 1e-4),
                              (tl.Tolerance(kind="DLR", surface=3, limit=1), 2e-3),
                              (tl.Tolerance(kind="DLN", surface=2, limit=1), 3e-4),
                              (tl.Tolerance(kind="DLV", surface=2, limit=1), 0.5),
                              (tl.Tolerance(kind="DLN", surface=2, limit=1), 1e-4)],
                       [(tl.Compensator(), -2e-4)])
        assert out.surfaces[1].thickness == pytest.approx(0.0061)
        assert out.surfaces[3].radius == pytest.approx(-0.12686)
        base, dn, dvd = parse_perturbed_glass(out.surfaces[2].material)
        assert (base, dn, dvd) == ("N-SF5", pytest.approx(4e-4), pytest.approx(0.5))
        assert out.surfaces[3].thickness == pytest.approx(lens.surfaces[3].thickness - 2e-4)

    def test_invalid_tolerances(self):
        lens = tl.freeze(doublet())
        with pytest.raises(ValueError):
            tl.apply(lens, [(tl.Tolerance(kind="DLN", surface=0, limit=1), 1e-4)])
        with pytest.raises(ValueError):
            tl.apply(lens, [(tl.Tolerance(kind="DLR", surface=0, limit=1), 1e-4)])
        with pytest.raises(ValueError):
            tl.apply(lens, [(tl.Tolerance(kind="DLT", surface=9, limit=1), 1e-4)])
        with pytest.raises(ValidationError):
            tl.Tolerance(kind="DLF", surface=1, last_surface=2, limit=1)
        with pytest.raises(ValidationError):
            tl.Tolerance(kind="DLX", surface=2, last_surface=1, limit=1)
        with pytest.raises(ValidationError):
            tl.Compensator(kind="thickness")


@pytest.fixture(scope="module")
def setup():
    """The doublet with 5x the default tolerances, analysed once."""
    lens = doublet()
    tols = [t.model_copy(update={"limit": 5 * t.limit})
            for t in tl.default_tolerances(lens)]
    return lens, tols, tl.analyze(lens, tols, rings=4, trials=20000)


class TestFastAnalysis:

    def test_model_reproduces_the_traced_limits(self, setup):
        lens, tols, a = setup
        nominal = tl.freeze(lens)
        probe = tl._Probe(nominal, 4)
        apertures = [s.semi_diameter for s in ld.resolve(lens).surfaces]
        focus = [(tl.Compensator(), a._start[0])]  # the model is about this one
        for k in (0, 5, len(tols) - 1):
            t = tols[k]
            traced = tl.residuals(tl.apply(nominal, [(t, t.limit)], focus, apertures),
                                  probe)
            model = a._r0 + a._A[k] * t.limit + a._B[k] * t.limit**2
            np.testing.assert_allclose(model, traced, atol=1e-12)

    def test_prediction_agrees_with_exact_monte_carlo(self, setup):
        lens, tols, a = setup
        mc = tl.monte_carlo(lens, tols, trials=40, rings=4, seed=5)
        assert mc["failed_trials"] == 0
        # standard error of a 40-trial mean is std / sqrt(40)
        assert abs(mc["mean"] - a.predicted["mean"]) < 3 * a.predicted["std"] / math.sqrt(40)
        assert mc["std"] == pytest.approx(a.predicted["std"], rel=0.35)

    def test_report_is_consistent(self, setup):
        lens, tols, a = setup
        pct = [a.predicted["percentiles"][str(p)] for p in tl.PERCENTILES]
        assert pct == sorted(pct) and pct[0] >= a.nominal_rms * 0.9
        assert len(a.sensitivities) == len(tols)
        assert a.rss_increase == pytest.approx(math.sqrt(sum(
            max(abs(r["change_plus"]), abs(r["change_minus"])) ** 2 for r in a.sensitivities)))
        assert len(a.nominal_field_rms) == 3 and len(a.predicted_fields) == 3
        # composite = sqrt(mean of field mean squares) with equal weights
        assert a.nominal_rms == pytest.approx(
            math.sqrt(np.mean(np.square(a.nominal_field_rms))))
        assert a.compensators[0]["max_abs"] > 0

    def test_inverse_limits_meet_the_budget(self, setup):
        """Recomputed from the model's arrays, which without cross terms are
        all of it (with them: tests/test_tolerance_pairs.py, on traced builds)."""
        lens, tols, _ = setup
        a = tl.analyze(lens, tols, rings=4, trials=100, cross_terms=False)
        budget = 0.02
        share = budget / math.sqrt(len(tols))
        for k, row in enumerate(tl.inverse_limits(a, budget)[:4]):
            d = row["limit"]
            about = (a._G, a._limits, a._start)
            base = np.linalg.norm(tl._compensate(a._r0[None], *about)[0])

            def change(x):
                r = a._r0 + a._A[k] * x + a._B[k] * x * x
                return np.linalg.norm(tl._compensate(r[None], *about)[0]) - base

            assert max(change(d), change(-d)) == pytest.approx(share, rel=1e-6)

    def test_refocus_is_reported_relative_to_the_nominal_best_focus(self, setup):
        lens, tols, a = setup
        c = a.compensators[0]
        G = a._G[:, 0]
        # unconstrained least-squares refocus of the nominal wavefront, which
        # starts at the exact best focus
        assert c["nominal"] == pytest.approx(a._start[0] - (a._r0 @ G) / (G @ G), rel=1e-9)
        assert c["nominal"] == pytest.approx(a._start[0], abs=1e-9)
        assert c["max_change"] <= c["max_abs"] + abs(c["nominal"]) + 1e-15
        assert c["std"] <= c["max_change"]

    def test_compensator_limit_is_respected(self):
        lens = doublet()
        tols = [tl.Tolerance(kind="DLT", surface=1, limit=5e-4)]
        a = tl.analyze(lens, tols, [tl.Compensator(limit=1e-5)], rings=3, trials=500)
        assert a.compensators[0]["max_abs"] <= 1e-5 + 1e-15


class TestLargeRefocus:
    """Where the image plane was put must not matter when it is refocused."""

    @pytest.mark.parametrize("off", [2e-3, -12e-3])
    def test_the_estimate_does_not_depend_on_the_image_plane(self, off):
        lens = tl.freeze(doublet())
        tols = tl.default_tolerances(lens)
        moved = lens.model_copy(deep=True)
        moved.surfaces[-1].thickness += off
        a, b = (tl.analyze(x, tols, rings=3, trials=500) for x in (lens, moved))
        assert b.nominal == pytest.approx(a.nominal, rel=1e-6)
        assert b.predicted["mean"] == pytest.approx(a.predicted["mean"], rel=1e-5)
        assert b.predicted["std"] == pytest.approx(a.predicted["std"], rel=1e-3)
        shift = b.compensators[0]["nominal"] - a.compensators[0]["nominal"]
        assert shift == pytest.approx(-off, abs=2e-8)
        x, y = (tl.sensitivity_residuals(v, tols, rings=3) for v in (lens, moved))
        np.testing.assert_allclose(y, x, atol=1e-4 * x.max())

    def test_a_free_compensator_has_no_hidden_limit(self):
        """An ideal lens 15 mm out of focus: every exact build moves the
        image to the focus, less the error of the distance to it."""
        lens = LensData(
            surfaces=[LensSurface(surface_type="paraxial", focal_length=0.1, is_stop=True,
                                  semi_diameter=0.005, thickness=0.085)],
            object_distance=None, field_angle=0.0, wavelengths=[WL],
            analysis_settings={"wavelength": WL},
        )
        t = tl.Tolerance(kind="DLT", surface=0, limit=1e-3)
        mc = tl.monte_carlo(lens, [t], trials=5, rings=3)
        errors = np.random.default_rng(0).uniform(-1e-3, 1e-3, 5)
        np.testing.assert_allclose(np.ravel(mc["compensation"]), 0.015 - errors, atol=1e-7)
        assert max(mc["values"]) < 1e-4


class TestDistributionsAndDefaults:

    @pytest.mark.parametrize("dist,std", [("uniform", 1 / math.sqrt(3)),
                                          ("end_point", 1.0), ("gaussian", 0.4403)])
    def test_moments(self, dist, std):
        # Gaussian sigma = L/2 truncated at L = 2 sigma: std = 0.8806 sigma
        t = tl.Tolerance(kind="DLT", surface=0, limit=1.0, distribution=dist)
        x = tl._draw(t, np.random.default_rng(1), 60000)
        assert np.max(np.abs(x)) <= 1.0
        assert x.std() == pytest.approx(std, rel=0.02)

    def test_elements_and_default_set(self):
        lens = doublet()
        assert tl.elements(lens) == [(1, 3)]
        kinds = [t.kind for t in tl.default_tolerances(lens)]
        assert kinds.count("DLF") == 3 and kinds.count("DLT") == 2
        assert {"DLX", "DLY", "BTX", "BTY"} <= set(kinds)


class TestApi:

    def test_endpoints(self):
        from fastapi.testclient import TestClient

        from api.main import app

        client = TestClient(app)
        lens = doublet().model_dump()
        d = client.post("/api/lens/tolerance/defaults", json={"lens": lens})
        assert d.status_code == 200 and len(d.json()["tolerances"]) == 17
        figure = {"irregularity": 1.0, "symmetric_irregularity": 0.5}
        more = client.post("/api/lens/tolerance/defaults",
                           json={"lens": lens, **figure}).json()["tolerances"]
        added = [(t["kind"], t["surface"], t["limit"]) for t in more
                 if t["kind"] in ("DFA", "DFS")]
        assert len(more) == 17 + len(added) and sorted(added) == [
            (kind, i, v) for kind, v in (("DFA", 1.0), ("DFS", 0.5)) for i in (1, 2, 3)]
        assert client.post("/api/lens/tolerance/defaults",
                           json={"lens": lens, "irregularity": 0}).status_code == 422
        r = client.post("/api/lens/tolerance", json={
            "lens": lens, "trials": 200, "rings": 3, "rss_budget": 0.01,
            "tolerances": [{"kind": "DFA", "surface": 1, "limit": 1.0},
                           {"kind": "DFA", "surface": 1, "limit": 1.0,
                            "orientation": math.radians(30)},
                           {"kind": "DFS", "surface": 3, "limit": 1.0}]})
        assert r.status_code == 200
        rows = r.json()["sensitivities"]
        assert [row["tolerance"] for row in rows] == ["DFA S1", "DFA S1 (30 deg)", "DFS S3"]
        assert ["orientation" in row for row in rows] == [True, True, False]
        assert rows[1]["orientation"] == pytest.approx(math.radians(30))
        mc = client.post("/api/lens/tolerance/monte-carlo", json={
            "lens": lens, "trials": 3, "rings": 3,
            "tolerances": [{"kind": "DFA", "surface": 1, "limit": 1.0}]})
        assert mc.status_code == 200 and mc.json()["trials"] == 3
        tols = [{"kind": "DLT", "surface": 1, "limit": 1e-4},
                {"kind": "BTX", "surface": 1, "last_surface": 3, "limit": 3e-4}]
        r = client.post("/api/lens/tolerance", json={"lens": lens, "tolerances": tols,
                                                     "trials": 500, "rings": 3,
                                                     "rss_budget": 0.01})
        assert r.status_code == 200
        body = r.json()
        assert body["units"] == "waves" and len(body["sensitivities"]) == 2
        assert len(body["inverse_limits"]) == 2
        mc = client.post("/api/lens/tolerance/monte-carlo",
                         json={"lens": lens, "tolerances": tols, "trials": 3, "rings": 3})
        assert mc.status_code == 200 and mc.json()["trials"] == 3
        bad = client.post("/api/lens/tolerance", json={
            "lens": lens, "tolerances": [{"kind": "DLN", "surface": 0, "limit": 1e-4}]})
        assert bad.status_code == 400
