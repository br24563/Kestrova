"""
Tests for the diffraction MTF by FFT and by Hopkins direct integration,
through focus and across field (optics.mtf_analysis), against independent
references:

- an aberration-free circular pupil (a parabolic mirror on axis) has
  MTF = (2/pi)(acos x - x sqrt(1 - x^2)), x = nu / nu_c, nu_c = 2 NA'/lambda;
- pure defocus W = W020 rho^2: the overlap integral reduces to
  OTF(d) = (1/pi) integral 2 h(u) cos(4 pi W020 d u) du over the overlap,
  h(u) = sqrt(1 - (|u| + d/2)^2), d the shift in pupil radii, integrated
  here with scipy (W020 measured from the traced wavefront by least squares);
- FFT and Hopkins are independent numerical methods and must agree;
- through focus, a parabola's MTF peaks at its paraxial focus with the
  diffraction-limited value, nearly symmetric (moving the image adds a small
  rho^4 term whose sign follows the defocus, so +-dz differ slightly);
  across field, a parabola's coma lowers the MTF.
"""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.integrate import quad

from optics import lens_data as ld
from optics import mtf_analysis as M
from optics import pupil as pp
from optics import raytrace as rt
from optics.fields import _image_local, resolve_fields, wavelength_weights
from optics.lens_data import LensData, LensSurface
from optics.materials import refractive_index
from optics.models import FieldPoint
from tests.corpus import all_lenses

WL = 587.56e-9


def parabola(dz=0.0, field_deg=0.05, wavelengths=(WL,)):
    """f/5 parabolic mirror (f = 0.5 m), image moved by dz."""
    return ld.to_system(LensData(
        surfaces=[LensSurface(label="M", radius=-1.0, conic=-1.0, material="MIRROR",
                              is_stop=True, semi_diameter=0.05, thickness=-0.5 - dz)],
        object_distance=None, field_angle=math.radians(field_deg),
        wavelengths=list(wavelengths), analysis_settings={"wavelength": WL},
    ))


def corpus_field(lens_id, index):
    """The system of a corpus lens and one entry of its field table."""
    lens = dict(all_lenses())[lens_id]
    system, fields = resolve_fields(ld.to_system(lens))
    return system, fields[index]


def cutoff(system, wl=WL):
    return 2 * pp.image_space_na(system, wl) / wl


def defocus_otf(d, w020):
    half = 1 - d / 2
    val = quad(lambda u: 2 * math.sqrt(max(0.0, 1 - (abs(u) + d / 2) ** 2))
               * math.cos(4 * math.pi * w020 * d * u), -half, half, limit=200)[0]
    return val / math.pi


class TestHopkins:

    def test_diffraction_limited_closed_form(self):
        s = parabola()
        f = np.linspace(0, 0.98, 12) * cutoff(s)
        ref = M.diffraction_limited_mtf(f / cutoff(s))
        h = M.hopkins_otf(s, f, WL, quadrature=48)
        np.testing.assert_allclose(np.abs(h["tangential"]), ref, atol=1e-4)
        np.testing.assert_allclose(np.abs(h["sagittal"]), ref, atol=1e-4)
        # the FFT method agrees, less precisely on its 64-sample grid
        g = M._fft_otf(s, f, WL, 0, 0, 0, None, 64)
        np.testing.assert_allclose(np.abs(g["tangential"]), ref, atol=4e-3)

    def test_converges_with_quadrature_order(self):
        # fast: the integrand is split at its kink (u = 0) and mapped to
        # remove its square-root ends, so few nodes reach round-off
        s = parabola()
        f = np.linspace(0.1, 0.9, 5) * cutoff(s)
        ref = M.diffraction_limited_mtf(f / cutoff(s))
        for q, bound in ((12, 1e-6), (24, 1e-9), (32, 1e-9), (48, 1e-9)):
            h = M.hopkins_otf(s, f, WL, quadrature=q)
            for name in ("tangential", "sagittal"):
                assert np.max(np.abs(np.abs(h[name]) - ref)) < bound, (q, name)

    @pytest.mark.parametrize("field", [0, -1])
    def test_automatic_order_resolves_an_aberrated_lens(self, field):
        s, f = corpus_field("geiser-triplet", field)
        nu = np.array([0.1, 0.3, 0.5]) * cutoff(s)
        auto = M.hopkins_otf(s, nu, WL, f.hx, f.hy, clip=False)
        assert auto["resolved"]
        twice = M.hopkins_otf(s, nu, WL, f.hx, f.hy, clip=False,
                              quadrature=2 * auto["quadrature"])
        for name in ("tangential", "sagittal"):
            np.testing.assert_allclose(auto[name], twice[name], atol=1e-9)

    @pytest.mark.parametrize("lens", ["geiser-triplet", "us4707085-ex1"])
    @pytest.mark.parametrize("field", [0, -1])
    def test_fitted_wavefront_matches_tracing_every_point(self, lens, field):
        s, f = corpus_field(lens, field)
        nu = np.array([0.1, 0.4]) * cutoff(s)
        args = (s, nu, WL, f.hx, f.hy, f.azimuth)
        fitted = M.hopkins_otf(*args, clip=False)
        traced = M.hopkins_otf(*args, clip=False, trace=True)
        assert fitted["method"] == "fitted" and traced["method"] == "traced"
        assert fitted["misfit_waves"] < 1e-7
        for name in ("tangential", "sagittal"):
            np.testing.assert_allclose(fitted[name], traced[name], atol=1e-8)

    def test_vignetting_factors_are_fitted(self):
        # factors make the pupil an ellipse; inside the stop, no ray is blocked
        s = parabola(1e-4)
        vig = (0.1, 0.1, 0.3, 0.2)
        nu = np.array([0.1, 0.3, 0.5]) * cutoff(s)
        fitted = M.hopkins_otf(s, nu, WL, vignetting=vig)
        traced = M.hopkins_otf(s, nu, WL, vignetting=vig, trace=True)
        assert fitted["method"] == "fitted"
        for name in ("tangential", "sagittal"):
            np.testing.assert_allclose(fitted[name], traced[name], atol=1e-8)

    @pytest.mark.parametrize("order", M._FIT_ORDERS)
    def test_fitting_does_not_amplify_round_off(self, order):
        # a steep, smooth wavefront (300 waves) disturbed by 1e-9 waves
        def wavefront(u, v):
            return 300 * np.cos(1.3 * u + 0.4) * np.exp(0.8 * v * u)

        u, v, _, _ = M._fit_design(order)
        a, b = M._check_points()
        noise = 1e-9 * np.random.default_rng(0).uniform(-1, 1, u.size)
        fit, disturbed = (M._basis(a, b, order) @ M._fit_coefficients(order, w)
                          for w in (wavefront(u, v), wavefront(u, v) + noise))
        assert np.abs(fit - disturbed).max() < 1e-8
        if order > 12:
            assert np.abs(fit - wavefront(a, b)).max() < 1e-8

    def test_a_poor_fit_falls_back(self, monkeypatch):
        monkeypatch.setattr(M, "_MISFIT_ACCEPTED", 0.0)
        s = parabola(1e-4)
        assert M.hopkins_otf(s, [1e4], WL)["method"] == "traced"
        assert M.mtf_curves(s, 0, [10.0])["method"] == "fft"

    def test_large_batches_are_split_without_changing_the_result(self, monkeypatch):
        s = parabola(1e-4)
        nu = np.linspace(0.05, 0.9, 12) * cutoff(s)
        whole = M.hopkins_otf(s, nu, WL)
        monkeypatch.setattr(M, "_FIT_CHUNK", 1)
        split = M.hopkins_otf(s, nu, WL)
        np.testing.assert_allclose(split["tangential"], whole["tangential"],
                                   atol=1e-13)

    def test_a_wavefront_too_steep_to_integrate_is_reported(self):
        # 3 mm out of focus at f/5: about 25 waves
        far = M.hopkins_otf(parabola(3e-3), [1e4], WL)
        assert not far["resolved"]
        for method in ("fft", "hopkins"):
            assert not M.mtf_curves(parabola(3e-3), 0, [10.0], method)["resolved"]
            assert M.mtf_curves(parabola(), 0, [10.0], method)["resolved"]
        assert M.hopkins_otf(parabola(), [1e4], WL)["resolved"]

    def test_defocus_matches_the_analytic_integral(self):
        s = parabola(30e-6)
        g = pp.wavefront_grid(s, 0, 65, WL)
        r2 = (g.px ** 2 + g.py ** 2)[g.mask]
        coef = np.linalg.lstsq(np.stack([np.ones_like(r2), r2, r2 ** 2], 1),
                               g.W[g.mask] / WL, rcond=None)[0]
        w020 = coef[1]
        assert 0.2 < w020 < 0.3  # about a quarter wave
        f = np.linspace(0, 0.95, 10) * cutoff(s)
        ref = np.array([abs(defocus_otf(2 * x / cutoff(s), w020)) for x in f])
        h = np.abs(M.hopkins_otf(s, f, WL)["tangential"])
        fft = np.abs(M._fft_otf(s, f, WL, 0, 0, 0, None, 256)["tangential"])
        np.testing.assert_allclose(h, ref, atol=1.5e-3)
        np.testing.assert_allclose(h, fft, atol=1.5e-3)

    def test_beyond_cutoff_is_zero(self):
        s = parabola()
        h = M.hopkins_otf(s, [1.2 * cutoff(s)], WL)
        assert h["tangential"][0] == 0 and h["sagittal"][0] == 0


class TestCurvesFocusField:

    def test_polychromatic_curves_and_limit(self):
        s = parabola(wavelengths=(486.13e-9, WL, 656.27e-9))
        out = M.mtf_curves(s, 0, frequencies_mm=[0.0, 50.0, 150.0], method="hopkins")
        # a mirror has no colour: each wavelength is diffraction limited, so
        # the polychromatic MTF equals the weighted diffraction limit
        np.testing.assert_allclose(out["tangential"], out["diffraction_limit"], atol=2e-4)
        assert out["tangential"][0] == pytest.approx(1.0)
        assert out["cutoff_cyc_per_mm"] == pytest.approx(cutoff(s, 486.13e-9) / 1e3,
                                                         rel=1e-6)

    def test_both_methods_agree_on_field_curves(self):
        s = parabola(field_deg=0.6)
        fft = M.mtf_curves(s, 2, frequencies_mm=[20, 60, 100], method="fft", grid=128)
        hop = M.mtf_curves(s, 2, frequencies_mm=[20, 60, 100], method="hopkins")
        np.testing.assert_allclose(fft["tangential"], hop["tangential"], atol=5e-3)
        np.testing.assert_allclose(fft["sagittal"], hop["sagittal"], atol=5e-3)

    def test_through_focus_is_symmetric_about_paraxial_focus(self):
        s = parabola()
        out = M.through_focus_mtf(s, 100.0, 0, defocus_range=(-0.1e-3, 0.1e-3),
                                  points=9, method="hopkins")
        t = np.array(out["tangential"])
        assert out["best_focus_mm"]["mean"] == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(t, t[::-1], atol=1e-3)
        assert t[4] == pytest.approx(
            float(M.diffraction_limited_mtf(100e3 / cutoff(s))), abs=1e-4)
        assert 0 < out["half_peak_range_mm"] < 0.2

    def test_default_scan_finds_the_peak_of_an_uncorrected_lens(self):
        # an uncorrected singlet: the best focus at a frequency is neither the
        # image plane nor the minimum-RMS focus; compare with a wide scan
        from optics.presets import get_preset_by_id

        s = get_preset_by_id("thick_lens")["system"]
        wide = M.through_focus_mtf(s, 50.0, 0, defocus_range=(-4e-3, 1e-3),
                                   points=101)
        z = np.array(wide["defocus_mm"])
        mean = 0.5 * (np.array(wide["tangential"]) + np.array(wide["sagittal"]))
        auto = M.through_focus_mtf(s, 50.0, 0)
        assert not auto["peak_at_scan_edge"]
        assert auto["best_focus_mm"]["mean"] == pytest.approx(z[np.argmax(mean)],
                                                              abs=0.1)
        best_auto = max(0.5 * (a + b) for a, b in zip(auto["tangential"],
                                                      auto["sagittal"]))
        assert best_auto == pytest.approx(mean.max(), rel=0.05)
        # far from the image plane (0) and from the minimum-RMS focus
        assert abs(auto["best_focus_mm"]["mean"]) > 0.5
        assert abs(auto["best_focus_mm"]["mean"] - M.best_focus_shift(s) * 1e3) > 0.5

    def test_mtf_falls_across_field_with_coma(self):
        s = parabola(field_deg=1.0)
        out = M.mtf_vs_field(s, frequencies_mm=[60.0], points=5, method="fft")
        t = np.array(out["tangential"][0])
        assert out["field_fraction"] == pytest.approx([0, 0.25, 0.5, 0.75, 1.0])
        # coma grows with field; MTF need not fall monotonically (contrast
        # can reverse and partly recover), but it falls far below the axis
        assert t[0] > 0.7 and t[1] < t[0] and np.max(t[2:]) < 0.25 * t[0]
        on_axis = M.mtf_curves(s, 0, frequencies_mm=[60.0], method="fft", grid=48)
        assert t[0] == pytest.approx(on_axis["tangential"][0], abs=2e-3)

    def test_invalid_input(self):
        with pytest.raises(ValueError):
            M.polychromatic_otf(parabola(), [1e3], method="magic")

    def test_automatic_method(self):
        # Hopkins where every ray passes, the FFT where surfaces block some
        s = parabola(1e-4)
        auto, hopkins = (M.mtf_curves(s, 0, [50.0, 100.0], method=m)
                         for m in ("auto", "hopkins"))
        assert auto["method"] == "hopkins"
        assert auto["tangential"] == hopkins["tangential"]
        assert M.mtf_curves(s, 0, [50.0])["method"] == "hopkins"
        assert M.through_focus_mtf(s, 50.0, points=3)["method"] == "hopkins"
        assert M.mtf_vs_field(s, [50.0], points=2)["method"] == "hopkins"
        clipped = ld.to_system(dict(all_lenses())["geiser-triplet"])
        auto, fft = (M.mtf_curves(clipped, 2, [50.0], method=m)
                     for m in ("auto", "fft"))
        assert auto["method"] == "fft"
        assert auto["tangential"] == fft["tangential"]

    def test_unknown_field(self):
        with pytest.raises(ValueError):
            M.mtf_curves(parabola(), 7)


def test_endpoints():
    from api.main import app

    client = TestClient(app)
    system = parabola(field_deg=0.5).model_dump()
    r = client.post("/api/analyze/mtf", json={"system": system, "field": 0,
                                              "method": "hopkins",
                                              "frequencies_mm": [0, 50]})
    assert r.status_code == 200 and r.json()["tangential"][0] == pytest.approx(1.0)
    r = client.post("/api/analyze/through-focus-mtf",
                    json={"system": system, "frequency_mm": 50, "points": 5})
    assert r.status_code == 200 and len(r.json()["tangential"]) == 5
    r = client.post("/api/analyze/mtf-vs-field",
                    json={"system": system, "frequencies_mm": [30], "points": 3})
    assert r.status_code == 200 and len(r.json()["tangential"][0]) == 3
    assert client.post("/api/analyze/mtf", json={"system": system, "field": 9}
                       ).status_code == 400


class TestLateralColour:
    """Colours whose images lie apart lower the polychromatic MTF."""

    WAVES = [486.1327e-9, 587.5618e-9, 656.2725e-9]

    def lens(self, waves=None) -> LensData:
        """An ideal lens (f = 100 mm, its power that of N-BK7) 40 mm behind
        a small stop: at 5 degrees each colour's chief ray crosses it off
        centre and lands elsewhere."""
        return LensData(
            surfaces=[
                LensSurface(thickness=0.04, is_stop=True, semi_diameter=0.0008),
                LensSurface(
                    surface_type="paraxial",
                    focal_length=0.1,
                    thickness=0.1,
                    semi_diameter=0.02,
                ),
            ],
            fields=[FieldPoint(y=0.0), FieldPoint(y=math.radians(5))],
            field_type="angle",
            field_angle=math.radians(5),
            wavelengths=waves or self.WAVES,
            wavelength_weights=None if waves else [1.0, 2.0, 1.0],
            analysis_settings={"wavelength": 587.5618e-9},
        )

    @pytest.mark.parametrize("method", ["hopkins", "fft"])
    def test_each_colour_lands_where_its_chief_ray_does(self, method):
        nu = np.array([5.0, 12.0, 20.0])
        t = math.tan(math.radians(5))
        n = [refractive_index("N-BK7", w) for w in self.WAVES]
        x_mm = [1e3 * (0.04 * t + 0.1 * (t - 0.04 * t * (k - 1) / (n[1] - 1) / 0.1))
                for k in n]
        assert np.ptp(x_mm) > 0.05  # 50 um apart
        # each colour alone is a slightly defocused perfect image: a real,
        # positive OTF
        alone = [
            M.mtf_curves(ld.to_system(self.lens([w])), 1, nu, method=method, grid=128)
            for w in self.WAVES
        ]
        got = M.mtf_curves(ld.to_system(self.lens()), 1, nu, method=method, grid=128)
        expected = abs(sum(
            w * np.array(a["tangential"]) * np.exp(2j * np.pi * nu * x)
            for w, a, x in zip((0.25, 0.5, 0.25), alone, x_mm)
        ))
        np.testing.assert_allclose(got["tangential"], expected, atol=1e-3)
        sagittal = sum(w * np.array(a["sagittal"]) for w, a in zip((0.25, 0.5, 0.25), alone))
        np.testing.assert_allclose(got["sagittal"], sagittal, atol=1e-6)
        assert got["tangential"][2] < got["sagittal"][2] - 0.05

    @pytest.mark.parametrize("sample", ["petzval-kidger", "us8767318-ex1"])
    def test_with_coma_the_colours_combine_as_their_rays_land(self, sample):
        """With coma the image's orientation counts too: the phase between
        colours is that of their rays' positions, up to what diffraction adds,
        at low frequencies."""
        system, fields = resolve_fields(ld._merit_system(dict(all_lenses())[sample]))
        f, k = fields[-1], len(fields) - 1
        g = (np.arange(80) + 0.5) / 40 - 1
        x, y = np.meshgrid(g, g)
        x, y = x[x**2 + y**2 <= 1], y[x**2 + y**2 <= 1]
        nu, total = 10.0, 0.0
        for wl, w in zip(system.wavelengths, wavelength_weights(system)):
            seq = rt.build_sequence(system, wl)
            b, _, _ = rt.trace_field_rays(
                system, f.hx, f.hy, x, y, seq=seq, fo=rt.first_order(system, seq=seq),
                clip=False)
            phasor = np.exp(-2j * np.pi * nu * _image_local(seq, b)[1:, 1] * 1e3).mean()
            one = system.model_copy(
                update={"wavelengths": [wl], "wavelength_weights": None})
            modulus = M.mtf_curves(one, k, [nu])["tangential"][0]
            total += w * modulus * phasor / abs(phasor)
        got = M.mtf_curves(system, k, [nu])["tangential"][0]
        assert got == pytest.approx(abs(total), abs=5e-4)
