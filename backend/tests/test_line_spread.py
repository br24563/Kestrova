"""
Line and edge spread functions (optics.line_spread).

- A perfect circular pupil has LSF(s) / LSF(0) = (3 pi / 8) H1(2 v) / v^2,
  v = 2 pi NA s / lambda, H1 the Struve function, and with unit area
  LSF(0) = 8 nu_c / (3 pi), nu_c = 2 NA / lambda (the integral of the
  diffraction-limited MTF).
- The Fourier transform of the LSF is the OTF: its modulus must be the MTF
  that mtf_curves reports.
- The LSF is the PSF summed across the line.
- Its mean is where the rays land on average.
"""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import struve

from optics import lens_data as ld
from optics import mtf_analysis as M
from optics import pupil as pp
from optics.fields import resolve_fields
from optics.lens_data import LensData, LensSurface
from optics.line_spread import _landings, _ray_lines, diffraction_limited_lsf, line_spread
from optics.models import FieldPoint
from tests.corpus import all_lenses
from tests.test_image_orientation import (
    PLATE,
    THETA,
    GLASS,
    mirror,
    plate_lens,
    ray_centroid,
    relay,
)
from optics.materials import C_LINE, F_LINE, refractive_index

WL = 587.56e-9
DIRECTIONS = ("tangential", "sagittal")


def struve_lsf(s, na, wl):
    """The closed form (per metre), unit area."""
    v = 2 * math.pi * na * np.abs(np.asarray(s, dtype=float)) / wl
    peak = 8 / (3 * math.pi) * 2 * na / wl
    small = v < 1e-6
    v = np.where(small, 1.0, v)
    return peak * np.where(small, 1.0, 3 * math.pi / 8 * struve(1, 2 * v) / v**2)


@pytest.mark.parametrize("method", ["auto", "fft"])
def test_perfect_mirror_is_the_struve_function(method):
    system = mirror(0.0)
    out = line_spread(system, 0, points=101, method=method)
    s = np.array(out["position_mm"]) * 1e-3
    na = pp.image_space_na(system, WL)
    exact = struve_lsf(s, na, WL) * 1e-3  # per mm
    tol = 2e-6 if method == "auto" else 0.02
    np.testing.assert_allclose(out["diffraction_limit"], exact, atol=1e-9 * exact.max())
    for d in DIRECTIONS:
        np.testing.assert_allclose(out[d], exact, atol=tol * exact.max())
        # half maximum: 3 pi / 8 H1(2v) / v^2 = 1/2 at v = 1.7
        half = out["fwhm_mm"][d] * 1e-3 / 2
        assert struve_lsf(half, na, WL) == pytest.approx(struve_lsf(0, na, WL) / 2, rel=tol + 1e-3)
        assert out["edge"][d][50] == pytest.approx(0.5, abs=1e-6)
        assert out["peak_ratio"][d] == pytest.approx(1.0, abs=tol)
    assert out["resolved"]


def test_limit_is_the_transform_of_the_diffraction_limited_mtf():
    na, cut = 0.1, 2 * 0.1 / WL
    x, w = np.polynomial.legendre.leggauss(400)
    nu, w = (x + 1) * cut / 2, w * cut / 2
    s = np.linspace(-20e-6, 20e-6, 41)
    mtf = M.diffraction_limited_mtf(nu / cut)
    direct = 2 * np.cos(2 * math.pi * np.outer(s, nu)) @ (w * mtf)
    np.testing.assert_allclose(diffraction_limited_lsf(s, na, WL), direct, rtol=1e-5)


@pytest.mark.parametrize("make", [mirror, relay, plate_lens])
def test_its_transform_is_the_reported_mtf(make):
    system = make()
    index = 2
    na = pp.image_space_na(system, WL)
    wide = line_spread(system, index, points=6001, half_width_mm=150 * 0.61 * WL / na * 1e3)
    s = np.array(wide["position_mm"])
    freq = np.linspace(0.0, 0.9, 10) * wide["cutoff_cyc_per_mm"]
    mtf = M.mtf_curves(system, index, freq)
    phase = np.exp(2j * math.pi * np.outer(freq, s))
    for d in DIRECTIONS:
        ft = np.trapezoid(phase * np.array(wide[d]), s, axis=1)
        np.testing.assert_allclose(np.abs(ft), mtf[d], atol=2e-3)
        # the edge spread is its running integral
        edge = np.array(wide["edge"][d])
        np.testing.assert_allclose(
            np.gradient(edge, s)[1:-1], np.array(wide[d])[1:-1], atol=0.01 * max(wide[d])
        )
        assert edge[0] == pytest.approx(0.0, abs=2e-3)
        assert edge[-1] == pytest.approx(1.0, abs=2e-3)
        assert min(wide[d]) > -1e-4 * max(wide[d])


@pytest.mark.parametrize("make", [mirror, relay])
def test_it_is_the_psf_summed_across_the_line(make):
    system, fields = resolve_fields(make())
    f = fields[-1]
    res = pp.psf(pp.wavefront_grid(system, f.hy, 256, WL), pad=8)
    assert abs(res.basis[0, 1]) + abs(res.basis[1, 0]) < 1e-9 * abs(res.basis[0, 0])
    share = res.intensity / res.intensity.sum()
    half = 6 * 0.61 * WL / pp.image_space_na(system, WL)
    out = line_spread(system, len(fields) - 1, points=201, half_width_mm=half * 1e3)
    s = np.array(out["position_mm"]) * 1e-3
    for d, axis, at in (("tangential", 1, res.y), ("sagittal", 0, res.x)):
        summed = share.sum(axis=axis) / abs(at[1] - at[0]) * 1e-3
        np.testing.assert_allclose(
            np.interp(s, at, summed), out[d], atol=0.02 * max(out[d])
        )


@pytest.mark.parametrize("make", [mirror, relay])
def test_its_mean_is_where_the_rays_land(make):
    """Coma puts the light on one side of the chief ray: the same side."""
    system = make()
    tracing, fields = resolve_fields(system)
    y = ray_centroid(tracing, fields[-1], WL)[1] * 1e3
    out = line_spread(system, 2)
    s, t = np.array(out["position_mm"]), np.array(out["tangential"])
    assert np.sign(s[np.argmax(t)]) == np.sign(y)
    assert np.sign(0.5 - np.interp(0.0, s, out["edge"]["tangential"])) == np.sign(y)
    np.testing.assert_allclose(
        out["sagittal"], out["sagittal"][::-1], atol=1e-6 * max(out["sagittal"])
    )


def test_two_colours_make_two_lines():
    """Behind the thick plate the red line lies above the blue one."""
    def drop(wl):
        inside = math.asin(math.sin(THETA) / refractive_index(GLASS, wl))
        return PLATE * (math.tan(THETA) - math.tan(inside))

    view = dict(points=601, half_width_mm=0.3)
    both = line_spread(plate_lens(), 2, **view)
    blue, red = (line_spread(plate_lens((wl,)), 2, **view) for wl in (F_LINE, C_LINE))
    s = np.array(both["position_mm"])
    middle = {}
    for name, one in (("blue", blue), ("red", red)):
        t = np.array(one["tangential"])
        core = t > 0.5 * t.max()
        middle[name] = (s * t)[core].sum() / t[core].sum()
    assert middle["blue"] == pytest.approx(0.0, abs=5e-4)
    assert middle["red"] == pytest.approx((drop(F_LINE) - drop(C_LINE)) * 1e3, abs=5e-4)
    for d in DIRECTIONS:
        np.testing.assert_allclose(
            both[d], 0.5 * (np.array(blue[d]) + np.array(red[d])), rtol=1e-6
        )


def test_view_holds_the_image():
    """Of a perfect lens 8 Airy radii; of an aberrated one, all its rays."""
    system = mirror(0.0)
    out = line_spread(system, 0)
    airy = 0.6098 * WL / pp.image_space_na(system, WL) * 1e3
    assert out["position_mm"][-1] == pytest.approx(8 * airy, rel=1e-3)
    singlet = ld.to_system(LensData(
        surfaces=[LensSurface(radius=0.05, material="N-BK7", is_stop=True,
                              semi_diameter=5e-3, thickness=3e-3),
                  LensSurface(radius=-0.05, thickness=0.047)],
        object_distance=None, field_angle=math.radians(3.0),
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    ))
    for index in (0, 2):
        out = line_spread(singlet, index)
        assert out["resolved"]
        for d in DIRECTIONS:
            assert out["edge"][d][0] < 0.02 and out["edge"][d][-1] > 0.98
            area = np.trapezoid(out[d], out["position_mm"])
            assert area == pytest.approx(out["edge"][d][-1] - out["edge"][d][0], abs=5e-3)
            assert out["peak_ratio"][d] < 1


def test_a_zoom_or_vignetted_field_keeps_its_unit_area():
    base = LensData(
        surfaces=[LensSurface(surface_type="paraxial", focal_length=0.1, is_stop=True,
                              semi_diameter=5e-3, thickness=0.1)],
        object_distance=None, field_angle=math.radians(5.0),
        fields=[FieldPoint(), FieldPoint(y=math.radians(5.0), vuy=0.5, vly=0.3)],
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )
    out = line_spread(ld.to_system(base), 1)
    full = line_spread(ld.to_system(base), 0)
    # 0.6 of the pupil's height: 1 / 0.6 as wide a line
    ratio = out["fwhm_mm"]["tangential"] / full["fwhm_mm"]["tangential"]
    assert ratio == pytest.approx(1 / 0.6 / math.cos(math.radians(5.0)) ** 3, rel=0.01)
    assert out["fwhm_mm"]["sagittal"] == pytest.approx(
        full["fwhm_mm"]["sagittal"] / math.cos(math.radians(5.0)), rel=0.05)


@pytest.mark.parametrize(
    "lens_id, method",
    [
        ("us7280289-ex1", "hopkins"),  # lateral colour, 17 waves
        ("us7684127-ex1", "hopkins"),
        ("hubble-ota", "hopkins"),
        ("petzval-kidger", "fft"),  # rays blocked by the clear apertures
        ("geiser-triplet", "fft"),
    ],
)
def test_real_lenses_agree_with_their_mtf(lens_id, method):
    """The transform of the LSF is the MTF, but for the light outside the view."""
    system = ld.to_system(dict(all_lenses())[lens_id])
    index = len(resolve_fields(system)[1]) - 1
    out = line_spread(system, index)
    assert out["method"] == method and out["resolved"]
    s = np.array(out["position_mm"])
    freq = np.array([0.0, 0.05, 0.1, 0.2, 0.4]) * out["cutoff_cyc_per_mm"]
    mtf = M.mtf_curves(system, index, freq)
    for d in DIRECTIONS:
        outside = 1 - (out["edge"][d][-1] - out["edge"][d][0])
        assert 0 < outside < 0.03
        ft = np.trapezoid(np.exp(2j * math.pi * np.outer(freq, s)) * np.array(out[d]), s)
        np.testing.assert_allclose(np.abs(ft), mtf[d], atol=outside + 1e-4)


@pytest.mark.parametrize("make", [mirror, relay, plate_lens])
def test_both_ways_of_calculating_agree(make):
    """Parseval's integral over the fitted wavefront, and the FFT's OTF."""
    direct = line_spread(make(), 1, points=101)
    fft = line_spread(make(), 1, points=101, method="fft")
    assert (direct["method"], fft["method"]) == ("hopkins", "fft")
    for d in DIRECTIONS:
        np.testing.assert_allclose(direct[d], fft[d], atol=0.03 * max(direct[d]))
        np.testing.assert_allclose(direct["edge"][d], fft["edge"][d], atol=0.02)


def defocused_lens(shift, focal=0.1):
    """A perfect f/5 lens whose image plane is moved by ``shift``."""
    return ld.to_system(LensData(
        surfaces=[LensSurface(surface_type="paraxial", focal_length=focal, is_stop=True,
                              semi_diameter=focal / 10, thickness=focal + shift)],
        object_distance=None, field_angle=0.0,
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    ))


def test_images_too_large_for_diffraction_are_those_of_rays():
    """A defocused lens images a point as a disc of radius R: the line's
    image is a half circle, 2 sqrt(R^2 - s^2) / (pi R^2)."""
    out = line_spread(defocused_lens(0.05), 0)  # over 400 waves
    assert not out["resolved"] and out["method"] == "geometric"
    s, r = np.array(out["position_mm"]), 5.0
    exact = 2 * np.sqrt(np.clip(r**2 - s**2, 0, None)) / (math.pi * r**2)
    inner = np.abs(s) < 0.95 * r
    for d in DIRECTIONS:
        np.testing.assert_allclose(np.array(out[d])[inner], exact[inner], atol=0.02 * exact.max())
        assert out["fwhm_mm"][d] == pytest.approx(math.sqrt(3) * r, rel=0.02)
        assert out["edge"][d][len(s) // 2] == pytest.approx(0.5, abs=1e-3)
        assert (out["edge"][d][0], out["edge"][d][-1]) == pytest.approx((0, 1), abs=1e-6)


def test_a_few_far_rays_do_not_hide_a_narrow_line():
    """The edge field of this lens lands most light within 0.05 mm and some
    rays 1.7 mm away. The width and the peak are the line's, not the steps'
    of a view that reaches the farthest ray."""
    system = ld.to_system(dict(all_lenses())["us10330892-ex1"])
    airy = 1.22 * 587.6e-6 * 1.4  # mm
    out = line_spread(system, 2)
    closer = line_spread(system, 2, half_width_mm=0.1, points=401)
    # asked for a wide view with few points: those points, the same widths
    few = line_spread(system, 2, half_width_mm=2.0, points=41)
    assert len(few["position_mm"]) == 41
    assert out["position_mm"][-1] < 0.5
    for d in DIRECTIONS:
        assert out["edge"][d][-1] - out["edge"][d][0] > 0.97
    for r in (out, closer, few):
        assert r["method"] == "geometric"
        # a line of finite height
        assert r["fwhm_mm"]["tangential"] == pytest.approx(5.9e-3, rel=0.15)
        assert r["peak_ratio"]["tangential"] == pytest.approx(0.104, rel=0.1)
        # a caustic: for rays alone it is infinitely sharp, so it is as wide
        # as the finest step, half to one Airy radius
        assert 0.5 * airy < r["fwhm_mm"]["sagittal"] < 2.5 * airy


def test_the_rays_line_has_the_mtf_at_low_frequencies():
    """Where both can be calculated: a defocused lens, R = 0.2 mm. The MTF
    scales frequencies by the rays' directions; the shift is small against the
    focal length, so that their height on the reference sphere is the same."""
    system = defocused_lens(0.002, focal=1.0)
    tracing, fields = resolve_fields(system)
    directions = {"tangential": np.array([0.0, 1.0]), "sagittal": np.array([1.0, 0.0])}
    lines, _ = _ray_lines(_landings(tracing, fields[0], directions), 3e-4, 101)
    s = np.linspace(-0.3, 0.3, 101)
    freq = np.array([1.0, 2.0, 4.0, 8.0])
    mtf = M.mtf_curves(system, 0, freq)
    for d in DIRECTIONS:
        ft = np.exp(2j * math.pi * np.outer(freq, s)) @ lines[d] * 1e-3 * (s[1] - s[0])
        # what diffraction takes from the edges of the pupil, 4 nu / (pi nu_c)
        lost = 4 / math.pi * freq / (2 * 0.1 / WL * 1e-3)
        assert np.all(np.abs(np.abs(ft) - mtf[d]) < lost + 2e-3)


def test_a_view_that_is_too_wide_is_refused():
    with pytest.raises(ValueError, match="too wide"):
        line_spread(mirror(0.0), 0, half_width_mm=50.0)
    with pytest.raises(ValueError, match="positive"):
        line_spread(mirror(0.0), 0, half_width_mm=0.0)


def test_diffraction_of_a_large_image_tends_to_the_rays():
    """The largest images diffraction is calculated for are nearly the rays'."""
    out = line_spread(defocused_lens(0.002), 0, points=41)  # 17 waves, R = 0.2 mm
    assert out["resolved"]
    s, r, edge = np.array(out["position_mm"]), 0.2, out["edge"]["tangential"]
    x = np.clip(s / r, -1, 1)
    exact = 0.5 + (x * np.sqrt(1 - x**2) + np.arcsin(x)) / math.pi
    np.testing.assert_allclose(edge, exact, atol=0.01)


def test_errors_and_endpoint():
    from api.main import app

    with pytest.raises(ValueError, match="Field 9"):
        line_spread(mirror(), 9)
    client = TestClient(app)
    body = {"system": mirror().model_dump(), "field": 2, "points": 51}
    r = client.post("/api/analyze/line-spread", json=body)
    assert r.status_code == 200 and len(r.json()["tangential"]) == 51
    assert client.post("/api/analyze/line-spread", json={**body, "field": 9}
                       ).status_code == 400
