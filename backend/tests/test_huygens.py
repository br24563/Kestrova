"""
Huygens PSF and MTF (optics.huygens) against closed forms.

A paraboloid mirror images a distant point on its axis perfectly at any
aperture, so its focus is a known scalar field. The mirror sends the height h =
2 f tan(theta / 2) to the angle theta, hence the amplitude per solid angle
2 / (1 + cos(theta)) (B. Richards and E. Wolf's sqrt(cos(theta)) is that of a lens
that obeys the sine condition), and with the stop in the front focal plane
(exit pupil at infinity) the field at the height z beyond the focus and the
distance rho from the axis is

    U = integral of g(theta) J0(k rho sin(theta)) exp(i k z cos(theta))
        sin(theta) dtheta.

An ellipsoid does the same between two near points. Cutting that field by a
tilted plane or a sphere gives the PSF on a tilted or curved image surface.
"""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import j0, j1

import kestrova as ks
from api.main import app
from optics import _fastwaves, huygens as H
from optics import pupil as pp
from optics import raytrace as rt
from optics.fields import resolve_fields
from optics.image_quality import field_psf
from optics.lens_data import LensData, LensSurface, to_system
from optics.materials import C_LINE, F_LINE
from optics.models import FieldPoint
from optics.mtf_analysis import diffraction_limited_mtf, mtf_curves, polychromatic_otf
from tests.corpus import all_lenses
from tests.test_image_orientation import mirror, plate_lens, plate_shift

WL = 0.5e-6
F = 0.1
K = 2 * math.pi / WL


def paraboloid(angle, stop=F, defocus=0.0, tilt=0.0, **mirror_row):
    """f = 100 mm, marginal ray at ``angle`` to the axis; the stop ``stop`` in
    front of the mirror (F: telecentric). ``tilt`` turns the image about x;
    ``mirror_row`` gives the mirror an aperture of its own."""
    semi = 2 * F * math.tan(angle / 2)
    rows = [
        LensSurface(thickness=stop, semi_diameter=semi, is_stop=True),
        LensSurface(
            radius=-2 * F, conic=-1, thickness=-F - defocus, material="MIRROR",
            semi_diameter=1.5 * semi, **mirror_row,
        ),
    ]  # fmt: skip
    if tilt:
        rows.append(LensSurface(surface_type="coordinate_break", tilt_x=tilt))
    return to_system(
        LensData(
            surfaces=rows,
            entrance_pupil_diameter=2 * semi,
            fields=[FieldPoint()],
            field_type="angle",
            wavelengths=[WL],
            analysis_settings={"wavelength": WL},
        )
    )


def rule(angle, n=400, start=0.0):
    x, w = np.polynomial.legendre.leggauss(n)
    return start + (angle - start) * (x + 1) / 2, (angle - start) * w / 2


def focal_field(angle, rho, z, g=lambda t: 2 / (1 + np.cos(t)), start=0.0):
    """The scalar field of the module docstring, 1 at the focus."""
    t, w = rule(angle, start=start)
    a = w * g(t) * np.sin(t)
    rho, z = np.broadcast_arrays(np.abs(rho), z)
    phase = np.exp(1j * K * np.multiply.outer(z, np.cos(t) - 1))
    return (a * j0(K * np.multiply.outer(rho, np.sin(t))) * phase).sum(-1) / a.sum()


def psf_values(out):
    """The PSF as a share of that of the same rays in step."""
    return np.array(out["psf"]) * out["peak_strehl"], np.array(out["axis_mm"]) * 1e-3


@pytest.mark.parametrize("angle", [0.02, 0.5, 1.0, 1.4])
def test_paraboloid_at_any_aperture(angle):
    """To 80 degrees (NA 0.985); at 0.02 it is the Airy pattern."""
    half = 3 * WL / math.sin(angle)
    out = H.huygens_psf(paraboloid(angle), 0, 41, half * 1e3)
    got, x = psf_values(out)
    rho = np.hypot(*np.meshgrid(x, x))
    np.testing.assert_allclose(got, np.abs(focal_field(angle, rho, 0.0)) ** 2, atol=1e-6)
    assert out["exit_pupil_distance_mm"] is None
    assert out["strehl"][0]["strehl"] == pytest.approx(1, abs=1e-9)
    assert out["resolved"] and not out["warnings"]
    if angle == 0.02:
        v = np.maximum(K * math.sin(angle) * rho, 1e-9)
        np.testing.assert_allclose(got, (2 * j1(v) / v) ** 2, atol=2e-4)


def test_airy_energy_and_mtf():
    angle = 0.01
    system = paraboloid(angle)
    out = H.huygens_psf(system, 0)
    limit = np.array(out["diffraction_limited_encircled"])
    np.testing.assert_allclose(out["encircled"], limit, atol=2e-4)
    # a square holds more than the circle in it, less than the one around it
    assert np.all(np.array(out["ensquared"]) >= np.array(out["encircled"]) - 1e-9)
    assert out["radius_80_mm"] * 1e-3 == pytest.approx(0.459 * WL / angle, rel=2e-3)
    # cycles/mm: near zero, where the light outside the grid matters, and up
    cut = 2 * math.sin(angle) / WL * 1e-3
    f = np.r_[0, 0.001, 0.003, 0.01, 0.03, np.linspace(0.05, 1.1, 22)] * cut
    m = H.huygens_mtf(system, 0, f)
    for name in ("tangential", "sagittal"):
        np.testing.assert_allclose(m[name], diffraction_limited_mtf(f / cut), atol=3e-4)
    assert m["error"] < 5e-4 and m["resolved"]
    assert 0.005 < m["light_beyond_grid"] < 0.02
    assert m["pupil_method"]["largest_difference"] < 3e-4


def spectrum_mtf(angle, u, g):
    """MTF of a circular spectrum by its autocorrelation: |U|^2 on a plane is
    the transform of that of A / cos(theta) over the direction cosines."""
    na = math.sin(angle)

    def spectrum(p2):
        c = np.sqrt(np.maximum(1 - p2, 1e-12))
        return g(np.arccos(c)) / c

    x, w = np.polynomial.legendre.leggauss(300)

    def overlap(shift):
        # lines across the shift; the lens-shaped overlap, square-root ends out
        t, wt = math.pi / 2 * x, math.pi / 2 * w
        h = math.sqrt(max(na**2 - shift**2, 0)) * np.sin(t)
        half = np.sqrt(np.maximum(na**2 - h**2, 0)) - shift
        s = np.outer(half, np.sin(t))
        f = spectrum((s + shift) ** 2 + h[:, None] ** 2)
        f = f * spectrum((s - shift) ** 2 + h[:, None] ** 2)
        line = (f * np.cos(t) * wt).sum(1) * half
        return (line * math.sqrt(na**2 - shift**2) * np.cos(t) * wt).sum()

    return np.array([overlap(v * na) for v in u]) / overlap(0.0)


@pytest.mark.parametrize("angle", [0.5, 1.0])
def test_mtf_at_a_large_aperture(angle):
    u = np.array([0.02, 0.1, 0.3, 0.5, 0.7, 0.9])
    f = u * 2 * math.sin(angle) / WL * 1e-3
    exact = spectrum_mtf(angle, u, lambda t: 2 / (1 + np.cos(t)))
    m = H.huygens_mtf(paraboloid(angle), 0, f)
    for name in ("tangential", "sagittal"):
        np.testing.assert_allclose(m[name], exact, atol=3e-4)
    # which the pupil's own MTF, blind to the weights, misses
    assert m["pupil_method"]["largest_difference"] > (0.01 if angle < 1 else 0.05)


def test_near_object_at_a_large_aperture():
    """An ellipsoid from focus to focus, NA 0.15 to 0.55: tan(theta'/2) is a
    multiple of tan(theta/2), and a flat Lambertian object sends cos(theta)."""
    s1, s2, semi = 0.4, 0.1, 0.062
    r, e = 2 * s1 * s2 / (s1 + s2), (s1 - s2) / (s1 + s2)
    lens = LensData(
        object_distance=s1,
        surfaces=[
            LensSurface(radius=-r, conic=-(e**2), material="MIRROR", thickness=-s2,
                        semi_diameter=semi, is_stop=True)
        ],
        fields=[FieldPoint()], field_type="object_height",
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )  # fmt: skip
    system = to_system(lens)
    beam = H.Beam(*[resolve_fields(system)[0], resolve_fields(system)[1][0]], WL)
    edge = beam._trace(np.zeros(1), np.ones(1), False)
    angle = math.acos(abs(edge.directions[0, 2]))
    assert math.sin(angle) > 0.5
    ratio = s2 / s1

    def g(t):  # sqrt(cos(theta) dO(object) / dO(image))
        first = 2 * np.arctan(ratio * np.tan(t / 2))
        slope = ratio * np.cos(first / 2) ** 2 / np.cos(t / 2) ** 2
        return np.sqrt(np.cos(first) * np.sin(first) * slope / np.sin(t))

    x = np.linspace(0, 3, 31) * WL / math.sin(angle)
    patch = H._patch(beam.seq, *beam.chief(), None)
    waves = beam.wavelets(patch, 24)
    # the pupil is the mirror, a finite distance away
    got = replace(waves, curvature=0.0).intensity(patch, x, np.zeros(1))[0]
    exact = np.abs(focal_field(angle, x, 0.0, g)) ** 2
    seen = beam.curvature
    assert 1 / seen == pytest.approx(s2, rel=1e-3)
    np.testing.assert_allclose(got / waves.ideal_peak, exact, atol=1e-4)


# -- pupils that are not a full circle ---------------------------------------


def test_annular_pupil():
    """[2 J1(v) / v - e^2 2 J1(e v) / (e v)]^2 / (1 - e^2)^2, and its light."""
    angle, e = 0.02, 0.45
    semi = 2 * F * math.tan(angle / 2)
    system = paraboloid(angle, obscuration_semi=e * semi)
    half = 4 * WL / math.sin(angle)
    out = H.huygens_psf(system, 0, 41, half * 1e3)
    got, x = psf_values(out)
    v = np.maximum(K * math.sin(angle) * np.hypot(*np.meshgrid(x, x)), 1e-9)
    airy = lambda q: 2 * j1(q) / q  # noqa: E731
    exact = ((airy(v) - e * e * airy(e * v)) / (1 - e * e)) ** 2
    np.testing.assert_allclose(got, exact, atol=2e-4)
    assert out["pupil_passed"] == pytest.approx(1 - e * e, abs=1e-6)
    m = H.huygens_mtf(system, 0, [30.0, 60.0])  # overlap of two annuli
    n = 801
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    ring = lambda a, b: (np.hypot(a, b) <= 1) & (np.hypot(a, b) >= e)  # noqa: E731
    cut = 2 * math.sin(angle) / WL * 1e-3
    for f, t, s in zip([30.0, 60.0], m["tangential"], m["sagittal"]):
        share = (ring(X, Y) & ring(X, Y - 2 * f / cut)).sum() / ring(X, Y).sum()
        assert t == pytest.approx(share, abs=2e-3) and s == pytest.approx(t, abs=5e-4)


def test_rectangular_pupil():
    """sinc^2 by sinc^2, and triangles for its MTF."""
    angle = 0.02
    semi = 2 * F * math.tan(angle / 2)
    a, b = 0.75 * semi, 0.4 * semi
    system = paraboloid(
        angle, aperture_shape="rectangular", aperture_half_x=a, aperture_half_y=b
    )
    out = H.huygens_psf(system, 0, 41, 6 * WL / math.sin(angle) * 1e3)
    got, x = psf_values(out)
    line = [np.sinc(2 * h / F * x / WL) ** 2 for h in (a, b)]
    np.testing.assert_allclose(got, np.outer(line[1], line[0]), atol=5e-4)
    f = np.array([10.0, 25.0, 40.0])
    m = H.huygens_mtf(system, 0, f)
    for name, h in (("sagittal", a), ("tangential", b)):
        exact = np.maximum(1 - f * 1e3 * WL * F / (2 * h), 0)
        np.testing.assert_allclose(m[name], exact, atol=2e-3)
        assert np.abs(m[name] - exact).max() < m["error"] < 5e-3


def test_elliptical_pupil_from_vignetting_factors():
    """An ellipse off the middle of the stop, and inside it."""
    system = paraboloid(0.02)
    point = FieldPoint(vux=0.4, vlx=0.0, vuy=0.4, vly=0.4)
    system = system.model_copy(update={"fields": [point]})
    f = np.array([10.0, 25.0, 40.0])
    m = H.huygens_mtf(system, 0, f)
    cut = 2 * math.sin(0.02) / WL * 1e-3
    for name, axis in (("sagittal", 0.8), ("tangential", 0.6)):
        exact = diffraction_limited_mtf(f / (axis * cut))
        np.testing.assert_allclose(m[name], exact, atol=3e-4)


# -- aberrations -------------------------------------------------------------


@pytest.mark.parametrize("waves", [0.05, 0.1, 0.7, 1.4])
def test_defocus(waves):
    """On the axis sinc^2(W20) for a slow lens, near exp(-(2 pi sigma)^2) with
    sigma = W20 / sqrt(12) while small; a fast one by the exact integral."""
    slow = 0.02
    z = waves * WL / (1 - math.cos(slow))
    strehl = H.huygens_psf(paraboloid(slow, defocus=z), 0)["strehl"][0]["strehl"]
    assert strehl == pytest.approx(float(np.sinc(waves)) ** 2, abs=2e-4)
    if waves <= 0.1:
        sigma = waves / math.sqrt(12)
        assert strehl == pytest.approx(math.exp(-((2 * math.pi * sigma) ** 2)), abs=1e-3)
    fast = 1.0
    z = waves * WL / (1 - math.cos(fast))
    out = H.huygens_psf(paraboloid(fast, defocus=z), 0, 31, 3e-3)
    got, x = psf_values(out)
    rho = np.hypot(*np.meshgrid(x, x))
    np.testing.assert_allclose(got, np.abs(focal_field(fast, rho, z)) ** 2, atol=1e-5)


def test_strehl_is_the_wavefronts():
    """Coma and astigmatism of the tilted mirror, slow, against the integral
    over the pupil; and the PSF the same way up as the FFT's."""
    system = mirror(0.15)
    k = len(resolve_fields(system)[1]) - 1
    out = H.huygens_psf(system, k, 65, 0.03)
    exact = pp.pupil_statistics(system, 1.0).strehl
    assert out["strehl"][0]["strehl"] == pytest.approx(exact, abs=2e-3)
    other = field_psf(system, k, 128, image_size=65, extent_airy=0.03 / out["airy_radius_mm"])
    np.testing.assert_allclose(out["psf"], other["psf"], atol=0.02)
    np.testing.assert_allclose(out["centroid_mm"], other["centroid_mm"], atol=3e-4)
    flipped = np.array(out["psf"])[::-1]
    assert np.abs(flipped - other["psf"]).max() > 0.2


# -- the image surface -------------------------------------------------------


@pytest.mark.parametrize("tilt", [-0.6, 0.9])
def test_tilted_image_surface(tilt):
    """The PSF is the field in space, cut by the plane. The grid's y runs in
    the plane, so its points are y cos(tilt) off the axis and y sin(tilt)
    along it (either way: the field is symmetric about the focal plane)."""
    angle = 0.5
    out = H.huygens_psf(paraboloid(angle, tilt=tilt), 0, 41, 3e-3)
    got, x = psf_values(out)
    X, Y = np.meshgrid(x, x)
    rho = np.hypot(X, Y * math.cos(tilt))
    exact = np.abs(focal_field(angle, rho, Y * math.sin(tilt))) ** 2
    np.testing.assert_allclose(got, exact, atol=1e-6)
    assert out["incidence_deg"] == pytest.approx(math.degrees(abs(tilt)))


def test_mtf_on_a_tilted_surface():
    """A slow image is only stretched, by 1 / cos(tilt) across the tilt axis,
    as long as its depth of focus reaches."""
    tilt, angle = math.radians(60), 0.005
    cut = 2 * math.sin(angle) / WL * 1e-3
    f = np.array([0.1, 0.25, 0.4]) * cut
    m = H.huygens_mtf(paraboloid(angle, tilt=tilt), 0, f)
    stretched = diffraction_limited_mtf(f / (cut * math.cos(tilt)))
    np.testing.assert_allclose(m["tangential"], stretched, atol=1.5e-2)
    np.testing.assert_allclose(m["sagittal"], diffraction_limited_mtf(f / cut), atol=1.5e-2)
    # and exactly: the transform of the field cut by the plane
    fast = 0.3
    system = paraboloid(fast, tilt=0.7)
    f = np.array([0.0, 0.1, 0.3, 0.5]) * 2 * math.sin(fast) / WL
    m = H.huygens_mtf(system, 0, f * 1e-3)
    # the spectrum in the plane's own direction cosines, summed for shifts
    t, w = rule(fast, 200)
    p, wp = 2 * math.pi * (np.arange(1200) + 0.5) / 1200, 2 * math.pi / 1200
    T, P = np.meshgrid(t, p, indexing="ij")
    s = np.array([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)])
    c, d = math.cos(0.7), math.sin(0.7)
    b = s[1] * c + s[2] * d
    z = s[2] * c - s[1] * d
    amplitude = 2 / (1 + np.cos(T))

    def spectrum(a, b):
        n = np.sqrt(np.maximum(1 - a * a - b * b, 0))
        y, axis = b * c - n * d, b * d + n * c
        inside = np.hypot(a, y) <= math.sin(fast)
        return np.where(inside & (axis > 0), 2 / (1 + axis) / np.maximum(n, 1e-9), 0)

    light = amplitude * np.sin(T) * w[:, None] * wp  # A dO
    whole = (light * amplitude / z).sum()
    for name, step in (("sagittal", (1, 0)), ("tangential", (0, 1))):
        for k in (1, 2):
            other = spectrum(s[0] + step[0] * f[k] * WL, b + step[1] * f[k] * WL)
            assert m[name][k] == pytest.approx((light * other).sum() / whole, abs=2e-3)


def test_curved_image_surface():
    """A sphere near the focus: the same field at the sphere's height. Its
    radius is next to that of the blur, to make it matter."""
    angle, radius, defocus = 0.5, -12e-6, 10e-6
    system = paraboloid(angle, defocus=defocus)
    out = H.huygens_psf(system, 0, 31, 5e-3, image_radius_mm=radius * 1e3)
    got, x = psf_values(out)
    r2 = np.add.outer(x**2, x**2)
    # the image surface's z runs against the light after one mirror
    z = defocus - radius * (1 - np.sqrt(1 - r2 / radius**2))
    exact = np.abs(focal_field(angle, np.sqrt(r2), z)) ** 2
    np.testing.assert_allclose(got, exact, atol=2e-3 * exact.max())
    flat = np.abs(focal_field(angle, np.sqrt(r2), defocus)) ** 2
    assert np.abs(exact - flat).max() > 0.05 * exact.max()


def test_a_curved_surface_is_met_off_the_axis():
    """Off axis the grid touches the surface where the chief ray lands."""
    system = mirror(1.0)
    beam = H.Beam(resolve_fields(system)[0], resolve_fields(system)[1][-1], WL)
    point, direction = beam.chief()
    for radius in (0.05, -0.05):
        patch = H._patch(beam.seq, point, direction, radius)
        at = (patch.origin - beam.seq.image_origin) @ beam.seq.image_rotation
        centre = np.array([0, 0, radius])
        assert np.linalg.norm(at - centre) == pytest.approx(0.05, abs=1e-12)
        normal = beam.seq.image_rotation.T @ patch.axes[:, 2]
        np.testing.assert_allclose(normal, (centre - at) / radius, atol=1e-12)
        np.testing.assert_allclose(patch.axes.T @ patch.axes, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(patch.meets(point, direction), 0, atol=1e-15)
        # on the chief ray
        off = np.cross(patch.origin - point, direction)
        assert np.linalg.norm(off) < 1e-14


# -- the exit pupil ----------------------------------------------------------


@pytest.mark.parametrize("defocus", [-8e-3, 0.0, 5e-3])
def test_exit_pupil_near_the_image(defocus):
    """Fresnel number 10: the light is brightest before the geometric focus.
    On the axis, spherical wavelets from a uniform cap about the focus."""
    angle, stop = 0.005, 0.05
    R = 0.2  # the stop's image, seen from the focus: 1/s' = 1/f - 1/s
    system = paraboloid(angle, stop=stop, defocus=defocus)
    out = H.huygens_psf(system, 0)
    assert out["exit_pupil_distance_mm"] == pytest.approx((R + defocus) * 1e3, rel=1e-4)
    t, w = rule(angle)
    D = np.sqrt(R**2 + 2 * R * defocus * np.cos(t) + defocus**2)
    exact = abs((np.sin(t) * w * R / D * np.exp(1j * K * (D - R - defocus))).sum()) ** 2
    exact /= (1 - math.cos(angle)) ** 2
    # the PSF's own reference is the rays in step from its own distance
    got = out["strehl"][0]["strehl"] * (R / (R + defocus)) ** 2
    assert got == pytest.approx(exact, abs=2e-4)
    if defocus:
        plane = float(np.sinc((1 - math.cos(angle)) * defocus / WL)) ** 2
        assert abs(exact - plane) > 0.01


def test_distance_of_the_exit_pupil():
    """Measured from neighbouring chief rays; the paraxial one on the axis."""
    for lens_id, lens in all_lenses():
        if lens_id not in ("us4190324-ex1", "double-gauss-us2784643", "us6212016-ex1a"):
            continue
        system = to_system(lens)
        tracing, fields = resolve_fields(system)
        beam = H.Beam(tracing, fields[0], system.analysis_settings.wavelength)
        away = beam.seq.image_z - beam.fo.exit_pupil_z
        assert 1 / beam.curvature == pytest.approx(away, rel=1e-3)


# -- the sum -----------------------------------------------------------------


def some_wavelets(n=700):
    rng = np.random.default_rng(3)
    turn, r = 2 * math.pi * rng.random(n), 0.3 * np.sqrt(rng.random(n))
    s = np.array([r * np.cos(turn), 0.2 + r * np.sin(turn), 0 * r])
    s[2] = np.sqrt(1 - s[0] ** 2 - s[1] ** 2)
    P = 1e-5 * (rng.random((3, n)) - 0.5) * np.array([[1], [1], [0]])
    return P, s, rng.random(n), rng.random(n)


@pytest.mark.parametrize("k", [0.0, 10.0, 500.0, -30.0])
@pytest.mark.parametrize("c", [0.0, 100.0])
def test_kernel(k, c, monkeypatch):
    P, s, t, w = some_wavelets()
    x, y = np.linspace(-4e-5, 5e-5, 301), np.linspace(-3e-5, 3e-5, 7)
    r = np.stack(np.broadcast_arrays(x, y[:, None], 0.0), axis=-1)
    r2 = r[..., 0] ** 2 + r[..., 1] ** 2
    r[..., 2] = c * r2 / (1 + np.sqrt(1 - c * c * r2))
    d = r[..., None] - P
    if k:
        start = d + s / k
        far = np.linalg.norm(start, axis=2)
        length, fade = math.copysign(1, k) * far - 1 / k, abs(1 / k) / far
    else:
        length, fade = (d * s).sum(axis=2), 1.0
    exact = (w * fade * np.exp(2j * math.pi * (t + length / WL))).sum(axis=-1)
    got = _fastwaves.wavelets(P, s, t, w, k, WL, x, y, c)
    np.testing.assert_allclose(got, exact, atol=2e-4 * w.sum())
    monkeypatch.setattr(_fastwaves, "AVAILABLE", False)
    plain = _fastwaves.wavelets(P, s, t, w, k, WL, x, y, c)
    np.testing.assert_allclose(got, plain, atol=1e-12 * w.sum())


def test_same_in_every_call():
    """Wherever the arrays happen to lie in memory: with the compiler free to
    order the sums, the last digits changed from call to call."""
    P, s, t, w = some_wavelets(700)
    x = np.linspace(-4e-5, 4e-5, 101)
    first = _fastwaves.wavelets(P, s, t, w, 10.0, WL, x, x)
    kept = []
    for n in range(40):
        kept.append(np.zeros(1 + 37 * n))  # moves what is allocated next
        again = _fastwaves.wavelets(P, s, t, w, 10.0, WL, x, x)
        assert np.array_equal(first, again)


def test_same_on_any_number_of_threads():
    if not _fastwaves.AVAILABLE:
        pytest.skip("needs Numba")
    numba = _fastwaves.numba
    system, before = mirror(0.15), numba.get_num_threads()
    results = []
    try:
        for threads in (1, min(3, before), before):
            numba.set_num_threads(threads)
            m = H.huygens_mtf(system, 1)
            results.append((m, H.huygens_psf(system, 1)))
    finally:
        numba.set_num_threads(before)
    assert results[0] == results[1] == results[2]


# -- colours -----------------------------------------------------------------


def test_lateral_colour_and_weights():
    """Two colours a known distance apart: the modulus of the sum of the
    turned OTFs, as from the pupil; and the PSF has two peaks."""
    system = plate_lens().model_copy(update={"wavelength_weights": [3.0, 1.0]})
    k = len(resolve_fields(system)[1]) - 1
    delta = plate_shift(C_LINE) - plate_shift(F_LINE)
    f = np.array([0.1, 0.3, 0.5, 0.8]) / delta * 1e-3
    m = H.huygens_mtf(system, k, f)
    other = mtf_curves(system, k, f)
    # what is left is the pupil method's linear map (test_against_the_pupils_mtf)
    np.testing.assert_allclose(m["tangential"], other["tangential"], atol=6e-3)
    np.testing.assert_allclose(m["sagittal"], other["sagittal"], atol=6e-3)
    one = mtf_curves(system.model_copy(update={"wavelengths": [F_LINE], "wavelength_weights": None}), k, f)
    assert np.abs(np.subtract(one["tangential"], m["tangential"])).max() > 0.15
    out = H.huygens_psf(system, k)
    assert out["centroid_mm"][1] == pytest.approx(0.25 * delta * 1e3, rel=0.05)


# -- agreement with the method that works from the pupil ---------------------


def with_the_pupils_assumptions(image, rings, x, y):
    """The Huygens sum of what optics.pupil assumes: the wavefront W on the
    reference sphere, directions linear in the stop, every part of the stop
    equally bright, plane waves. The PSF, all of its light being 1."""
    beam = image.reference
    f, lam = beam.field, beam.wavelength
    u, v, w = beam.nodes(rings)
    px, py = beam._pupil(u, v)
    W, ok, _ = rt.opd(beam.system, f.hx, f.hy, px, py, seq=beam.seq, fo=beam.fo, clip=False)
    assert ok.all()
    M = pp.pupil_matrix(beam.system, f.hx, f.hy, beam.seq, beam.fo, beam.na, f.vignetting)
    n = beam.seq.n_image
    s = np.zeros((3, w.size))
    s[:2] = beam.na / n * M @ np.array([px, py])
    U = _fastwaves.wavelets(np.zeros_like(s), s, -W / lam, w, 0.0, lam / n, x, y)
    # U is the transform of exp(2 pi i W) over the pupil's area in frequency
    _, _, ax, ay = beam._ellipse
    area = math.pi * ax * ay * abs(np.linalg.det(beam.na * M)) / lam**2
    return area * np.abs(U) ** 2 / w.sum()


LENSES = dict(all_lenses())
TOO_WIDE = "too wide for a Huygens sum"
#: Largest difference from the pupil's MTF with its assumptions put into the
#: Huygens sum: every ray passing (Hopkins), and with rays blocked (FFT of 256
#: samples across the pupil, whose edge is ragged).
SAME_ASSUMPTIONS = 1e-3
SAME_ASSUMPTIONS_BLOCKED = 2e-3


def pupil_comparison(lens_id, k) -> dict:
    """
    The Huygens MTF of a field at the reference wavelength against that from
    the pupil: "difference", the largest one of the two as they are, and
    "assumed", with the pupil method's two assumptions put into the Huygens sum.
    Or "left_out", why there is nothing to compare.
    """
    system = to_system(LENSES[lens_id])
    reference = system.analysis_settings.wavelength
    system = system.model_copy(update={"wavelengths": [reference], "wavelength_weights": None})
    try:
        image = H._Image.of(system, k, None)
    except ValueError as e:
        assert "No rays reach the image" in str(e), e
        return {"left_out": "no light"}
    beam, field = image.reference, image.reference.field
    fringes = (image.reach + image.airy) * image.finest
    f = np.linspace(0, 2 * beam.na / reference, 21)
    try:
        x, y, inner, outer = image.grid(1.1 * (image.finest + f.max()))
        waves, rings, _, _ = image.waves(outer, len(x))
        psf = image.psf(waves, x, y)
    except ValueError as e:
        assert TOO_WIDE in str(e), e
        return {"left_out": "too wide", "fringes": fringes}
    out = {"na": beam.na, "blocked": not beam.clear, "fringes": fringes}
    method = "auto" if beam.clear else "fft"
    r = polychromatic_otf(
        beam.system, f, field.hx, field.hy, field.azimuth, field.vignetting, method, 256
    )
    if not r["resolved"]:
        return {**out, "left_out": "unresolved"}
    assumed = with_the_pupils_assumptions(image, rings, x, y)
    angles = {"tangential": field.azimuth, "sagittal": field.azimuth + math.pi / 2}
    for key, values in (("difference", psf), ("assumed", assumed)):
        out[key] = max(
            float(
                np.abs(
                    np.abs(H._transform(x, y, values, image.centre, f, a, inner, outer)[0])
                    - np.abs(r[name])
                ).max()
            )
            for name, a in angles.items()
        )
    return out


COMPARED_FIELDS = [
    pytest.param(lens_id, k, id=f"{lens_id}-{k}")
    for lens_id, lens in LENSES.items()
    for k in range(len(resolve_fields(to_system(lens))[1]))
]


@pytest.mark.parametrize("lens_id, k", COMPARED_FIELDS)
def test_against_the_pupils_mtf(lens_id, k):
    """
    Over the corpus. With the two approximations of the pupil methods put into
    it the Huygens sum gives their MTF, so these alone make the difference
    between them. In a slow lens near the axis they do not matter, and the MTFs
    agree as they are.
    """
    r = pupil_comparison(lens_id, k)
    if "left_out" in r:
        if r["left_out"] == "no light":
            with pytest.raises(ValueError):
                mtf_curves(to_system(LENSES[lens_id]), k)
        else:  # not a small image, and not a sharp one
            assert r["fringes"] > (50 if r["left_out"] == "too wide" else 20)
        return
    assert r["assumed"] < (SAME_ASSUMPTIONS_BLOCKED if r["blocked"] else SAME_ASSUMPTIONS)
    if r["na"] < 0.1 and r["fringes"] < 3:
        assert r["difference"] < 1e-3


def test_blocked_rays():
    """Clear apertures that cut the pupil: the FFT on a fine grid agrees."""
    lens = LensData(
        surfaces=[
            LensSurface(thickness=0.2, is_stop=True, semi_diameter=0.02),
            LensSurface(radius=-1.0, conic=-1.0, material="MIRROR", semi_diameter=0.0205,
                        thickness=-0.5),
        ],
        object_distance=None, field_angle=math.radians(2.0),
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )  # fmt: skip
    system = to_system(lens)
    k = len(resolve_fields(system)[1]) - 1
    f = np.array([10.0, 40.0, 80.0, 120.0])
    m = H.huygens_mtf(system, k, f)
    assert 0.8 < m["pupil_passed"] < 0.95 and m["resolved"]
    fine = mtf_curves(system, k, f, method="fft", grid=256)
    for name in ("tangential", "sagittal"):
        np.testing.assert_allclose(m[name], fine[name], atol=4e-3)


# -- what cannot be calculated says so ---------------------------------------


def test_too_wide_an_image():
    system = paraboloid(0.4, defocus=2e-3)
    for work in (H.huygens_psf, H.huygens_mtf):
        with pytest.raises(ValueError, match=TOO_WIDE):
            work(system, 0)


def test_no_light():
    lens = LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=0.1, thickness=0.05,
                        is_stop=True, semi_diameter=0.005),
            LensSurface(thickness=0.002, semi_diameter=0.002, material="N-BK7"),
            LensSurface(thickness=0.05, semi_diameter=0.002),
        ],
        field_angle=math.radians(20), wavelengths=[WL], analysis_settings={"wavelength": WL},
    )  # fmt: skip
    system = to_system(lens)
    k = len(resolve_fields(system)[1]) - 1
    for work in (H.huygens_psf, H.huygens_mtf):
        with pytest.raises(ValueError, match="No rays reach the image"):
            work(system, k)


def test_afocal():
    lens = LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=0.1, thickness=0.15,
                        is_stop=True, semi_diameter=0.005),
            LensSurface(surface_type="paraxial", focal_length=0.05, thickness=0.05),
        ],
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )  # fmt: skip
    for work in (H.huygens_psf, H.huygens_mtf):
        with pytest.raises(ValueError, match="afocal"):
            work(to_system(lens), 0)


def test_bad_arguments():
    system = paraboloid(0.02)
    with pytest.raises(ValueError, match="does not exist"):
        H.huygens_mtf(system, 3)
    with pytest.raises(ValueError, match="from 0 up"):
        H.huygens_mtf(system, 0, [-1.0])
    with pytest.raises(ValueError, match="positive"):
        H.huygens_psf(system, 0, half_width_mm=0.0)
    with pytest.raises(ValueError, match="finite"):
        H.huygens_psf(system, 0, image_radius_mm=math.nan)


def test_chief_ray_that_cannot_be_traced(monkeypatch):
    """The PSF is then centred on the light, and says so."""
    good = H.huygens_mtf(paraboloid(0.02), 0)
    monkeypatch.setattr(H.Beam, "chief", lambda self: None)
    m = H.huygens_mtf(paraboloid(0.02), 0)
    assert any("chief ray" in w for w in m["warnings"])
    np.testing.assert_allclose(m["tangential"], good["tangential"], atol=1e-6)
    out = H.huygens_psf(paraboloid(0.02), 0)
    assert out["strehl"][0]["strehl"] is None and out["warnings"]


def test_too_few_rays_are_noticed(monkeypatch):
    """The estimate of the error is no smaller than the error."""
    system = paraboloid(0.02)
    cut = 2 * math.sin(0.02) / WL * 1e-3
    f = np.linspace(0, 1, 21) * cut
    monkeypatch.setattr(H, "_REFINEMENTS", 0)
    monkeypatch.setattr(H, "_RINGS", (4, 0.3))
    m = H.huygens_mtf(system, 0, f)
    worst = np.abs(np.subtract(m["tangential"], diffraction_limited_mtf(f / cut))).max()
    assert worst > 0.005
    assert not m["resolved"] and m["error"] > 0.5 * worst
    assert any("number of rays" in w for w in m["warnings"])


def test_a_pupil_beside_the_image_is_reported():
    """The stop's image 3 mm from a blur of a millimetre."""
    lens = LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=0.1, thickness=0.097),
            LensSurface(surface_type="paraxial", focal_length=1e3, thickness=0.003,
                        is_stop=True, semi_diameter=1.5e-5),
        ],
        wavelengths=[10e-6], analysis_settings={"wavelength": 10e-6},
    )  # fmt: skip
    m = H.huygens_mtf(to_system(lens), 0)
    assert m["exit_pupil_distance_mm"] == pytest.approx(3, rel=1e-3)
    assert any("exit pupil lies close" in w for w in m["warnings"])


# -- API and scripts ---------------------------------------------------------


def test_endpoints():
    client = TestClient(app)
    system = json.loads(paraboloid(0.02, tilt=0.3).model_dump_json())
    r = client.post(
        "/api/analyze/huygens-mtf",
        json={"system": system, "frequencies_mm": [0, 20], "image_radius_mm": -50},
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["tangential"][0] == pytest.approx(1) and 0 < out["tangential"][1] < 1
    assert out["incidence_deg"] == pytest.approx(math.degrees(0.3))
    assert out["pupil_method"]["largest_difference"] < 0.01 and out["warnings"] == []
    r = client.post("/api/analyze/huygens-psf", json={"system": system, "image_size": 33})
    assert r.status_code == 200, r.text
    assert np.shape(r.json()["psf"]) == (33, 33) and np.max(r.json()["psf"]) == 1
    # what cannot be calculated is a 400 with the reason
    wide = json.loads(paraboloid(0.4, defocus=2e-3).model_dump_json())
    for kind in ("mtf", "psf"):
        r = client.post(f"/api/analyze/huygens-{kind}", json={"system": wide})
        assert r.status_code == 400 and TOO_WIDE in r.text


def test_scripts():
    lens = ks.sample("phone-camera-us7535658")
    m = lens.huygens_mtf(0, [50.0])
    other = lens.mtf(0, [50.0])
    assert m["tangential"][0] == pytest.approx(other["tangential"][0], abs=0.02)
    assert lens.huygens_psf(0, image_size=17)["peak_strehl"] > 0.1
