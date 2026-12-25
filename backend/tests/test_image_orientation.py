"""
Which way up the diffraction image is, and lateral colour in the
polychromatic MTF.

- The centroid of a point image is where its rays land on average, whether
  it is computed by rays or by diffraction (the wavefront's mean gradient),
  so the PSF must lie on the same side of the chief ray as the spot.
- The OTF is the Fourier transform of the PSF, exp(+2 pi i nu . r) here, so
  its phase at a low frequency is 2 pi nu times that centroid.
- Behind a plane-parallel plate a converging beam at the angle theta lands
  t (tan theta - tan theta') lower, sin theta' = sin theta / n, by a
  different amount in each colour. Two images Delta apart have
  |OTF| = |sum of w_i M_i exp(2 pi i nu y_i)|, which is zero near
  nu = 1 / (2 Delta) for equal weights, however sharp each colour is.
"""

import math

import numpy as np
import pytest

from optics import image_quality as iq
from optics import lens_data as ld
from optics import mtf_analysis as M
from optics import pupil as pp
from optics import raytrace as rt
from optics.fields import _image_local, gaussian_pupil, resolve_fields
from optics.lens_data import LensData, LensSurface
from optics.materials import C_LINE, F_LINE, refractive_index

WL = 587.56e-9


def mirror(field_deg=0.15):
    """f/5 paraboloid with the stop at the mirror: pure coma off axis."""
    return ld.to_system(LensData(
        surfaces=[LensSurface(radius=-1.0, conic=-1.0, material="MIRROR",
                              is_stop=True, semi_diameter=0.05, thickness=-0.5)],
        object_distance=None, field_angle=math.radians(field_deg),
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    ))


def relay():
    """The mirror's image relayed 1:-1 by a perfect lens, which turns both
    the image and the pupil's side of it round."""
    return ld.to_system(LensData(
        surfaces=[
            LensSurface(radius=-1.0, conic=-1.0, material="MIRROR",
                        is_stop=True, semi_diameter=0.05, thickness=-0.5 - 0.2),
            LensSurface(surface_type="paraxial", focal_length=0.1, thickness=-0.2),
        ],
        object_distance=None, field_angle=math.radians(0.15),
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    ))


def ray_centroid(system, f, wl):
    """Mean landing point of the pupil's rays, from the chief ray's."""
    u, v, w = gaussian_pupil(20)
    b, seq, _ = rt.trace_field_rays(system, f.hx, f.hy, np.r_[0.0, u], np.r_[0.0, v], wl)
    assert b.valid.all()
    p = _image_local(seq, b)[:, :2]
    return w @ p[1:] - p[0]


@pytest.mark.parametrize("make", [mirror, relay])
def test_the_psf_lies_where_the_rays_do(make):
    system, fields = resolve_fields(make())
    f = fields[-1]
    rays = ray_centroid(system, f, WL)
    res = pp.psf(pp.wavefront_grid(system, f.hy, 256, WL), pad=4)
    assert np.all(np.diff(res.x) > 0) and np.all(np.diff(res.y) > 0)
    X, Y = res.points()
    share = res.intensity / res.intensity.sum()
    assert abs(rays[1]) > 1e-6
    assert float((share * Y).sum()) == pytest.approx(rays[1], rel=0.05)
    assert float((share * X).sum()) == pytest.approx(0.0, abs=1e-9)


def test_mirror_and_relay_are_opposite_ways_up():
    """The two cases above cover both signs."""
    centroids = []
    for make in (mirror, relay):
        system, fields = resolve_fields(make())
        centroids.append(ray_centroid(system, fields[-1], WL)[1])
    assert centroids[0] * centroids[1] < 0


@pytest.mark.parametrize("make", [mirror, relay])
@pytest.mark.parametrize("method", ["hopkins", "fft"])
def test_the_otf_phase_points_to_the_centroid(make, method):
    system, fields = resolve_fields(make())
    f = fields[-1]
    y = ray_centroid(system, f, WL)[1]
    nu = np.array([500.0, 1000.0])  # cycles/m: far below the cutoff
    otf = M.polychromatic_otf(system, nu, f.hx, f.hy, method=method, grid=128)
    np.testing.assert_allclose(
        np.angle(otf["tangential"]), 2 * math.pi * nu * y, rtol=0.03
    )
    np.testing.assert_allclose(np.angle(otf["sagittal"]), 0.0, atol=1e-6)


PLATE, GLASS, THETA = 10e-3, "N-SF6", math.radians(20.0)


def plate_lens(wavelengths=(F_LINE, C_LINE)):
    """A perfect f/50 lens, then a thick plate of a dispersive glass."""
    focal = 0.1
    behind = focal - 0.02 - PLATE / refractive_index(GLASS, WL)
    return ld.to_system(LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=focal, is_stop=True,
                        semi_diameter=1e-3, thickness=0.02),
            LensSurface(material=GLASS, thickness=PLATE),
            LensSurface(thickness=behind),
        ],
        object_distance=None, field_angle=THETA,
        wavelengths=list(wavelengths), analysis_settings={"wavelength": F_LINE},
    ))


def plate_shift(wl):
    """How much lower the plate sends the chief ray, less a constant."""
    inside = math.asin(math.sin(THETA) / refractive_index(GLASS, wl))
    return PLATE * math.tan(inside)


@pytest.mark.parametrize("method", ["hopkins", "fft"])
def test_polychromatic_mtf_has_lateral_colour(method):
    system, fields = resolve_fields(plate_lens())
    f = fields[-1]
    delta = plate_shift(C_LINE) - plate_shift(F_LINE)
    assert delta == pytest.approx(33e-6, rel=0.1)
    nu = np.array([0.2, 0.5, 0.8]) / delta
    # each colour alone, about its own chief ray
    if method == "hopkins":
        each = [M.hopkins_otf(system, nu, wl, f.hx, f.hy) for wl in (F_LINE, C_LINE)]
    else:
        each = [
            M._fft_otf(system, nu, wl, f.hx, f.hy, 0.0, f.vignetting, 64)
            for wl in (F_LINE, C_LINE)
        ]
    both = M.polychromatic_otf(system, nu, f.hx, f.hy, method=method)
    turn = np.exp(2j * math.pi * nu * delta)
    expected = 0.5 * (each[0]["tangential"] + turn * each[1]["tangential"])
    np.testing.assert_allclose(both["tangential"], expected, atol=1e-9)
    # equal and opposite at half a period: what is left is the difference
    # of the two colours' own MTFs
    assert abs(both["tangential"][1]) < 0.1 < abs(each[0]["tangential"][1])
    # across the field there is no lateral colour
    np.testing.assert_allclose(
        both["sagittal"], 0.5 * (each[0]["sagittal"] + each[1]["sagittal"]), atol=1e-9
    )


def test_lateral_colour_lies_along_the_field():
    """The same lens with its field turned by 60 degrees."""
    s = plate_lens()
    system, fields = resolve_fields(s)
    a = math.radians(60.0)
    nu = np.array([5e3, 15e3])
    up = M.polychromatic_otf(system, nu, 0.0, 1.0, 0.0)
    turned = M.polychromatic_otf(system, nu, math.sin(a), math.cos(a), a)
    for name in ("tangential", "sagittal"):
        np.testing.assert_allclose(turned[name], up[name], atol=1e-7)


def test_mtf_is_the_transform_of_the_displayed_psf():
    """The polychromatic PSF and MTF are the same image: a lens with coma
    and lateral colour together, whose sign relative to each other matters."""
    from tests.corpus import all_lenses

    s = ld.to_system(dict(all_lenses())["geiser-triplet"])
    system, fields = resolve_fields(s)
    f = fields[1]
    p = iq.field_psf(s, 1, grid=128, image_size=257)
    axis = np.array(p["axis_mm"])
    line = np.array(p["psf"]).sum(axis=1)  # along x: the spread along y
    nu = np.array([10.0, 20.0, 40.0])
    transform = np.exp(2j * math.pi * np.outer(nu, axis)) @ (line / line.sum())
    otf = M.polychromatic_otf(system, nu * 1e3, f.hx, f.hy, f.azimuth, f.vignetting)
    np.testing.assert_allclose(transform, otf["tangential"], atol=0.02)
