"""
Real-ray aberration diagnostics (optics.high_order) against closed forms.

A concave spherical mirror of radius R with the stop at its centre of
curvature has exact answers for all of them:

- a ray parallel to the axis at height h meets the mirror at an angle t with
  sin t = h / R and crosses the axis R / (2 cos t) from the centre, so its
  error in the paraxial focal plane is (R / (2 cos t) - R / 2) tan 2t;
- every chief ray passes through the centre, so by symmetry the image lies
  on a sphere of radius R / 2 about it, with no astigmatism, and distortion
  is zero in the plane where the image height is f tan(field);
- its wavefront error at the paraxial focus is h^4 / (4 R^3) to fourth
  order in h (e.g. W. J. Smith, Modern Optical Engineering).
"""

import math

import numpy as np
import pytest

from optics import high_order as ho
from optics import lens_data as ld
from optics import pupil as pp
from optics import raytrace as rt
from tests.test_mtf_analysis import WL, parabola

R = 1.0


def mirror(h, angle=0.0, defocus=0.0):
    """Spherical mirror, beam semi-diameter h, stop at the centre of
    curvature, image ``defocus`` past the paraxial focus."""
    return ld.to_system(ld.LensData(
        surfaces=[
            ld.LensSurface(radius=0.0, thickness=R, is_stop=True),
            ld.LensSurface(radius=-R, thickness=-(R / 2 + defocus), material="MIRROR"),
        ],
        entrance_pupil_diameter=2 * h,
        field_angle=angle,
        wavelengths=[WL],
    ))


def test_ray_fans_of_a_spherical_mirror():
    h = 0.2
    fan = ho.ray_fan(mirror(h), num_rays=11, field_fraction=0.0)
    p = np.array(fan["pupil_x"])
    t = np.arcsin(p * h / R)
    exact = (R / (2 * np.cos(t)) - R / 2) * np.tan(2 * t)
    tangential = np.array(fan["transverse_t"])
    assert np.max(np.abs(exact)) > 1e-3  # a large error to compare
    sign = np.sign(tangential[-1] * exact[-1])
    np.testing.assert_allclose(sign * tangential, exact, atol=1e-13)
    np.testing.assert_allclose(fan["transverse_s"], tangential, atol=1e-13)
    np.testing.assert_allclose(fan["transverse_s_y"], 0.0, atol=1e-13)
    assert all(fan["valid_t"]) and all(fan["valid_s"])


def test_field_curves_of_a_spherical_mirror():
    angle = 0.2
    c = ho.field_curves(mirror(0.01, angle), num_fields=6)
    # field fractions are of the object height, i.e. of tan(angle)
    field = np.arctan(np.array(c["field_fractions"]) * math.tan(angle))
    sag = R / 2 * (1 - np.cos(field))
    # the image sphere is centred on the stop, which the reflected light
    # travels towards: off axis it focuses past the paraxial plane
    np.testing.assert_allclose(c["tangential_focus"], sag, atol=2e-8)
    np.testing.assert_allclose(c["sagittal_focus"], sag, atol=2e-8)
    np.testing.assert_allclose(c["astigmatism"], 0.0, atol=2e-8)
    np.testing.assert_allclose(c["distortion"], 0.0, atol=1e-12)
    # the Petzval surface: the paraboloid that osculates that sphere
    np.testing.assert_allclose(
        c["petzval"], (R / 2) * np.tan(field) ** 2 / 2, atol=1e-12)


def test_opd_of_a_spherical_mirror():
    h = 0.02
    W040 = h**4 / (4 * R**3)
    fan = ho.opd_fan(mirror(h), num_rays=11, field_fraction=0.0)
    p = np.array(fan["pupil"])
    for cut in ("opd_t", "opd_s"):
        np.testing.assert_allclose(np.abs(fan[cut]), W040 * p**4, atol=2e-3 * W040)
    m = ho.opd_map(mirror(h), num_rays=21, field_fraction=0.0)
    x, y = np.meshgrid(m["pupil_x"], m["pupil_y"])
    W = np.array(m["opd"], dtype=float)
    inside = np.isfinite(W)
    assert inside.sum() > 250 and not inside[0, 0]
    np.testing.assert_allclose(
        np.abs(W - W[10, 10])[inside], (W040 * (x**2 + y**2) ** 2)[inside],
        atol=2e-3 * W040)
    # the variance of r^4 over the disk is 1/5 - 1/9
    assert m["opd_rms"] == pytest.approx(W040 * math.sqrt(4 / 45), rel=2e-3)


def test_zernike_coefficients_of_a_spherical_mirror():
    # r^4 = Z11 / (6 sqrt 5) + Z4 / (2 sqrt 3) + 1/3 (Noll)
    h = 0.02
    W040 = h**4 / (4 * R**3)
    z = ho.zernike_from_rays(mirror(h), num_zernike=16, field_fraction=0.0)
    c = np.abs(z["coefficients"])
    assert len(z["zernike_names"]) == c.size == 16
    assert c[10] == pytest.approx(W040 / (6 * math.sqrt(5)), rel=5e-3)
    assert c[3] == pytest.approx(W040 / (2 * math.sqrt(3)), rel=5e-3)
    others = np.delete(c, [0, 3, 10])
    assert others.max() < 1e-3 * W040
    assert z["fit_residual_rms"] < 1e-3 * W040


def test_through_focus_mtf_peaks_at_the_focus():
    # a paraboloid is perfect on axis; its image plane is moved off focus
    system = parabola()
    fo = rt.first_order(system)
    shift = 20e-6
    moved = system.model_copy(update={"image_plane": system.image_plane.model_copy(
        update={"position": fo.image_z + shift * rt.build_sequence(system).image_direction})})
    r = ho.through_focus_mtf(moved, defocus_range=(-60e-6, 60e-6), num_points=13,
                             spatial_frequency=50.0)
    assert r["best_focus"] == pytest.approx(-shift, abs=1e-9)
    s = 50e3 * WL / (2 * pp.image_space_na(system, WL))
    perfect = 2 / math.pi * (math.acos(s) - s * math.sqrt(1 - s * s))
    assert r["best_mtf"] == pytest.approx(perfect, abs=5e-3)
    k = r["defocus"].index(r["best_focus"])
    assert r["mtf"][k - 2] == pytest.approx(r["mtf"][k + 2], abs=2e-3)


def test_field_extent():
    angle = 0.2
    assert ho.field_extent(mirror(0.01, angle)) == {
        "field_max": pytest.approx(math.degrees(angle)), "field_unit": "deg"}


def test_an_image_at_infinity_is_refused():
    ho.require_finite_image(mirror(0.01))
    # a source at the focus of a mirror is collimated
    collimator = ld.to_system(ld.LensData(
        surfaces=[ld.LensSurface(radius=-R, thickness=-R, material="MIRROR",
                                 is_stop=True, semi_diameter=0.01)],
        object_distance=R / 2, wavelengths=[WL]))
    with pytest.raises(ValueError, match="infinity"):
        ho.require_finite_image(collimator)
