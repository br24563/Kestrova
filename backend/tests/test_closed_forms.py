"""
Closed-form checks of lens prescriptions (ROADMAP.md, Phase A, A7).

Each expected value is written out here from a textbook formula or exact
geometry, never taken from the engine. The lenses are built as lens data
(the editor's prescription), so the checks cover the path a user's design
takes.

References:
- Thin lens in air with the stop at the lens: Welford, Aberrations of
  Optical Systems (1986), section 8.5 ("thin lens" Seidel sums):
      S_I   = (h^4 K^3 / 4) [ (n/(n-1))^2 + (n+2)/(n(n-1)^2) X^2
                              + 4(n+1)/(n(n-1)) X Y + (3n+2)/n Y^2 ]
      S_II  = -(h^2 K^2 H / 2) [ (n+1)/(n(n-1)) X + (2n+1)/n Y ]
      S_III = H^2 K,   S_IV = H^2 K / n,   S_V = 0
  with K the power, h the marginal ray height at the lens, H the Lagrange
  invariant, X = (c1 + c2)/(c1 - c2) the shape factor and
  Y = (u + u')/(u - u') the conjugate factor, u and u' the marginal ray
  slopes before and after the lens (u = -h/l, u' = -h/l').
- Plane-parallel plate of thickness t and index n in a converging beam
  (Welford, section 8.3): S_I = -t (n^2 - 1) u^4 / n^3, and with the chief
  ray slope ub, S_II = S_I (ub/u), S_III = S_I (ub/u)^2, S_IV = 0,
  S_V = S_I (ub/u)^3. Exactly, a ray at angle theta to the axis crosses
  it later by t (1 - cos(theta) / sqrt(n^2 - sin^2(theta))) (Snell's law
  at two parallel faces), t (1 - 1/n) paraxially.
- An ellipsoidal mirror images one focus onto the other without
  aberration at any aperture (the reflective property of the ellipse).
  For foci at distances d1 and d2 in front of the vertex: radius
  R = 2 d1 d2 / (d1 + d2), conic k = -e^2 with e = (d1 - d2)/(d1 + d2).
"""

import math

import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.lens_data import LensData, LensSurface
from optics.materials import model_glass_name
from optics.models import AnalysisSettings
from optics.seidel import seidel_analysis

D_LINE = 587.5618e-9
N = 1.5
GLASS = model_glass_name(N, 64.17)  # nd exactly 1.5 at the d line


def settings():
    return AnalysisSettings(
        num_rays=11,
        ray_types=["chief", "marginal", "fill"],
        aperture_fraction=1.0,
        wavelength=D_LINE,
    )


def system_of(lens: LensData):
    return ld.to_system(ld.resolve(lens))


# =============================================================================
# Thin lens: Welford's Seidel sums
# =============================================================================


def thin_lens(c1, c2, object_distance, h, field, t=1e-7):
    """A thin N = 1.5 lens with the stop at its first surface. ``field`` is
    the half-angle (rad) for an object at infinity, else the object height."""
    return LensData(
        surfaces=[
            LensSurface(
                is_stop=True,
                radius=1.0 / c1 if c1 else 0.0,
                thickness=t,
                material=GLASS,
            ),
            LensSurface(radius=1.0 / c2 if c2 else 0.0, thickness=0.1),
        ],
        object_distance=object_distance,
        field_angle=field if object_distance is None else 0.0,
        object_height=field if object_distance is not None else 0.0,
        entrance_pupil_diameter=2 * h,
        wavelengths=[D_LINE],
        analysis_settings=settings(),
    )


def welford_thin_lens(c1, c2, object_distance, h, H):
    n = N
    K = (n - 1.0) * (c1 - c2)
    X = (c1 + c2) / (c1 - c2)
    if object_distance is None:
        u = 0.0
        u_after = -h * K
    else:
        l = -object_distance
        u = -h / l
        l_after = 1.0 / (1.0 / l + K)
        u_after = -h / l_after
    Y = (u + u_after) / (u - u_after)
    S1 = (h**4 * K**3 / 4.0) * (
        (n / (n - 1.0)) ** 2
        + (n + 2.0) / (n * (n - 1.0) ** 2) * X**2
        + 4.0 * (n + 1.0) / (n * (n - 1.0)) * X * Y
        + (3.0 * n + 2.0) / n * Y**2
    )
    S2 = -(h**2 * K**2 * H / 2.0) * (
        (n + 1.0) / (n * (n - 1.0)) * X + (2.0 * n + 1.0) / n * Y
    )
    return {"S1": S1, "S2": S2, "S3": H**2 * K, "S4": H**2 * K / n, "S5": 0.0}


# (c1, c2) in 1/m: bendings from meniscus to meniscus, f about 100 mm
BENDINGS = [(20.0, 0.0), (10.0, -10.0), (0.0, -20.0), (30.0, 10.0), (-5.0, -25.0)]
# None: object at infinity; else the object distance (m)
CONJUGATES = [None, 0.4, 0.2]


class TestThinLensSeidelSums:
    @pytest.mark.parametrize("c1, c2", BENDINGS)
    @pytest.mark.parametrize("object_distance", CONJUGATES)
    def test_sums_match_welford(self, c1, c2, object_distance):
        h = 0.005
        field = 1e-4 if object_distance is None else 1e-5
        system = system_of(thin_lens(c1, c2, object_distance, h, field))
        fo = rt.first_order(system)
        got = seidel_analysis(system)["seidel_sums"]

        # Welford's H = n (u yb - ub y) at the lens, where the chief ray
        # crosses the axis (yb = 0): H = -ub h, ub the chief ray's slope in
        # object space. An object of height eta above the axis at distance d
        # sends the chief ray down, ub = -eta/d. Kestrova's positive field
        # angle images above the axis (object below), ub = +angle.
        if object_distance is None:
            assert fo.image_height > 0
            ub = field
        else:
            ub = -field / object_distance
        H = -ub * h
        # the engine's own invariant is defined with the opposite sign
        assert fo.lagrange_invariant == pytest.approx(-H, rel=1e-6)
        want = welford_thin_lens(c1, c2, object_distance, h, H)

        scale = abs(want["S1"]) + abs(want["S3"])  # for sums that pass zero
        for key in ("S1", "S2", "S3", "S4"):
            assert got[key] == pytest.approx(want[key], rel=1e-5, abs=1e-6 * scale), key
        assert abs(got["S5"]) < 1e-6 * scale


# =============================================================================
# Plane-parallel plate
# =============================================================================


def plate_behind_ideal_lens(f=0.1, h=0.03, t=0.02, field=0.0):
    """An ideal (aberration-free) lens with the stop at it, then a plate of
    index N in the converging beam."""
    return LensData(
        surfaces=[
            LensSurface(
                surface_type="paraxial",
                focal_length=f,
                is_stop=True,
                thickness=0.03,
            ),
            LensSurface(radius=0.0, thickness=t, material=GLASS),
            LensSurface(radius=0.0, thickness=0.05),
        ],
        object_distance=None,
        field_angle=field,
        entrance_pupil_diameter=2 * h,
        wavelengths=[D_LINE],
        analysis_settings=settings(),
    )


class TestPlate:
    def test_paraxial_focus_shift(self):
        f, t = 0.1, 0.02
        fo0 = rt.first_order(system_of(plate_behind_ideal_lens(f=f, t=1e-12)))
        fo = rt.first_order(system_of(plate_behind_ideal_lens(f=f, t=t)))
        assert fo.image_z - fo0.image_z == pytest.approx(t * (1 - 1 / N), rel=1e-9)

    @pytest.mark.parametrize("h", [0.005, 0.02, 0.04])
    def test_exact_marginal_focus(self, h):
        """The real marginal ray's focus lies beyond the paraxial focus by
        t (1/n - cos(theta) / sqrt(n^2 - sin^2(theta))), theta its angle."""
        f, t = 0.1, 0.02
        theta = math.atan(h / f)
        want = t * (1 / N - math.cos(theta) / math.sqrt(N**2 - math.sin(theta) ** 2))
        real = seidel_analysis(system_of(plate_behind_ideal_lens(f=f, h=h, t=t)))
        # positive: the over-corrected plate puts the marginal focus beyond
        # the paraxial one, along the direction of travel
        assert real["real"]["longitudinal_spherical"] == pytest.approx(want, rel=1e-9)

    def test_seidel_sums(self):
        f, h, t, field = 0.1, 0.01, 0.02, 1e-3
        sums = seidel_analysis(
            system_of(plate_behind_ideal_lens(f=f, h=h, t=t, field=field))
        )["seidel_sums"]
        u = -h / f  # marginal slope after the ideal lens
        # the chief ray crosses the ideal lens undeviated; Kestrova's
        # positive field angle gives it slope +angle (see the thin lens)
        ub = field
        S1 = -t * (N**2 - 1) * u**4 / N**3
        r = ub / u
        assert sums["S1"] == pytest.approx(S1, rel=1e-9)
        assert sums["S2"] == pytest.approx(S1 * r, rel=1e-9)
        assert sums["S3"] == pytest.approx(S1 * r**2, rel=1e-9)
        assert abs(sums["S4"]) < 1e-12 * abs(S1)
        assert sums["S5"] == pytest.approx(S1 * r**3, rel=1e-9)


# =============================================================================
# Ellipsoidal mirror: focus to focus
# =============================================================================


def ellipsoid(d1, d2, h, conic=None):
    R = 2 * d1 * d2 / (d1 + d2)
    e = (d1 - d2) / (d1 + d2)
    return LensData(
        surfaces=[
            LensSurface(
                is_stop=True,
                radius=-R,  # concave toward the object
                conic=-(e**2) if conic is None else conic,
                thickness=-d2,
                material="MIRROR",
            )
        ],
        object_distance=d1,
        object_height=1e-6,
        entrance_pupil_diameter=2 * h,
        wavelengths=[D_LINE],
        analysis_settings=settings(),
    )


class TestEllipsoidalMirror:
    @pytest.mark.parametrize("d1, d2", [(0.5, 0.25), (0.3, 1.2), (0.4, 0.4)])
    def test_images_focus_to_focus(self, d1, d2):
        fo = rt.first_order(system_of(ellipsoid(d1, d2, 0.01)))
        # the image lies d2 in front of the vertex (the mirror is at z = 0)
        assert fo.image_z == pytest.approx(-d2, rel=1e-9)

    @pytest.mark.parametrize("d1, d2", [(0.5, 0.25), (0.3, 1.2)])
    def test_no_spherical_aberration_at_any_aperture(self, d1, d2):
        h = 0.3 * min(d1, d2)  # a fast mirror: NA about 0.3
        exact = seidel_analysis(system_of(ellipsoid(d1, d2, h)))["real"]
        assert abs(exact["transverse_spherical"]) < 1e-12
        # the sphere of the same radius is far from perfect
        sphere = seidel_analysis(system_of(ellipsoid(d1, d2, h, conic=0.0)))["real"]
        assert abs(sphere["transverse_spherical"]) > 1e-5
