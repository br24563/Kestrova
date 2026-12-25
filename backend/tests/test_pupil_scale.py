"""
The scale of diffraction off axis.

A frequency nu couples pupil points whose image-space direction cosines
differ by lambda nu. Off axis the pupil is foreshortened, so it spans fewer
direction cosines than on axis, and fewer along the field than across it.

The reference is exact geometry: a perfect thin lens in air with the stop
at the lens sends the ray from the pupil point (x, y) to the image point
Y = f tan(theta), with direction cosines (-x, Y - y, f) / distance. Its
wavefront error is zero, so its MTF is the diffraction limit of a circular
pupil at nu / (k nu_c), k being the direction cosines the pupil spans over
those it spans on axis.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from optics import diffraction as D
from optics import lens_data as ld
from optics import mtf_analysis as M
from optics import pupil as pp
from optics.fields import resolve_fields
from optics.models import (
    AnalysisSettings,
    ImagePlane,
    Object,
    OpticalSystem,
    ThinLens,
)
from tests.corpus import all_lenses

WL = 587.56e-9
F, A, THETA = 0.1, 0.01, math.radians(20.0)
FAR = 1.0e5
FRACTIONS = np.array([0.1, 0.3, 0.5])


def perfect_lens():
    return OpticalSystem(
        components=[
            ThinLens(id="L", position=0.0, focal_length=F, aperture_diameter=2 * A)
        ],
        wavelengths=[WL],
        object=Object(position=-FAR, height=FAR * math.tan(THETA)),
        image_plane=ImagePlane(position=F),
        analysis_settings=AnalysisSettings(wavelength=WL),
    )


def exact_scales():
    """(k_T, k_S) from the marginal rays' direction cosines."""
    y_image = F * math.tan(THETA)
    na = A / math.hypot(A, F)

    def cosines(x, y):
        d = math.sqrt(x * x + (y_image - y) ** 2 + F * F)
        return -x / d, (y_image - y) / d

    k_t = (cosines(0, -A)[1] - cosines(0, A)[1]) / (2 * na)
    k_s = (cosines(-A, 0)[0] - cosines(A, 0)[0]) / (2 * na)
    return k_t, k_s


def frequencies(system):
    return FRACTIONS * 2 * pp.image_space_na(system, WL) / WL


def test_exact_scales():
    assert exact_scales() == pytest.approx((0.832371262908, 0.940237267973), abs=1e-11)


def test_hopkins_matches_the_closed_form_off_axis():
    s = perfect_lens()
    k_t, k_s = exact_scales()
    h = M.hopkins_otf(s, frequencies(s), WL, field_y=1.0)
    limit = M.diffraction_limited_mtf
    np.testing.assert_allclose(
        np.abs(h["tangential"]), limit(FRACTIONS / k_t), atol=1e-9
    )
    np.testing.assert_allclose(
        np.abs(h["sagittal"]), limit(FRACTIONS / k_s), atol=1e-9
    )


def test_fft_matches_the_closed_form_off_axis():
    s = perfect_lens()
    k_t, k_s = exact_scales()
    g = M._fft_otf(s, frequencies(s), WL, 0.0, 1.0, 0.0, None, 128)
    limit = M.diffraction_limited_mtf
    np.testing.assert_allclose(
        np.abs(g["tangential"]), limit(FRACTIONS / k_t), atol=4e-3
    )
    np.testing.assert_allclose(
        np.abs(g["sagittal"]), limit(FRACTIONS / k_s), atol=4e-3
    )


@pytest.mark.parametrize("azimuth_deg", [90.0, 45.0, -120.0])
def test_mtf_does_not_depend_on_the_direction_of_the_field(azimuth_deg):
    s, a = perfect_lens(), math.radians(azimuth_deg)
    f = frequencies(s)
    along_y = M.hopkins_otf(s, f, WL, field_y=1.0)
    turned = M.hopkins_otf(
        s, f, WL, field_x=math.sin(a), field_y=math.cos(a), azimuth=a
    )
    for name in ("tangential", "sagittal"):
        np.testing.assert_allclose(
            np.abs(turned[name]), np.abs(along_y[name]), atol=1e-9
        )
    fft = M._fft_otf(s, f, WL, math.sin(a), math.cos(a), a, None, 128)
    for name in ("tangential", "sagittal"):
        np.testing.assert_allclose(np.abs(fft[name]), np.abs(along_y[name]), atol=6e-3)


def widths(res):
    """RMS half-width of the central lobe of a PSF along image x and y."""
    n = res.intensity.shape[0]
    i, j = np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2)
    X = res.basis[0, 0] * i + res.basis[0, 1] * j
    Y = res.basis[1, 0] * i + res.basis[1, 1] * j
    m = res.intensity > 0.3
    w = res.intensity[m]
    return (
        math.sqrt((w * X[m] ** 2).sum() / w.sum()),
        math.sqrt((w * Y[m] ** 2).sum() / w.sum()),
    )


def test_psf_is_wider_along_the_field():
    s = perfect_lens()
    k_t, k_s = exact_scales()
    wx, wy = widths(pp.psf(pp.wavefront_grid(s, 1.0, 64, WL), pad=16))
    assert wy / wx == pytest.approx(k_s / k_t, rel=5e-3)
    # turning the field by 45 degrees swaps x and y: equal widths there
    h = math.sqrt(0.5)
    diag = pp.psf(pp.wavefront_grid(s, h, 64, WL, field_x=h), pad=16)
    dx, dy = widths(diag)
    assert dx == pytest.approx(dy, rel=1e-6)
    assert dx**2 + dy**2 == pytest.approx(wx**2 + wy**2, rel=5e-3)


def test_on_axis_scale_is_one():
    g = pp.wavefront_grid(perfect_lens(), 0.0, 16, WL)
    # negative: the rays converge from the other side of the pupil
    np.testing.assert_allclose(g.pupil_map, -np.eye(2), atol=1e-12)


def test_edge_rays_the_lens_cannot_pass_use_a_smaller_pupil():
    # US 10,330,892 cannot pass its full pupil at the edge of its field
    from optics import lens_data as ld
    from optics import raytrace as rt
    from tests.corpus import build_lens, corpus_entries

    entry = {e["id"]: e for e in corpus_entries()}["us10330892-ex1"]
    s = ld.to_system(build_lens(entry))
    seq = rt.build_sequence(s)
    fo = rt.first_order(s, seq=seq)
    edge, _, _ = rt.trace_field_rays(
        s, 0.0, 1.0, [0.0, 0.0], [1.0, -1.0], seq=seq, fo=fo, clip=False
    )
    assert not edge.valid.all()
    m = pp.pupil_matrix(s, 0.0, 1.0, seq, fo, pp.image_space_na(s, seq=seq, fo=fo))
    assert np.isfinite(m).all() and -1.5 < m[1, 1] < -0.3


def test_radial_profile_uses_the_field_scale():
    s = perfect_lens()
    on = D.system_diffraction(s, 0.0, num_points=64)["encircled_energy"]
    off = D.system_diffraction(s, 1.0, num_points=64)["encircled_energy"]
    airy = D.AIRY_RADIUS * WL / pp.image_space_na(s, WL)
    # the same energy fraction needs a larger circle off axis
    assert np.interp(airy, off["r"], off["energy"]) < np.interp(
        airy, on["r"], on["energy"]
    )


def test_fft_mtf_does_not_depend_on_a_tilt_off_axis():
    """A tilt moves the image and leaves the MTF's modulus alone. Off axis
    the frequencies fall between the pupil's samples, where the tilt turns
    the OTF's phase quickly from one sample to the next."""
    s = perfect_lens()
    g = pp.wavefront_grid(s, 1.0, 64, WL)
    tilted = replace(g, W=g.W + WL * (6.3 * g.px + 9.7 * g.py))
    level, moved = pp.mtf(g), pp.mtf(tilted)
    np.testing.assert_allclose(moved.tangential, level.tangential, atol=0.005)
    np.testing.assert_allclose(moved.sagittal, level.sagittal, atol=0.005)


@pytest.mark.parametrize(
    "lens_id, index",
    [("us8154801-ex1-tele", 1), ("phone-camera-us7535658", 1), ("us7684127-ex1", 1)],
)
def test_fft_matches_hopkins_on_aberrated_fields(lens_id, index):
    """Real lenses with coma and several waves of aberration off axis, at the
    default grid: two independent methods."""
    system, fields = resolve_fields(ld.to_system(dict(all_lenses())[lens_id]))
    f = fields[index]
    wl = system.analysis_settings.wavelength
    one = system.model_copy(update={"wavelengths": [wl], "wavelength_weights": None})
    nu = np.linspace(0.03, 0.8, 9) * 2 * pp.image_space_na(system, wl) / wl
    fft, hopkins = (
        M.polychromatic_otf(one, nu, f.hx, f.hy, method=method)
        for method in ("fft", "hopkins")
    )
    assert fft["resolved"] and hopkins["resolved"]
    for direction in ("tangential", "sagittal"):
        np.testing.assert_allclose(
            np.abs(fft[direction]), np.abs(hopkins[direction]), atol=0.006
        )


@pytest.mark.parametrize("lens_id, index", [("us10330892-ex1", 1)])
def test_automatic_mtf_refines_a_grid_too_coarse_for_the_wavefront(lens_id, index):
    """Fields whose rays are partly blocked (so the FFT is used) and whose
    wavefront changes by over half a wave between the default grid's samples:
    the automatic method must sample them finely enough by itself."""
    system, fields = resolve_fields(ld.to_system(dict(all_lenses())[lens_id]))
    f = fields[index]
    nu = np.array([10e3, 20e3, 40e3])
    coarse, fine, auto = (
        M.polychromatic_otf(system, nu, f.hx, f.hy, method=method, grid=grid)
        for method, grid in (("fft", 64), ("fft", 512), ("auto", 64))
    )
    assert not coarse["resolved"] and fine["resolved"]
    assert auto["method"] == "fft" and auto["resolved"]
    for direction in ("tangential", "sagittal"):
        np.testing.assert_allclose(
            np.abs(auto[direction]), np.abs(fine[direction]), atol=0.01
        )
