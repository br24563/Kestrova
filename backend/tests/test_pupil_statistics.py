"""
RMS wavefront error and Strehl ratio (optics.pupil.pupil_statistics).

They are integrals over the pupil area by Gaussian quadrature, so they do
not depend on the grid a caller plots. A square grid approximates the
pupil's circular edge and gave a relative RMS error of 1e-2 or more. The
closed form of a defocused perfect lens is in test_scientific_validation.
"""

import math

import numpy as np
import pytest

from optics import diffraction, high_order, image_quality, illumination
from optics import lens_data as ld
from optics import merit
from optics import pupil as pp
from optics import raytrace as rt
from optics import wavefront
from optics.fields import gaussian_pupil, resolve_fields
from tests.corpus import all_lenses


@pytest.fixture(scope="module")
def lenses():
    ids = ("geiser-triplet", "petzval-kidger", "us4707085-ex1")
    table = dict(all_lenses())
    return {i: resolve_fields(ld.to_system(table[i])) for i in ids}


def dense(system, f, rings):
    """RMS (m, piston and tilt removed) and Strehl from a fixed, dense pupil
    sampling."""
    u, v, w = gaussian_pupil(rings)
    W, ok, _ = rt.opd(system, f.hx, f.hy, u, v)
    W, w = W[ok], w[ok] / w[ok].sum()
    lam = system.analysis_settings.wavelength
    u, v = u[ok], v[ok]
    A = np.stack([np.ones_like(u), u, v], axis=1)
    fit = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * W))
    rms = math.sqrt(w @ (W - A @ fit) ** 2)
    return rms, abs(w @ np.exp(2j * math.pi * W / lam)) ** 2


@pytest.mark.parametrize("lens, field, tol", [
    ("petzval-kidger", 0, 1e-8),
    ("geiser-triplet", 0, 1e-8),
    ("us4707085-ex1", 2, 1e-8),
    # surfaces block rays: the edge limits the accuracy
    ("geiser-triplet", 2, 2e-3),
    ("petzval-kidger", 2, 4e-3),
])
def test_converged(lenses, lens, field, tol):
    system, fields = lenses[lens]
    f = fields[field]
    s = pp.pupil_statistics(system, f.hy, field_x=f.hx)
    rms, strehl = dense(system, f, 120)
    assert s.rms == pytest.approx(rms, rel=tol)
    assert s.strehl == pytest.approx(strehl, abs=tol)


@pytest.mark.parametrize("lens", [i for i, _ in all_lenses()][::3])
def test_same_definition_as_the_merit_function(lens):
    """The optimizer's RMS wavefront error, on every field no ray fails."""
    system, fields = resolve_fields(ld.to_system(dict(all_lenses())[lens]))
    lam = system.wavelengths[0]
    seq = rt.build_sequence(system, lam)
    fo = rt.first_order(system, seq=seq)
    for f in fields:
        try:
            e, sw = merit._wavefront_errors(system, f, lam, seq, fo, 24, True)
        except ValueError:
            continue  # the chief ray cannot be traced
        if e.max() == merit._FAILED_WAVES or np.ptp(e) > 10:
            continue
        s = pp.pupil_statistics(system, f.hy, lam, field_x=f.hx,
                                vignetting=f.vignetting)
        assert s.rms / lam == pytest.approx(math.sqrt(np.sum((sw * e) ** 2)),
                                            rel=1e-5, abs=1e-9)


def test_results_do_not_depend_on_the_plotting_grid(lenses):
    system, _ = lenses["petzval-kidger"]
    s = pp.pupil_statistics(system, 0.0)
    for n in (11, 40):
        m = high_order.opd_map(system, n, 0.0)
        fan = high_order.opd_fan(system, n, 0.0, grid=n)
        w = wavefront.compute_wavefront_map(system, n, 0.0)
        z = wavefront.zernike_decompose(system, n, 11, 0.0)
        assert (m["opd_rms"], m["strehl_ratio"]) == (s.rms, s.strehl)
        assert (fan["opd_rms"], fan["strehl_ratio"]) == (s.rms, s.strehl)
        assert (w.opd_rms, w.strehl) == (s.rms, s.strehl)
        assert (z.rms_wavefront, z.strehl_ratio) == (s.rms, s.strehl)
        d = diffraction.system_diffraction(system, 0.0, n)
        assert (d["rms_wavefront"], d["strehl_ratio"]) == (s.rms, s.strehl)
        i = illumination.mtf_field_map(system, [20.0], 1, n)
        lam = system.analysis_settings.wavelength
        assert i["rms_wavefront_waves"] == [s.rms / lam]
        q = image_quality.field_psf(system, 0, grid=max(n, 16))
        assert q["strehl"][0]["strehl"] == pp.pupil_statistics(
            system, 0.0, system.wavelengths[0]).strehl
    check = diffraction.diffraction_limited_check(system, 0.0)
    assert (check["rms_wavefront"], check["strehl_ratio"]) == (s.rms, s.strehl)


def test_no_rays():
    # the field's pupil lies inside the hole of an obscured lens
    lens = ld.LensData(
        surfaces=[ld.LensSurface(
            surface_type="paraxial", focal_length=0.1, thickness=0.1,
            semi_diameter=0.01, obscuration_semi=0.004, is_stop=True)],
        object_distance=None, wavelengths=[550e-9],
        analysis_settings={"wavelength": 550e-9},
    )
    system = ld.to_system(lens)
    s = pp.pupil_statistics(system, vignetting=(0.8, 0.8, 0.8, 0.8))
    assert (s.rms, s.strehl) == (0.0, 0.0)
    assert pp.pupil_statistics(system).strehl == pytest.approx(1.0, abs=1e-9)
