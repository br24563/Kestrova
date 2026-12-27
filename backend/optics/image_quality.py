"""
Image quality per field: the polychromatic diffraction PSF with encircled
and ensquared energy, and the standard field plots (distortion, F-theta
distortion, lateral colour and relative illumination), and the distortion
grid.

PSF: for each wavelength, the FFT PSF of the real-ray pupil function
(:func:`optics.pupil.psf`) within the field's vignetted pupil, centred on
that wavelength's chief ray. The wavelengths are resampled onto one grid,
shifted by their chief-ray positions relative to the reference wavelength
(lateral colour), each normalised to unit energy and weighted. Energies and
the centroid are measured on each wavelength's native FFT grid (the
resampled image is for display only). The diffraction-limited
encircled energy of a circular pupil is 1 - J0(v)^2 - J1(v)^2,
v = 2 pi NA' r / lambda (Rayleigh), weighted over the wavelengths.

Field plots are measured in the reference wavelength's paraxial image plane
along the field's y direction:

- distortion = (y_real - y_paraxial) / y_paraxial of the reference chief ray;
- F-theta distortion (object at infinity) = (y_real - f theta) / (f theta),
  f the effective focal length, theta the field angle;
- lateral colour = chief-ray height at each wavelength minus the reference.

The distortion grid (:func:`distortion_grid`) measures distortion over the
whole field, on a square grid of ideal image points in the same plane.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import j0, j1

from . import pupil as pp
from . import raytrace as rt
from .field_angles import WIDE_FIELD, relative_angle
from .diffraction import AIRY_RADIUS
from .fields import resolve_fields, wavelength_weights
from .illumination import relative_illumination
from .models import ImagePlane, OpticalSystem


def diffraction_limited_ee(radius, na: float, wavelength: float) -> np.ndarray:
    """Encircled energy of an aberration-free circular pupil (Rayleigh)."""
    v = 2.0 * math.pi * na * np.asarray(radius, dtype=float) / wavelength
    return np.clip(1.0 - j0(v) ** 2 - j1(v) ** 2, 0.0, 1.0)


def _chief_image(system, hx, hy, wavelength, seq=None, fo=None):
    """Chief-ray image point (image-plane local x, y) at a wavelength."""
    if seq is None:
        seq = rt.build_sequence(system, wavelength)
    if fo is None:
        fo = rt.first_order(system, seq=seq)
    b, _, _ = rt.trace_field_rays(
        system, hx, hy, np.array([0.0]), np.array([0.0]), seq=seq, fo=fo, clip=False
    )
    if not b.valid[0]:
        raise ValueError("The chief ray cannot be traced for this field")
    local = rt._to_local(seq.image_origin, seq.image_rotation, b.image, b.directions)[0]
    return float(local[0, 0]), float(local[0, 1])


def field_psf(
    system: OpticalSystem,
    index: int = 0,
    grid: int = 64,
    pad: int = 8,
    image_size: int = 65,
    extent_airy: Optional[float] = None,
    energy_points: int = 60,
) -> dict:
    """
    Polychromatic PSF of one field-table entry on an image_size^2 grid about
    the reference chief ray, with encircled and ensquared energy curves.

    The view spans +-extent_airy Airy radii (0.6098 lambda_ref / NA'); by
    default it fits the energy: 1.3 x the 95 % encircled-energy radius, at
    least 8 Airy radii, at most the FFT window. ``exceeds_window`` reports
    a PSF wider than the diffraction calculation's window (over 1 % of the
    energy in its outer band, where the periodic FFT wraps around): the
    image is then aberration-limited and the spot diagram describes it.
    """
    tracing, fields = resolve_fields(system)
    if not 0 <= index < len(fields):
        raise ValueError(f"Field {index} does not exist ({len(fields)} fields)")
    f = fields[index]
    weights = wavelength_weights(system)
    lam_ref = system.analysis_settings.wavelength
    na_ref = pp.image_space_na(tracing, lam_ref)
    airy = AIRY_RADIUS * lam_ref / na_ref
    ref_x, ref_y = _chief_image(tracing, f.hx, f.hy, lam_ref)

    # pass 1: each wavelength's PSF on its native grid, unit energy
    waves = []
    strehls, dl_ee_terms = [], []
    window, edge_energy = np.inf, 0.0
    for wl, w in zip(system.wavelengths, weights):
        g = pp.wavefront_grid(
            tracing, f.hy, grid, wl, field_x=f.hx, vignetting=f.vignetting
        )
        res = pp.psf(g, pad=pad)
        stats = pp.pupil_statistics(
            tracing, f.hy, wl, field_x=f.hx, vignetting=f.vignetting
        )
        strehls.append({"wavelength": wl, "strehl": stats.strehl})
        dl_ee_terms.append((w, g.na_image, wl))
        cx_w, cy_w = _chief_image(tracing, f.hx, f.hy, wl)
        n = res.intensity.shape[0]
        frac = res.intensity / res.intensity.sum()
        k = np.abs(np.arange(n) - n // 2)
        band = np.maximum(k[:, None], k[None, :]) > 0.4 * n
        edge_energy += w * float(frac[band].sum())
        window = min(window, res.window)
        dx, dy = cx_w - ref_x, cy_w - ref_y
        NX, NY = res.points()
        waves.append(
            (w, res, dx, dy, (NX + dx).ravel(), (NY + dy).ravel(), frac.ravel())
        )

    # centroid and energies on the native grids (energy-conserving)
    cx = sum(w * float((fr * x).sum()) for w, _, _, _, x, _, fr in waves)
    cy = sum(w * float((fr * y).sum()) for w, _, _, _, _, y, fr in waves)

    def energies(radii):
        enc = np.zeros(radii.size)
        sq = np.zeros(radii.size)
        for w, _, _, _, x, y, fr in waves:
            R = np.hypot(x - cx, y - cy)
            S = np.maximum(np.abs(x - cx), np.abs(y - cy))
            o_r, o_s = np.argsort(R), np.argsort(S)
            enc += w * np.interp(radii, R[o_r], np.cumsum(fr[o_r]), left=0.0)
            sq += w * np.interp(radii, S[o_s], np.cumsum(fr[o_s]), left=0.0)
        return enc, sq

    if extent_airy is not None:
        half = extent_airy * airy
    else:
        probe = np.linspace(0.0, window, 400)
        enc_probe, _ = energies(probe)
        r95 = (
            float(np.interp(0.95, enc_probe, probe))
            if enc_probe[-1] >= 0.95
            else window
        )
        half = min(max(8.0 * airy, 1.3 * r95), window)

    # pass 2: the display image (resampled, for viewing only) and curves
    axis = np.linspace(-half, half, int(image_size))
    X, Y = np.meshgrid(axis, axis)
    total = np.zeros(X.shape)
    for w, res, dx, dy, _, _, _ in waves:
        n = res.intensity.shape[0]
        inv = np.linalg.inv(res.basis)
        col = inv[0, 0] * (X - dx) + inv[0, 1] * (Y - dy) + n // 2
        row = inv[1, 0] * (X - dx) + inv[1, 1] * (Y - dy) + n // 2
        sampled = map_coordinates(res.intensity, [row, col], order=1, cval=0.0)
        total += w * sampled / (res.intensity.sum() * res.cell_area)
    r_axis = np.linspace(0.0, half, int(energy_points))
    encircled, ensquared = energies(r_axis)
    limit = sum(w * diffraction_limited_ee(r_axis, na, wl) for w, na, wl in dl_ee_terms)
    peak = total.max()

    def radius_at(fraction: float) -> Optional[float]:
        if encircled[-1] < fraction:
            return None
        return float(np.interp(fraction, encircled, r_axis))

    r80 = radius_at(0.8)
    return {
        "field": index,
        "axis_mm": (axis * 1e3).tolist(),
        "psf": (total / peak if peak > 0 else total).tolist(),  # peak = 1
        "centroid_mm": [cx * 1e3, cy * 1e3],
        "radius_mm": (r_axis * 1e3).tolist(),
        "encircled": encircled.tolist(),
        "ensquared": ensquared.tolist(),
        "diffraction_limited_encircled": np.asarray(limit).tolist(),
        "radius_80_mm": None if r80 is None else r80 * 1e3,
        "airy_radius_mm": airy * 1e3,
        "strehl": strehls,
        "energy_total": float(sum(w * float(fr.sum()) for w, *_, fr in waves)),
        "window_mm": window * 1e3,
        "exceeds_window": bool(edge_energy > 0.01),
    }


def field_plots(system: OpticalSystem, points: int = 11) -> dict:
    """Distortion, F-theta distortion, lateral colour and relative
    illumination from the axis to the full field (y direction). A field of 90
    degrees or more has no paraxial image: ``distortion`` is then the F-theta
    distortion too (``distortion_reference``)."""
    lam_ref = system.analysis_settings.wavelength
    seq0 = rt.build_sequence(system, lam_ref)
    fo0 = rt.first_order(system, seq=seq0)
    if not math.isfinite(fo0.image_z):
        raise ValueError("Image is at infinity: image-plane field plots are undefined")
    s = system.model_copy(update={"image_plane": ImagePlane(position=fo0.image_z)})
    seq = rt.build_sequence(s, lam_ref)
    fo = rt.first_order(s, seq=seq)
    fracs = np.linspace(0.0, 1.0, int(points))
    infinite = bool(fo.object_infinite)
    seqs = {wl: rt.build_sequence(s, wl) for wl in system.wavelengths}
    fos = {wl: rt.first_order(s, seq=q) for wl, q in seqs.items()}
    dist: list[float] = []
    ftheta: list[float] = []
    colour: dict[float, list[float]] = {wl: [] for wl in system.wavelengths}
    for ff in fracs:
        y_ref = _chief_image(s, 0.0, float(ff), lam_ref, seq, fo)[1]
        for wl in system.wavelengths:
            y = _chief_image(s, 0.0, float(ff), wl, seqs[wl], fos[wl])[1]
            colour[wl].append(y - y_ref)
        hp = fo.image_height * ff
        dist.append(float((y_ref - hp) / hp) if ff > 0 and hp else 0.0)
        if infinite:
            theta = relative_angle(fo.field_angle, float(ff))
            # the paraxial image height sign gives the image orientation
            sign = 1.0 if fo.image_height >= 0 else -1.0
            yf = sign * abs(fo.efl) * theta
            ftheta.append(float((y_ref - yf) / yf) if ff > 0 and yf else 0.0)
    ri = relative_illumination(system, int(points))
    return {
        "field_fractions": fracs.tolist(),
        "field_angle_deg": (
            [math.degrees(relative_angle(fo.field_angle, float(ff))) for ff in fracs]
            if infinite
            else None
        ),
        "distortion": dist,
        "distortion_reference": fo.ideal_image,
        "ftheta_distortion": ftheta if infinite else None,
        "reference_wavelength": lam_ref,
        "lateral_colour_mm": [
            {"wavelength": wl, "offset_mm": [v * 1e3 for v in vals]}
            for wl, vals in colour.items()
        ],
        "relative_illumination": ri["relative_illumination"],
        "cos4": ri["cos4"],
    }


def distortion_grid(
    system: OpticalSystem,
    points: int = 11,
    reference: str = "paraxial",
    wavelength: Optional[float] = None,
) -> dict:
    """
    Where the chief rays of a square grid of field points land, against the
    ideal grid, in the reference wavelength's paraxial image plane, as the
    distortion of :func:`field_plots` is measured.

    The ideal grid is a regular square in the image whose corners are at the
    full field. "paraxial": the ideal image point is the paraxial one, at the
    object height (or the tangent of the field angle) times the paraxial
    magnification (or focal length). "f_theta": it lies at the focal length
    times the field angle, measured radially, for scanning and fisheye lenses
    (object at infinity). A full field of 90 degrees or more has no paraxial
    image: "paraxial" then gives the f-theta grid as well, and the result's
    ``reference`` says so. The plate scale is the paraxial one at the
    reference wavelength, also when the rays have another ``wavelength``.

    ``distortion`` is the displacement along the radius over the ideal image
    height, signed (negative: barrel), None at the centre and where the chief
    ray fails; ``max_distortion`` is the largest of them by size. A lens
    without symmetry also moves points across the radius:
    ``max_relative_displacement`` is the largest displacement in any
    direction over the ideal height. Chief rays that a clear aperture blocks
    are traced through and marked ``blocked``.
    """
    if reference not in ("paraxial", "f_theta"):
        raise ValueError("reference must be 'paraxial' or 'f_theta'")
    lam = system.analysis_settings.wavelength
    first = rt.first_order(system, seq=rt.build_sequence(system, lam))
    if not math.isfinite(first.image_z):
        raise ValueError("Image is at infinity: the distortion grid is undefined")
    s = system.model_copy(update={"image_plane": ImagePlane(position=first.image_z)})
    paraxial = rt.first_order(s, seq=rt.build_sequence(s, lam))
    if not s.object.height or not paraxial.image_height:
        raise ValueError("The distortion grid needs a field: this lens has none")
    if reference == "f_theta" and not paraxial.object_infinite:
        raise ValueError("The f-theta grid needs an object at infinity")

    seq = rt.build_sequence(s, wavelength or lam)
    fo = rt.first_order(s, seq=seq)
    side = np.linspace(-1.0, 1.0, int(points)) / math.sqrt(2.0)
    X, Y = (a.ravel() for a in np.meshgrid(side, side))
    if abs(paraxial.field_angle) >= WIDE_FIELD:
        # fractions of the field are fractions of its angle already
        reference = "f_theta"
        hx, hy = X, Y
        size = paraxial.image_height
    elif reference == "f_theta":
        # equal steps of the field angle; the field is given by its tangent
        full = math.atan(abs(math.tan(paraxial.field_angle)))
        radius = np.hypot(X, Y)
        scale = np.where(
            radius > 0,
            np.tan(full * radius) / (math.tan(full) * np.where(radius > 0, radius, 1)),
            full / math.tan(full),
        )
        hx, hy = X * scale, Y * scale
        size = math.copysign(abs(paraxial.efl) * full, paraxial.image_height)
    else:
        hx, hy = X, Y
        size = paraxial.image_height
    ideal = size * np.column_stack([X, Y])

    zero = np.zeros(1)
    real = np.full(ideal.shape, np.nan)
    blocked = np.zeros(len(ideal), dtype=bool)
    for i in range(len(ideal)):
        p0, d0, aimed = rt.aim_rays(seq, fo, float(hx[i]), float(hy[i]), zero, zero)
        b = rt.trace_bundle(seq, p0, d0, clip=False)
        if aimed[0] and b.valid[0]:
            real[i] = ((b.image[0] - seq.image_origin) @ seq.image_rotation)[:2]
            blocked[i] = not rt.trace_bundle(seq, p0, d0, clip=True).valid[0]
    ok = np.isfinite(real[:, 0])
    if not ok.any():
        raise ValueError("No chief ray of the grid can be traced")
    height = np.hypot(*ideal.T)
    away = ok & (height > 1e-9 * abs(size))
    move = real - ideal
    distance = np.hypot(*move.T)
    radial = np.full(len(ideal), np.nan)
    radial[away] = (move * ideal).sum(axis=1)[away] / height[away] ** 2
    worst = int(np.nanargmax(np.abs(radial))) if away.any() else None

    def mm(values) -> Optional[list]:
        return [float(v) * 1e3 for v in values]

    return {
        "points": int(points),
        "reference": reference,
        "wavelength": seq.wavelength,
        "ideal_mm": [mm(p) for p in ideal],
        "real_mm": [mm(p) if good else None for p, good in zip(real, ok)],
        "distortion": [float(d) if a else None for d, a in zip(radial, away)],
        "blocked": blocked.tolist(),
        "max_distortion": None if worst is None else float(radial[worst]),
        "max_distortion_at_mm": None if worst is None else mm(ideal[worst]),
        "max_relative_displacement": (
            float((distance[away] / height[away]).max()) if away.any() else None
        ),
        "max_displacement_mm": float(np.nanmax(distance)) * 1e3,
        "failed_count": int((~ok).sum()),
        "blocked_count": int(blocked.sum()),
    }
