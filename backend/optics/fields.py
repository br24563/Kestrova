"""
Field points, wavelength weights and field-by-field analyses.

A system's field table (:class:`~optics.models.FieldPoint`) lists points
in x and y in one of these units:

- ``object_height``: object coordinates (m), for a finite object;
- ``angle``: field angles (rad) for an object at infinity; the incoming
  ray direction has tangents (tan x, tan y);
- ``polar_angle``: the same by the angle to the axis, hypot(x, y), towards
  (x, y), which may reach 90 degrees and more in any direction
  (:mod:`optics.field_angles`);
- ``paraxial_image_height``: the paraxial image point (m); the object
  point is found through the paraxial magnification.

Without a field table the fields are on axis, 0.7 and 1.0 of the
system's object height along y (Code V's default fractions).

The engine traces a field point (hx, hy) as fractions of
``system.object.height``. :func:`resolve_fields` converts the table into
those fractions on a tracing copy of the system whose object height is the
largest field, so every point is traced at its true position whatever the
system's own object height is. Where the largest field is at 90 degrees or
more they are fractions of its angle.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from . import raytrace as rt
from .field_angles import ANGLE_TYPES, is_wide, off_axis
from .models import Object, OpticalSystem
from .pupil import image_space_na, vignetted_pupil

DEFAULT_FRACTIONS = (0.0, 0.7, 1.0)


@dataclass
class ResolvedField:
    index: int
    x: float  # as given, in the field type's units
    y: float
    hx: float  # fractions of the tracing system's object height
    hy: float
    weight: float
    vignetting: tuple  # (vux, vlx, vuy, vly)

    @property
    def azimuth(self) -> float:
        """Direction of the field point in the image, from +y toward +x."""
        return math.atan2(self.hx, self.hy) if (self.hx or self.hy) else 0.0


def field_type(system: OpticalSystem) -> str:
    """The units of the field table (default: angle at infinity, else object height)."""
    if system.field_type is not None:
        return system.field_type
    return "angle" if rt.build_sequence(system).object_infinite else "object_height"


def wavelength_weights(system: OpticalSystem) -> list[float]:
    """Wavelength weights normalised to sum 1 (equal when unset)."""
    w = system.wavelength_weights or [1.0] * len(system.wavelengths)
    total = float(sum(w))
    return [x / total for x in w]


def resolve_fields(system: OpticalSystem) -> tuple[OpticalSystem, list[ResolvedField]]:
    """
    (tracing system, fields): the tracing system is ``system`` with its
    object height set to the largest field (unchanged without a field
    table), and each field's (hx, hy) are fractions of that height.
    """
    if system.fields is None:
        fracs = DEFAULT_FRACTIONS if system.object.height else (0.0,)
        return system, [
            ResolvedField(
                i, 0.0, f * system.object.height, 0.0, f, 1.0, (0.0, 0.0, 0.0, 0.0)
            )
            for i, f in enumerate(fracs)
        ]
    seq = rt.build_sequence(system)
    ftype = field_type(system)
    distance = seq.surfaces[0].z - seq.object_z
    if ftype in ANGLE_TYPES and not seq.object_infinite:
        raise ValueError("Angle fields need an object at infinity; use object heights")
    if ftype == "object_height" and seq.object_infinite:
        raise ValueError("Object-height fields need a finite object; use angles")
    # object-space coordinates of each field point
    wide = False
    if ftype == "object_height":
        obj = [(f.x, f.y) for f in system.fields]
    elif ftype in ANGLE_TYPES:
        wide = is_wide(system.fields, ftype)
        if ftype == "angle" and not wide:
            obj = [
                (distance * math.tan(f.x), distance * math.tan(f.y))
                for f in system.fields
            ]
        else:  # tangents of the angles to the axis, or those angles themselves
            obj = []
            for angle, sx, sy in (off_axis(f, ftype) for f in system.fields):
                h = distance * (angle if wide else math.tan(angle))
                obj.append((h * sx, h * sy))
    else:
        # paraxial image height = k * object height, k from a unit field
        h_ref = system.object.height or (
            distance * 1e-3 if seq.object_infinite else 1e-3
        )
        ref = system.model_copy(
            update={"object": Object(position=system.object.position, height=h_ref)}
        )
        k = rt.first_order(ref).image_height / h_ref
        if not math.isfinite(k) or k == 0:
            raise ValueError(
                "Paraxial image heights need a finite, non-zero magnification"
            )
        obj = [(f.x / k, f.y / k) for f in system.fields]
    h_max = max(math.hypot(x, y) for x, y in obj)
    full = h_max / distance if wide else None
    if h_max == 0:
        tracing = system
        scale = system.object.height or 1.0
    else:
        tracing = system.model_copy(
            update={
                "object": Object(
                    position=system.object.position, height=h_max, field_angle=full
                )
            }
        )
        scale = h_max
    fields = [
        ResolvedField(
            i, f.x, f.y, x / scale, y / scale, f.weight, (f.vux, f.vlx, f.vuy, f.vly)
        )
        for i, (f, (x, y)) in enumerate(zip(system.fields, obj))
    ]
    return tracing, fields


@functools.lru_cache(maxsize=64)
def _gaussian_pupil_cached(rings: int, arms: int) -> tuple:
    x, w = np.polynomial.legendre.leggauss(rings)
    r = np.sqrt((x + 1.0) / 2.0)
    th = (np.arange(arms) + 0.5) * (2 * np.pi / arms)
    R, T = np.meshgrid(r, th, indexing="ij")
    W = np.repeat((w / 2.0)[:, None] / arms, arms, axis=1)
    out = ((R * np.cos(T)).ravel(), (R * np.sin(T)).ravel(), W.ravel())
    for arr in out:
        arr.setflags(write=False)
    return out


def gaussian_pupil(rings: int, arms: Optional[int] = None) -> tuple:
    """
    Gaussian quadrature over the unit pupil (G. W. Forbes, JOSA A 5, 1943,
    1988): ring radii at the Gauss-Legendre nodes in r^2, ``arms`` equally
    spaced azimuths per ring. Returns (px, py, weights) with weights summing
    to 1, so sum(w * f) integrates f over the pupil area exactly for
    polynomials of degree 2 * rings - 1 in r^2.
    """
    return _gaussian_pupil_cached(int(rings), int(arms or max(6, 4 * rings)))


def pupil_samples(rings: int, vignetting: tuple) -> tuple:
    """
    (px, py, weights): the pupil centre (the reference ray, weight 0)
    followed by Gaussian-quadrature samples, all mapped into the field's
    vignetted pupil ellipse (an affine map, so the weights are unchanged).
    """
    gx, gy, gw = gaussian_pupil(rings)
    px = np.concatenate([[0.0], gx])
    py = np.concatenate([[0.0], gy])
    w = np.concatenate([[0.0], gw])
    cx, cy, ax, ay = vignetted_pupil(vignetting)
    return cx + ax * px, cy + ay * py, w


def _image_local(seq, b) -> np.ndarray:
    return rt._to_local(seq.image_origin, seq.image_rotation, b.image, b.directions)[0]


def field_summary(system: OpticalSystem, rings: int = 8) -> dict:
    """
    Per-field real-ray results at the image plane:

    - chief ray position (stop centre, reference wavelength) and paraxial
      image position; distortion = (real - paraxial) / paraxial radially.
      Where a field is at 90 degrees or more, which has no paraxial image, it
      is the f-theta image instead for every field (``distortion_reference``);
    - polychromatic spot: rays sampled by Gaussian quadrature over the
      pupil (each carrying its share of pupil area), each wavelength
      weighted by its weight, RMS radius about the weighted centroid, plus
      each wavelength's own RMS;
    - fraction of the pupil area vignetted (averaged over wavelengths).

    ``weighted_rms_spot`` = sqrt(sum w_f rms_f^2 / sum w_f).
    """
    tracing, fields = resolve_fields(system)
    weights = wavelength_weights(system)
    ref_wl = system.analysis_settings.wavelength
    seq_ref = rt.build_sequence(tracing, ref_wl)
    fo_ref = rt.first_order(tracing, seq=seq_ref)
    rows: list[dict[str, Any]] = []
    for f in fields:
        b, _, _ = rt.trace_field_rays(
            tracing,
            f.hx,
            f.hy,
            np.array([0.0]),
            np.array([0.0]),
            seq=seq_ref,
            fo=fo_ref,
            clip=False,
        )
        chief = _image_local(seq_ref, b)[0] if b.valid[0] else None
        par_h = fo_ref.image_height
        paraxial = (f.hx * par_h, f.hy * par_h) if math.isfinite(par_h) else None
        distortion = None
        if chief is not None and paraxial is not None:
            r_par = math.hypot(*paraxial)
            if r_par > 0:
                distortion = (math.hypot(chief[0], chief[1]) - r_par) / r_par
        px, py, pw = pupil_samples(rings, f.vignetting)
        px, py, pw = px[1:], py[1:], pw[1:]  # the reference ray is not part of the spot
        pts, wts, per_wl, traced, passed = [], [], [], 0.0, 0.0
        for wl, w in zip(system.wavelengths, weights):
            seq = rt.build_sequence(tracing, wl)
            fo = rt.first_order(tracing, seq=seq)
            bw, _, _ = rt.trace_field_rays(tracing, f.hx, f.hy, px, py, seq=seq, fo=fo)
            P = _image_local(seq, bw)[bw.valid][:, :2]
            area = pw[bw.valid]
            traced += 1.0
            passed += float(area.sum())
            if len(P):
                a = area / area.sum()
                c = (P * a[:, None]).sum(axis=0)
                per_wl.append(
                    {
                        "wavelength": wl,
                        "weight": w,
                        "rms_spot": float(
                            np.sqrt(np.sum(a * np.sum((P - c) ** 2, axis=1)))
                        ),
                        "centroid": [float(c[0]), float(c[1])],
                    }
                )
                pts.append(P)
                wts.append(w * a)
            else:
                per_wl.append(
                    {"wavelength": wl, "weight": w, "rms_spot": None, "centroid": None}
                )
        if pts:
            P = np.vstack(pts)
            W = np.concatenate(wts)
            W = W / W.sum()
            c = (P * W[:, None]).sum(axis=0)
            rms = float(np.sqrt(np.sum(W * np.sum((P - c) ** 2, axis=1))))
            centroid = [float(c[0]), float(c[1])]
        else:
            rms, centroid = None, None
        rows.append(
            {
                "index": f.index,
                "x": f.x,
                "y": f.y,
                "weight": f.weight,
                "relative_x": f.hx,
                "relative_y": f.hy,
                "vignetting": list(f.vignetting),
                "chief_ray": (
                    [float(chief[0]), float(chief[1])] if chief is not None else None
                ),
                "paraxial_image": list(paraxial) if paraxial is not None else None,
                "distortion": distortion,
                "rms_spot": rms,
                "centroid": centroid,
                "wavelengths": per_wl,
                "vignetted_fraction": 1.0 - passed / traced if traced else None,
            }
        )
    valid: list[tuple[float, float]] = [
        (float(r["weight"]), float(r["rms_spot"]))
        for r in rows
        if r["rms_spot"] is not None
    ]
    wsum = sum(w for w, _ in valid)
    weighted = math.sqrt(sum(w * r * r for w, r in valid) / wsum) if wsum > 0 else None
    return {
        "field_type": (
            field_type(system) if system.fields is not None else "default_fractions"
        ),
        "fields": rows,
        "distortion_reference": fo_ref.ideal_image,
        "wavelength_weights": weights,
        "weighted_rms_spot": weighted,
    }


def field_mtf(
    system: OpticalSystem,
    index: int,
    frequencies: Optional[list] = None,
    grid: int = 64,
) -> dict:
    """
    Polychromatic (wavelength-weighted) diffraction MTF of one field point,
    tangential along the field's image direction and sagittal across it,
    within its vignetted pupil. ``frequencies`` in cycles/mm (default: 101
    up to the cutoff). The method is chosen automatically
    (:func:`optics.mtf_analysis.polychromatic_otf`); ``grid`` is the pupil
    sampling where that is the FFT.
    """
    from .mtf_analysis import polychromatic_otf  # which imports this module

    tracing, fields = resolve_fields(system)
    if not 0 <= index < len(fields):
        raise ValueError(f"Field {index} does not exist ({len(fields)} fields)")
    f = fields[index]
    if frequencies is None:
        cutoff = max(
            2.0 * image_space_na(tracing, wl) / wl for wl in system.wavelengths
        )
        freqs = np.linspace(0.0, cutoff, 101)
    else:
        freqs = np.asarray(frequencies, dtype=float) * 1e3
    res = polychromatic_otf(
        tracing, freqs, f.hx, f.hy, f.azimuth, f.vignetting, grid=grid
    )
    return {
        "field": index,
        "frequency_cyc_per_mm": (np.asarray(res["frequency"]) / 1e3).tolist(),
        "tangential": np.abs(res["tangential"]).tolist(),
        "sagittal": np.abs(res["sagittal"]).tolist(),
        "cutoff_cyc_per_mm": res["cutoff"] / 1e3,
        "method": res["method"],
        "azimuth": f.azimuth,
    }


def ray_aberration_residuals(
    system: OpticalSystem,
    field_fractions: tuple = (0.0, 0.7, 1.0),
    rings: int = 3,
    wavelengths: Optional[list] = None,
    vignetting: bool = True,
) -> np.ndarray:
    """
    Residual vector of transverse ray errors (x and y, meters) relative to
    the reference ray (centre of the field's pupil) at the image plane, over
    a Gaussian-quadrature pupil sampling (``rings`` rings) at several fields
    and wavelengths, each multiplied by sqrt(its share of pupil area) so the
    sum of squares is the mean-square spot size about the reference ray.

    Fields: the system's field table when it has one (with its weights and
    vignetting factors), else ``field_fractions`` of the object height
    along y. Field and wavelength weights scale each block's squares by
    weight / mean weight, so equal weights leave the result unchanged.

    With ``vignetting`` (default), a ray clipped by any clear aperture gets
    a residual equal to the entrance pupil diameter, which pushes the
    optimizer away from vignetting (a flat penalty: it has no gradient).
    With ``vignetting=False`` only the aperture stop limits the beam, as in
    Code V's optimization; rays that fail geometrically (missing a surface,
    total internal reflection) still get the penalty.
    """
    if system.fields is not None:
        tracing, fields = resolve_fields(system)
    else:
        tracing = system
        fields = [
            ResolvedField(k, 0.0, ff, 0.0, ff, 1.0, (0.0, 0.0, 0.0, 0.0))
            for k, ff in enumerate(field_fractions)
            if not (ff and not system.object.height)
        ]
    f_mean = sum(f.weight for f in fields) / len(fields)
    wavelengths = wavelengths or [system.analysis_settings.wavelength]
    sys_w = dict(
        zip(
            system.wavelengths,
            system.wavelength_weights or [1.0] * len(system.wavelengths),
        )
    )
    w_list = [sys_w.get(wl, 1.0) for wl in wavelengths]
    w_mean = sum(w_list) / len(w_list)
    res = []
    for wl, w_wl in zip(wavelengths, w_list):
        seq = rt.build_sequence(tracing, wl)
        fo = rt.first_order(tracing, seq=seq)
        for f in fields:
            scale = math.sqrt((f.weight / f_mean) * (w_wl / w_mean))
            if scale == 0:
                continue
            px, py, pw = pupil_samples(rings, f.vignetting)
            b, _, _ = rt.trace_field_rays(
                tracing, f.hx, f.hy, px, py, seq=seq, fo=fo, clip=vignetting
            )
            P = rt._to_local(
                seq.image_origin, seq.image_rotation, b.image, b.directions
            )[0]
            if not b.valid[0]:
                raise ValueError("Chief ray failed")
            ex = P[1:, 0] - P[0, 0]
            ey = P[1:, 1] - P[0, 1]
            bad = ~b.valid[1:]
            if bad.any():
                big = 2.0 * fo.entrance_pupil_semi_diameter
                ex = np.where(bad, big, ex)
                ey = np.where(bad, big, ey)
            root_w = np.sqrt(pw[1:])
            res.append(scale * root_w * ex)
            res.append(scale * root_w * ey)
    return np.concatenate(res)
