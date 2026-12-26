"""
Fast tolerancing of a lens prescription (in the manner of Code V's TOR).

Tolerances are named as in Code V:

- DLF radius error in fringes of power at ``test_wavelength`` over
  ``test_diameter`` (default: the surface's clear aperture): the conic sag
  at D/2 changes by exactly N lambda / 2 (paraxially dc = 4 N lambda / D^2);
- DLR radius error (m); DLT thickness after the surface (m);
- DLN, DLV index and Abbe-number errors of the glass after the surface
  (the catalog dispersion is kept, see ``materials.perturbed_glass_name``);
- DSX, DSY surface decenter (m); TRX, TRY surface tilt (rad);
- DLX, DLY element decenter (m); BTX, BTY element tilt (rad) about the
  element's first vertex, for the surfaces ``surface`` .. ``last_surface``.

Decenters and tilts are applied with a coordinate break before the surfaces
and an exact inverse after them, so everything after is on the original
axis. Before tolerancing, solves and pickups are frozen at their values:
each surface is made independently, and only compensators move. The
compensators are the back focus (the thickness to the image) and any other
thicknesses.

Performance is by default the RMS wavefront error in waves, piston and tilt
removed, over the field table and wavelengths (their weights) on a Gaussian
pupil quadrature; only the stop limits the beam. The composite is
sqrt(sum_f w_f RMS_f^2) with the field weights normalised. Any merit target
can be the metric instead (:class:`~optics.tolerance_metric.ToleranceMetric`:
the MTF, a spot, the focal length, a Python target, ...), with limits that a
build has to keep, which give the yield.

Compensators always minimise that composite RMS wavefront, whatever the
metric, in the sensitivities, the estimate and the Monte Carlo runs alike:
it is how a lens is focused on its whole image, it is defined for metrics
that no focus improves (a focal length, a distortion), and an MTF at one
field must not be improved by defocusing the others.

Many lenses cannot pass the whole pupil at the edge of the field: outer rays
miss a surface or reflect totally whatever the clear apertures. The pupil of
such a field is reduced to an ellipse (Code V's vignetting factors) that the
lens passes as given and at every tolerance limit, the same for every trace
of the run, and the fields concerned are reported (``reduced_fields``). A
limit that alone costs much of the pupil is an error naming the tolerance.

The fast analysis traces each tolerance at +limit and -limit and the
compensators by central differences, which gives a model of the wavefront
residual vector r: r(d, z) = r0 + sum_k (a_k d_k + b_k d_k^2) + G z,
quadratic in each tolerance (cross terms between tolerances neglected) and
linear in the compensators. Compensators are set by least squares within
their limits. The sensitivity table uses the traced wavefronts at the
limits; the statistics come from Monte Carlo on the model, which needs no
further tracing. :func:`monte_carlo` is the reference: it perturbs, traces
and re-optimizes the compensators exactly for every trial.

For another metric the lens is traced again at every limit, with the
compensators where that model puts them, and what is interpolated in the same
way is not the metric but numbers that follow the errors smoothly and give it
(:mod:`optics.tolerance_metric`): the phases of the MTF's overlap integral,
the ray errors of a spot, and the value itself of anything else. The
estimate is then compared with some builds traced exactly (``check``), and
says so when it is poor.
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Literal, Optional, Sequence, Union

import numpy as np
from pydantic import BaseModel, Field, model_validator

from . import _fasttrace
from . import raytrace as rt
from .fields import (
    gaussian_pupil,
    pupil_samples,
    resolve_fields,
    wavelength_weights,
)
from .lens_data import (
    MTF_PROPERTIES,
    LensData,
    LensSurface,
    _build,
    _merit_system,
    _seq_index,
    _stop_semi,
    check_surface,
    resolve,
    with_pupil_diameter,
)
from .materials import parse_perturbed_glass, perturbed_glass_name
from .models import FieldPoint
from .mtf_analysis import PupilBlocked
from .pupil import vignetted_pupil
from .targets import LensState
from .tolerance_metric import RMS_WAVEFRONT, Response, ToleranceMetric, responses

ToleranceKind = Literal[
    "DLF",
    "DLR",
    "DLT",
    "DLN",
    "DLV",
    "DSX",
    "DSY",
    "TRX",
    "TRY",
    "DLX",
    "DLY",
    "BTX",
    "BTY",
]
#: Tolerances that move a group of surfaces (an element).
ELEMENT_KINDS = ("DLX", "DLY", "BTX", "BTY")
#: Tolerances applied with coordinate breaks: kind -> (break field, sign).
_MISALIGN = {
    "DSX": "decenter_x",
    "DSY": "decenter_y",
    "TRX": "tilt_x",
    "TRY": "tilt_y",
    "DLX": "decenter_x",
    "DLY": "decenter_y",
    "BTX": "tilt_x",
    "BTY": "tilt_y",
}
#: Percentiles reported (Code V's cumulative probability levels: 50 %, and
#: the mean + 1, 2 and 3 sigma levels of a normal distribution).
PERCENTILES = (50.0, 84.13, 97.72, 99.87)


class Tolerance(BaseModel):
    """One tolerance: the parameter may be in error by up to +-``limit``."""

    kind: ToleranceKind
    surface: int = Field(..., ge=0)
    last_surface: Optional[int] = Field(
        default=None, description="Element tolerances: last surface of the element"
    )
    limit: float = Field(..., gt=0)
    distribution: Literal["uniform", "gaussian", "end_point"] = Field(
        default="uniform",
        description="uniform in +-limit; gaussian with sigma = limit/2, truncated "
        "at the limit; end_point at +-limit",
    )
    test_wavelength: float = Field(default=546.07e-9, description="DLF only")
    test_diameter: Optional[float] = Field(
        default=None, description="DLF only (default: the clear aperture)"
    )

    @model_validator(mode="after")
    def _check(self):
        if self.kind in ELEMENT_KINDS:
            if self.last_surface is None:
                self.last_surface = self.surface + 1
            if self.last_surface < self.surface:
                raise ValueError("last_surface precedes surface")
        elif self.last_surface is not None:
            raise ValueError(f"{self.kind} applies to one surface (no last_surface)")
        return self

    @property
    def label(self) -> str:
        if self.kind in ELEMENT_KINDS:
            return f"{self.kind} S{self.surface}..S{self.last_surface}"
        return f"{self.kind} S{self.surface}"


class Compensator(BaseModel):
    """An adjustment made after assembly: a thickness (back focus = the
    thickness to the image), moved by at most +-``limit`` (None = free)."""

    kind: Literal["back_focus", "thickness"] = "back_focus"
    surface: Optional[int] = None
    limit: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check(self):
        if (self.kind == "thickness") != (self.surface is not None):
            raise ValueError(
                "A thickness compensator needs a surface (back_focus none)"
            )
        return self


# =============================================================================
# Perturbing a lens
# =============================================================================


def freeze(lens: LensData) -> LensData:
    """The lens with solves and pickups replaced by their values (and no
    variables or constraints). An F-number or NA becomes the entrance pupil
    diameter it gives: an error does not resize the pupil to keep it."""
    out = resolve(with_pupil_diameter(lens), fill_apertures=False)
    for s in out.surfaces:
        s.solves = {}
        s.pickups = {}
        s.variables = []
    out.constraints = []
    return LensData.model_validate(out.model_dump())


def _compensator_surface(lens: LensData, c: Compensator) -> int:
    if c.kind == "back_focus" or c.surface is None:
        return len(lens.surfaces) - 1
    return c.surface


def _check(lens: LensData, t: Tolerance) -> None:
    n = len(lens.surfaces)
    last = t.last_surface if t.last_surface is not None else t.surface
    if last >= n:
        raise ValueError(f"{t.label}: the lens has {n} surfaces")
    s = lens.surfaces[t.surface]
    if t.kind in ("DLF", "DLR") and s.surface_type not in (
        "standard",
        "even_asphere",
        "odd_asphere",
    ):
        raise ValueError(f"{t.label}: not a refracting or reflecting surface")
    if t.kind in ("DLN", "DLV") and (s.material is None or s.material == "MIRROR"):
        raise ValueError(f"{t.label}: no glass after surface {t.surface}")
    if t.kind in ELEMENT_KINDS and any(
        lens.surfaces[k].material == "MIRROR" for k in range(t.surface, last + 1)
    ):
        raise ValueError(f"{t.label}: element tolerances do not span mirrors")


def _conic_sag(radius: float, conic: float, h: float) -> float:
    if not radius:
        return 0.0
    c = 1.0 / radius
    arg = 1.0 - (1.0 + conic) * c * c * h * h
    if arg < 0:
        raise ValueError("The test diameter exceeds the conic's extent")
    return c * h * h / (1.0 + math.sqrt(arg))


def _radius_for_sag(z: float, conic: float, h: float) -> float:
    """Radius of the conic with sag z at height h (0 = flat): from
    h^2 - 2 R z + (1 + k) z^2 = 0."""
    return (h * h + (1.0 + conic) * z * z) / (2.0 * z) if z else 0.0


def _direction(thickness: float) -> float:
    """+1, or -1 for a thickness measured backwards (after a mirror): a
    positive error lengthens the gap either way."""
    return -1.0 if thickness < 0 else 1.0


def _break(**kw) -> LensSurface:
    return LensSurface(label="tol", surface_type="coordinate_break", **kw)


def apply(
    lens: LensData,
    tolerances: list[tuple[Tolerance, float]],
    compensators: Sequence[tuple[Compensator, float]] = (),
    apertures: Optional[list[Optional[float]]] = None,
) -> LensData:
    """
    The (frozen) lens with each tolerance set to its value and each
    compensator moved. ``apertures`` are the clear semi-diameters used by
    DLF when no test diameter is given. Tilts and decenters add rows; see
    :func:`_applied` for where the others go.
    """
    return _applied(lens, tolerances, compensators, apertures)[0]


def _applied(
    lens: LensData,
    tolerances: list[tuple[Tolerance, float]],
    compensators: Sequence[tuple[Compensator, float]] = (),
    apertures: Optional[list[Optional[float]]] = None,
) -> tuple[LensData, LensData, list[int]]:
    """
    (perturbed, numbered, rows): the lens :func:`apply` gives; the same
    without its tilts and decenters, whose surfaces keep their numbers; and
    the row of each of those surfaces in the perturbed lens.
    """
    rows = [s.model_copy(deep=True) for s in lens.surfaces]
    groups: dict[tuple[int, int], dict] = {}
    for t, v in tolerances:
        _check(lens, t)
        s = rows[t.surface]
        if t.kind == "DLF":
            semi = (
                t.test_diameter / 2
                if t.test_diameter
                else (apertures[t.surface] if apertures else s.semi_diameter)
            )
            if not semi:
                raise ValueError(f"{t.label}: needs a test diameter")
            s.radius = _radius_for_sag(
                _conic_sag(s.radius, s.conic, semi) + v * t.test_wavelength / 2,
                s.conic,
                semi,
            )
        elif t.kind == "DLR":
            if not s.radius:
                raise ValueError(f"{t.label}: a flat surface has no radius error")
            s.radius += v
        elif t.kind == "DLT":
            s.thickness += v * _direction(s.thickness)
        elif t.kind in ("DLN", "DLV"):
            base, dn, dvd = parse_perturbed_glass(s.material or "") or (
                s.material,
                0,
                0,
            )
            if t.kind == "DLN":
                dn += v
            else:
                dvd += v
            s.material = perturbed_glass_name(str(base), dn, dvd)
        else:
            last = t.last_surface if t.last_surface is not None else t.surface
            g = groups.setdefault((t.surface, last), {})
            key = _MISALIGN[t.kind]
            g[key] = g.get(key, 0.0) + v
    for c, v in compensators:
        s = rows[_compensator_surface(lens, c)]
        s.thickness += v * _direction(s.thickness)
    numbered = lens.model_copy(update={"surfaces": [s.model_copy() for s in rows]})
    # coordinate breaks, innermost span first so nested breaks wrap correctly
    start = {i: rows[i] for i in range(len(rows))}
    original = list(rows)
    end = dict(start)
    for (i, j), g in sorted(groups.items(), key=lambda kv: kv[0][1] - kv[0][0]):
        dx, dy = g.get("decenter_x", 0.0), g.get("decenter_y", 0.0)
        tx, ty = g.get("tilt_x", 0.0), g.get("tilt_y", 0.0)
        p_in = next(k for k, r in enumerate(rows) if r is start[i])
        cb_in = _break(decenter_x=dx, decenter_y=dy, tilt_x=tx, tilt_y=ty)
        rows.insert(p_in, cb_in)
        start[i] = cb_in
        p_end = next(k for k, r in enumerate(rows) if r is end[j])
        L = sum(r.thickness for r in rows[p_in:p_end])
        # exact inverse: the engine composes R_new = R Rz Ry Rx, so undo
        # Ry Rx with Rx(-tx) then Ry(-ty), and put the origin back on the
        # original axis at the last vertex
        R1 = rt._rotation(tx, ty, 0.0)
        p_end_frame = np.array([dx, dy, 0.0]) + R1 @ np.array([0.0, 0.0, L])
        dec = R1.T @ (np.array([0.0, 0.0, L]) - p_end_frame)
        gap = rows[p_end].thickness
        rows[p_end].thickness = 0.0
        out1 = _break(
            decenter_x=float(dec[0]),
            decenter_y=float(dec[1]),
            decenter_z=float(dec[2]),
            tilt_x=-tx,
        )
        out2 = _break(tilt_y=-ty, thickness=gap)
        rows[p_end + 1 : p_end + 1] = [out1, out2]
        end[j] = out2
    where = {id(s): k for k, s in enumerate(rows)}
    return (
        lens.model_copy(update={"surfaces": rows}),
        numbered,
        [where[id(s)] for s in original],
    )


# =============================================================================
# Wavefront performance
# =============================================================================


#: Kept between the reduced pupil and the first ray that fails, as a
#: fraction of the pupil's semi-axis, for errors acting together.
_PUPIL_MARGIN = 0.02
#: Rays at the edge of the pupil of a probe with a rim.
_RIM_RAYS = 96
#: A tolerance limit may cost up to this fraction of a field's pupil area.
_MAX_PUPIL_LOSS = 0.25


class _Blocked(ValueError):
    """Rays of a field do not pass the lens."""

    def __init__(self, field_index: int):
        super().__init__(f"Rays fail in the perturbed system (field {field_index + 1})")
        self.field_index = field_index


class _Probe:
    """Fields, wavelengths and pupil samples of a tolerancing run. With
    ``rim`` rays at the edge of the pupil are among them, without weight:
    then the lens passes the whole pupil, which an MTF is taken over."""

    def __init__(self, lens: LensData, rings: int, rim: bool = False):
        system = _merit_system(lens)
        tracing, fields = resolve_fields(system)
        total = sum(f.weight for f in fields) or 1.0
        self.rings = rings
        self.rim = rim
        self.tracing_object = tracing.object
        self.wavelengths = list(zip(system.wavelengths, wavelength_weights(system)))
        self.points = [(f.hx, f.hy, f.weight / total) for f in fields]
        #: vignetting factors (vux, vlx, vuy, vly): the lens's, and in use
        self.given = [tuple(float(v) for v in f.vignetting) for f in fields]
        self.pupils = list(self.given)
        #: pupil areas (unit pupil = 1) the unperturbed lens passes
        self.nominal_areas = [_pupil_area(v) for v in self.given]

    @property
    def fields(self) -> list:
        """(hx, hy, weight, px, py, w) of each field."""
        out = []
        for point, vignetting in zip(self.points, self.pupils):
            px, py, w = (a[1:] for a in pupil_samples(self.rings, vignetting))
            if self.rim:
                cx, cy, ax, ay = vignetted_pupil(vignetting)
                th = np.arange(_RIM_RAYS) * (2 * np.pi / _RIM_RAYS)
                px = np.concatenate([px, cx + ax * np.cos(th)])
                py = np.concatenate([py, cy + ay * np.sin(th)])
                w = np.concatenate([w, np.zeros(_RIM_RAYS)])
            out.append((*point, px, py, w))
        return out

    @property
    def reduced_fields(self) -> list[int]:
        """Numbers (from 1) of the fields whose pupil was reduced."""
        return [
            k + 1 for k, (v, g) in enumerate(zip(self.pupils, self.given)) if v != g
        ]


def _pupil_area(vignetting: tuple) -> float:
    _, _, ax, ay = vignetted_pupil(vignetting)
    return ax * ay


def _reach(passes) -> float:
    """The largest t in 0..1 up to which ``passes(t)`` holds (t = 0 does),
    to 1e-8, less the margin; 1 when it holds throughout."""
    low, high = 0.0, 1.0
    for _ in range(4):
        t = np.linspace(low, high, 101)
        good = passes(t)
        if good.all():
            return 1.0 if high == 1.0 else max(high - _PUPIL_MARGIN, 0.0)
        k = max(int(np.argmin(good)), 1)
        low, high = float(t[k - 1]), float(t[k])
    return max(low - _PUPIL_MARGIN, 0.0)


def _narrow(probe: _Probe, k: int, lens: LensData, label: str) -> None:
    """Reduce the pupil of field ``k`` to an ellipse that ``lens`` passes at
    every wavelength. ``label`` names the perturbation ("" = none)."""
    where = f"{label}: " if label else ""
    hx, hy, _ = probe.points[k]
    system = _merit_system(lens).model_copy(update={"object": probe.tracing_object})
    traces = []
    for wl, _ in probe.wavelengths:
        seq = rt.build_sequence(system, wl)
        traces.append((wl, seq, rt.first_order(system, seq=seq)))

    def passes(px, py) -> np.ndarray:
        """Which rays have a path difference (see :func:`residuals`)."""
        good = np.ones(np.shape(px), dtype=bool)
        for wl, seq, fo in traces:
            try:
                good &= rt.opd(system, hx, hy, px, py, wl, seq=seq, fo=fo)[1]
            except ValueError as e:
                raise ValueError(
                    f"{where}the chief ray of field {k + 1} does not pass the lens"
                ) from e
        return good

    cx, cy, ax, ay = vignetted_pupil(probe.pupils[k])
    if not passes(np.array([cx]), np.array([cy])).all():
        raise ValueError(
            f"{where}the centre of the pupil of field {k + 1} does not pass the lens"
        )
    # how far the pupil reaches along +x, -x, +y, -y
    right, left, up, down = (
        _reach(lambda t: passes(cx + ax * ux * t, cy + ay * uy * t))
        for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1))
    )
    # the ellipse through those points, shrunk about the centre if a ray
    # between the axes still fails
    gx, gy, _ = gaussian_pupil(8)
    rim = 360 if probe.rim else 48
    th = np.arange(rim) * (2 * np.pi / rim)
    ux, uy = np.append(gx, np.cos(th)), np.append(gy, np.sin(th))

    def ellipse_passes(scale: float) -> bool:
        x = scale * ((right - left) / 2 + (right + left) / 2 * ux)
        y = scale * ((up - down) / 2 + (up + down) / 2 * uy)
        return bool(passes(cx + ax * x, cy + ay * y).all())

    scale = 1.0
    if not ellipse_passes(1.0):
        low, high = 0.0, 1.0
        for _ in range(24):
            mid = (low + high) / 2
            low, high = (mid, high) if ellipse_passes(mid) else (low, mid)
        scale = low - _PUPIL_MARGIN if probe.rim else low
    pupil = (
        1 - (cx + ax * scale * right),
        1 + (cx - ax * scale * left),
        1 - (cy + ay * scale * up),
        1 + (cy - ay * scale * down),
    )
    area = _pupil_area(pupil)
    if label and area < (1 - _MAX_PUPIL_LOSS) * probe.nominal_areas[k]:
        raise ValueError(
            f"{label}: at this limit the lens loses much of the light of field "
            f"{k + 1} that it passes as designed; use a smaller limit"
        )
    if area < 1e-3 or pupil == probe.pupils[k]:
        raise ValueError(f"{where}rays of field {k + 1} do not pass the lens")
    probe.pupils[k] = pupil
    if not label:
        probe.nominal_areas[k] = area


def residuals(lens: LensData, probe: _Probe) -> np.ndarray:
    """Weighted wavefront residual vector (waves): sum of squares is the
    composite mean-square wavefront error. Raises ValueError when rays fail."""
    fields = probe.fields
    system = _merit_system(lens).model_copy(update={"object": probe.tracing_object})
    blocks = []
    for wl, ww in probe.wavelengths:
        seq = rt.build_sequence(system, wl)
        fo = rt.first_order(system, seq=seq)
        for k, (hx, hy, wf, px, py, w) in enumerate(fields):
            try:
                W, ok, _ = rt.opd(system, hx, hy, px, py, wl, seq=seq, fo=fo)
            except ValueError as e:  # the chief ray fails
                raise _Blocked(k) from e
            if not np.all(ok):
                raise _Blocked(k)
            # remove piston and tilt (weighted least squares)
            A = np.stack([np.ones_like(px), px, py], axis=1)
            sw = np.sqrt(w)
            coef = np.linalg.lstsq(A * sw[:, None], W * sw, rcond=None)[0]
            blocks.append(np.sqrt(wf * ww) * sw * (W - A @ coef) / wl)
    return np.concatenate(blocks)


def _fitted_residuals(label: str, lens: LensData, probe: _Probe) -> np.ndarray:
    """:func:`residuals`, reducing the pupil of any field whose rays fail."""
    while True:
        try:
            return residuals(lens, probe)
        except _Blocked as e:
            _narrow(probe, e.field_index, lens, label)


def _traced(
    nominal: LensData, cases: Sequence[tuple[str, LensData]], probe: _Probe
) -> list[np.ndarray]:
    """The residuals of the nominal lens and of each (label, lens), all on
    one pupil that every one of them passes."""
    while True:
        before = list(probe.pupils)
        out = [
            _fitted_residuals(label, lens, probe)
            for label, lens in [("", nominal), *cases]
        ]
        if probe.pupils == before:
            return out


def _limit_cases(
    nominal: LensData,
    tolerances: Sequence[Tolerance],
    apertures: list[Optional[float]],
) -> list[tuple[str, LensData]]:
    """(label, lens) with each tolerance at +limit, then at -limit."""
    return [
        (f"{t.label} at {v:g}", apply(nominal, [(t, v)], apertures=apertures))
        for t in tolerances
        for v in (t.limit, -t.limit)
    ]


def _compensator_cases(
    nominal: LensData, compensators: Sequence[Compensator], step: float
) -> list[tuple[str, LensData]]:
    """(label, lens) with each compensator moved by +step, then by -step."""
    return [
        (f"compensator {c.kind}", apply(nominal, [], [(c, v)]))
        for c in compensators
        for v in (step, -step)
    ]


def _clear_apertures(lens: LensData, probe: _Probe) -> list[Optional[float]]:
    """Clear semi-diameters over which DLF counts fringes. A listed aperture
    can reach past the end of its sphere or conic, where there is no surface
    to test: the height of the probe's rays then replaces it."""
    surfaces = resolve(lens).surfaces
    out = [s.semi_diameter for s in surfaces]
    beyond = [
        i
        for i, s in enumerate(surfaces)
        if s.radius
        and s.semi_diameter
        and (1 + s.conic) * (s.semi_diameter / s.radius) ** 2 >= 1
    ]
    if not beyond:
        return out
    resolved = resolve(lens, fill_apertures=False)
    system, labels = _build(resolved, _stop_semi(resolved), placeholder=True)
    system = system.model_copy(update={"object": probe.tracing_object})
    heights = dict.fromkeys(beyond, 0.0)
    for wl, _ in probe.wavelengths:
        seq = rt.build_sequence(system, wl)
        fo = rt.first_order(system, seq=seq)
        for hx, hy, _, px, py, w in probe.fields:
            px, py = px[w > 0], py[w > 0]  # the same whatever the metric
            b, _, _ = rt.trace_field_rays(
                system, hx, hy, px, py, wavelength=wl, seq=seq, fo=fo, clip=False
            )
            for i in beyond:
                k = _seq_index(seq, labels, i)
                if k is None:
                    continue
                at = seq.surfaces[k]
                points = b.points[b.valid, k + 1]
                local, _ = rt._to_local(
                    at.origin, at.rotation, points, np.zeros_like(points)
                )
                h = np.hypot(local[:, 0], local[:, 1]).max(initial=0.0)
                heights[i] = max(heights[i], float(h))
    for i, h in heights.items():
        out[i] = h or None
    return out


def _field_index(probe: _Probe) -> np.ndarray:
    """Field number of each residual component."""
    idx = []
    for _ in probe.wavelengths:
        for k, (_, _, _, px, _, _) in enumerate(probe.fields):
            idx.append(np.full(px.size, k))
    return np.concatenate(idx)


def _rms_per_field(R: np.ndarray, fidx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(..., n_fields) RMS of each field from residual rows R (..., m)."""
    out = []
    for k, wf in enumerate(weights):
        sel = fidx == k
        out.append(np.sqrt(np.sum(R[..., sel] ** 2, axis=-1) / wf))
    return np.stack(out, axis=-1)


# =============================================================================
# Fast analysis
# =============================================================================


def _draw(t: Tolerance, rng: np.random.Generator, n: int) -> np.ndarray:
    L = t.limit
    if t.distribution == "uniform":
        return rng.uniform(-L, L, n)
    if t.distribution == "end_point":
        return L * rng.choice([-1.0, 1.0], n)
    out = rng.normal(0.0, L / 2, n)
    bad = np.abs(out) > L
    while bad.any():
        out[bad] = rng.normal(0.0, L / 2, bad.sum())
        bad = np.abs(out) > L
    return out


def _compensate(R, G, limits):
    """Rows of R compensated by least squares over G's columns within
    limits; returns (compensated rows, compensator values)."""
    if G.shape[1] == 0:
        return R, np.zeros((R.shape[0], 0))
    pinv = np.linalg.pinv(G)
    Z = -(R @ pinv.T)
    lim = np.array([np.inf if v is None else v for v in limits])
    over = np.any(np.abs(Z) > lim, axis=1)
    if over.any():
        from scipy.optimize import lsq_linear

        for i in np.flatnonzero(over):
            Z[i] = lsq_linear(G, -R[i], bounds=(-lim, lim)).x
    return R + Z @ G.T, Z


def sensitivity_residuals(
    lens: LensData,
    tolerances: list[Tolerance],
    compensators: Optional[list[Compensator]] = None,
    rings: int = 4,
) -> np.ndarray:
    """
    For each tolerance, the square root of the mean increase of the
    compensated mean-square wavefront (waves^2) when it is set to +limit
    and to -limit: the sum of squares is the predicted mean-square
    degradation at the limits, the quantity a desensitized design keeps
    small (in the spirit of Code V's SAB optimization).
    """
    compensators = list(compensators if compensators is not None else [Compensator()])
    nominal = freeze(lens)
    probe = _Probe(nominal, rings)
    _fitted_residuals("", nominal, probe)
    step = 1e-5
    cases = _compensator_cases(nominal, compensators, step)
    n = len(cases)
    cases += _limit_cases(nominal, tolerances, _clear_apertures(lens, probe))
    r0, *traced = _traced(nominal, cases, probe)
    G = np.zeros((r0.size, len(compensators)))
    for k, (rp, rm) in enumerate(zip(traced[:n:2], traced[1:n:2])):
        G[:, k] = (rp - rm) / (2 * step)
    limits = [c.limit for c in compensators]
    (r0c,), _ = _compensate(r0[None, :], G, limits)
    ms0 = float(np.sum(r0c**2))
    out = []
    for rp, rm in zip(traced[n::2], traced[n + 1 :: 2]):
        comp, _ = _compensate(np.stack([rp, rm]), G, limits)
        d = 0.5 * float(np.sum(comp[0] ** 2) + np.sum(comp[1] ** 2)) - ms0
        out.append(math.sqrt(max(d, 0.0)))
    return np.array(out)


@dataclass
class ToleranceAnalysis:
    nominal_rms: float  # waves, composite
    nominal_field_rms: list
    sensitivities: list  # dicts per tolerance
    rss_increase: float  # sqrt(sum of the larger |change| at the limits squared)
    predicted: dict  # mean, std, percentiles, cumulative curve (composite)
    predicted_fields: list  # percentiles per field
    compensators: list  # adjustment statistics
    trials: int
    #: vignetting factors (vux, vlx, vuy, vly) of the pupil used per field
    vignetting: list = field(default_factory=list)
    #: fields (from 1) whose pupil was reduced to what the lens passes
    reduced_fields: list = field(default_factory=list)
    metric: ToleranceMetric = field(default_factory=lambda: RMS_WAVEFRONT)
    nominal: float = math.nan  # the metric of the refocused nominal lens
    fields: list = field(default_factory=list)  # entries (from 0) measured
    nominal_fields: list = field(default_factory=list)  # and its value at each
    check: Optional[dict] = None  # the estimate against traced builds
    # model, for inverse sensitivity
    _model: Optional["_Model"] = field(repr=False, default=None)
    _r0: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _A: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _B: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _G: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _limits: list = field(repr=False, default_factory=list)
    _tolerances: list = field(repr=False, default_factory=list)

    def to_dict(self) -> dict:
        """The report without the fitted model arrays (SI units; waves)."""
        out = {
            "metric": self.metric.model_dump(exclude_none=True),
            "better": self.metric.better,
            "units": self.metric.units,
            "nominal": self.nominal,
            "fields": self.fields,
            "nominal_fields": self.nominal_fields,
            "sensitivities": self.sensitivities,
            "rss_increase": self.rss_increase,
            "predicted": self.predicted,
            "predicted_fields": self.predicted_fields,
            "check": self.check,
            "compensators": self.compensators,
            "trials": self.trials,
            "vignetting": self.vignetting,
            "reduced_fields": self.reduced_fields,
        }
        if self.metric.is_rms_wavefront:  # as these were always called
            out["nominal_rms"] = self.nominal_rms
            out["nominal_field_rms"] = self.nominal_field_rms
        return out


# =============================================================================
# One lens of a run, traced exactly
# =============================================================================


def _as_measured(nominal: LensData, probe: _Probe) -> LensData:
    """
    The nominal lens with the fields and pupils of the probe in its field
    table, for targets: object points that stay where they are when the lens
    changes, and each field's pupil reduced to the part the lens passes. The
    lens itself where its own table says that already.
    """
    if probe.pupils == probe.given and nominal.field_type != "paraxial_image_height":
        return nominal
    seq = rt.build_sequence(
        _merit_system(nominal).model_copy(update={"object": probe.tracing_object})
    )
    height, distance = probe.tracing_object.height, seq.surfaces[0].z - seq.object_z

    def place(h: float) -> float:
        return math.atan(h * height / distance) if seq.object_infinite else h * height

    fields = []
    for (hx, hy, weight), pupil in zip(probe.points, probe.pupils):
        # round-off can leave a factor just below 0
        vux, vlx, vuy, vly = (max(v, 0.0) for v in pupil)
        fields.append(
            FieldPoint(
                x=place(hx),
                y=place(hy),
                weight=weight,
                vux=vux,
                vlx=vlx,
                vuy=vuy,
                vly=vly,
            )
        )
    kind = "angle" if seq.object_infinite else "object_height"
    return nominal.model_copy(update={"fields": fields, "field_type": kind})


_Numbers = Union[Sequence[float], np.ndarray]


@dataclass
class _Run:
    """What it takes to trace any build of a run exactly, also in another
    process."""

    nominal: LensData  # frozen
    tolerances: list[Tolerance]
    compensators: list[Compensator]
    metric: ToleranceMetric
    probe: _Probe
    apertures: list[Optional[float]]  # over which DLF counts fringes
    semi_diameters: list[Optional[float]]  # of the glass, for edge thicknesses
    configuration: int = 0
    measured: Optional[LensData] = None  # the nominal lens as targets see it
    parts: list[Response] = field(default_factory=list)  # one for each field
    slopes: Optional[np.ndarray] = None  # of the nominal lens, by refocus

    def finish(self) -> None:
        """Call once the probe's pupils are settled."""
        self.measured = _as_measured(self.nominal, self.probe)

    def errors(self, d: _Numbers) -> list[tuple[Tolerance, float]]:
        return [(t, float(v)) for t, v in zip(self.tolerances, d)]

    def residuals(self, d: _Numbers, z: _Numbers) -> np.ndarray:
        """:func:`residuals` with the errors ``d`` and compensators at ``z``."""
        moved = [(c, float(v)) for c, v in zip(self.compensators, z)]
        lens = apply(self.nominal, self.errors(d), moved, apertures=self.apertures)
        return residuals(lens, self.probe)

    def state(self, d: _Numbers, z: _Numbers) -> LensState:
        """The lens that targets are evaluated on. They number its surfaces
        as in the prescription, whatever rows tilts and decenters add."""
        assert self.measured is not None
        moved = [(c, float(v)) for c, v in zip(self.compensators, z)]
        lens, numbered, rows = _applied(
            self.measured, self.errors(d), moved, apertures=self.apertures
        )
        return LensState(
            lens,
            apertures=self.semi_diameters,
            targets=[
                self.metric.at_field(k)
                for k in ([None] if self.metric.over_fields else [self.metric.field])
            ],
            configuration=self.configuration,
            numbered=numbered,
            rows=rows,
        )

    def _focus_slopes(self, d: _Numbers, z: np.ndarray) -> np.ndarray:
        """The derivative of the residuals by each compensator, in columns."""
        step = 1e-5
        columns = [
            (self.residuals(d, z + step * e) - self.residuals(d, z - step * e))
            / (2 * step)
            for e in np.eye(len(z))
        ]
        return np.stack(columns, axis=1)

    def refocus(self, d: _Numbers) -> np.ndarray:
        """The compensators at the least RMS wavefront of a build, within
        their limits: Gauss-Newton steps, which converge at once because the
        wavefront is all but linear in them. The first step takes the slopes
        of the nominal lens, which are nearly the build's."""
        z = np.zeros(len(self.compensators))
        if not self.compensators:
            return z
        limits = [c.limit for c in self.compensators]
        if self.slopes is None:
            self.slopes = self._focus_slopes(np.zeros(len(self.tolerances)), z)
        G = self.slopes
        for k in range(12):
            r = self.residuals(d, z)
            if k:
                G = self._focus_slopes(d, z)
            new = _solve(r - np.einsum("ij,j->i", G, z), G, limits)
            moved, z = _norm(G @ (new - z)), new
            # a step leaves an error of the order of its square
            if k and moved < 1e-4 * max(1.0, _norm(r)):
                break
        return z

    def values(self, state: LensState) -> tuple[float, list[float]]:
        """(metric, its value at each field)."""
        used = self.metric.fields_of(state)
        at = [state.value(self.metric.at_field(k)) for k in used]
        weights = _weights_of(state, used)
        return float(self.metric.combine(np.array(at), weights)), at

    def build(self, d: _Numbers) -> tuple[float, list[float], str]:
        """(metric, compensators, why it has no value) of one random build."""
        try:
            if self.metric.is_rms_wavefront:
                return self._wavefront_build(d)
            z = self.refocus(d)
            value, _ = self.values(self.state(d, z))
        except ValueError as e:
            return math.nan, [], str(e)
        if not math.isfinite(value):
            return math.nan, [], "The metric is not a finite number"
        return value, z.tolist(), ""

    def _wavefront_build(self, d) -> tuple[float, list[float], str]:
        """:meth:`build` for the RMS wavefront: its compensators by a search."""
        from scipy.optimize import minimize, minimize_scalar

        why = [""]

        def rms(z):
            try:
                r = self.residuals(d, z)
            except ValueError as e:
                why[0] = str(e)
                return math.inf
            return _norm(r)

        compensators = self.compensators
        bounds = [(-(c.limit or 1e-2), c.limit or 1e-2) for c in compensators]
        if len(compensators) == 1:
            res = minimize_scalar(
                lambda z: rms([z]),
                bounds=bounds[0],
                method="bounded",
                options={"xatol": 1e-9},
            )
            z, v = [float(res.x)], float(res.fun)
        elif compensators:
            res = minimize(
                rms, np.zeros(len(compensators)), bounds=bounds, method="L-BFGS-B"
            )
            z, v = [float(x) for x in res.x], float(res.fun)
        else:
            z, v = [], rms([])
        return (v, z, "") if math.isfinite(v) else (math.nan, [], why[0])


def _weights_of(state: LensState, used: Sequence[Optional[int]]) -> np.ndarray:
    fields = state.fields
    w = np.array([1.0 if k is None else fields[k].weight for k in used])
    return w if w.sum() > 0 else np.ones(len(used))


def _norm(r: np.ndarray) -> float:
    """The root of the sum of squares, on any number of threads the same:
    BLAS splits the sum of a long vector among them."""
    if r.size <= 10_000:
        return float(np.linalg.norm(r))
    return math.sqrt(np.einsum("i,i->", r, r))


def _solve(r: np.ndarray, G: np.ndarray, limits: Sequence[Optional[float]]):
    """The z within +-limits with the least |r + G z|: that of the small
    problem |b - A z| with A'A = G'G, by sums that no threads share."""
    values, V = np.linalg.eigh(np.einsum("ij,ik->jk", G, G))
    keep = values > 1e-14 * values.max()
    root, V = np.sqrt(values[keep]), V[:, keep]
    b = -(V.T @ np.einsum("ij,i->j", G, r)) / root
    z = V @ (b / root)
    most = np.array([np.inf if v is None else v for v in limits])
    if np.any(np.abs(z) > most):
        from scipy.optimize import lsq_linear

        z = lsq_linear(root[:, None] * V.T, b, bounds=(-most, most), tol=1e-14).x
    return z


#: Seconds that a series of traced builds may take in this process before
#: others are started for it, which itself takes a few seconds.
_PATIENCE = 12.0
#: The run and function of a worker process.
_WORK: list = []


#: Settings by which linear algebra libraries start with one thread.
_ONE_THREAD = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _begin_work(function: Callable, run: _Run) -> None:
    _fasttrace.use_one_thread()  # the workers share the cores
    _WORK[:] = [function, run]


def _work(item):
    function, run = _WORK
    return function(run, item)


def _for_each(
    function: Callable, run: _Run, items: Iterable, workers: Optional[int]
) -> Iterator:
    """
    ``function(run, item)`` of each item, in order, in ``workers`` processes.
    None starts with one and takes up to 8, but no more than half the
    processors, for what is left once it turns out to take long. The results
    are the same bit for bit however many there are, and also when processes
    end early (short of memory, say): this one then does the rest.
    """
    items = list(items)
    first = 0
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) // 2))
        start = time.perf_counter()
        while first < len(items):
            yield function(run, items[first])
            first += 1
            each = (time.perf_counter() - start) / first
            if workers > 1 and each * (len(items) - first) > _PATIENCE:
                break
    rest = items[first:]
    if workers <= 1 or len(rest) < 2:
        for item in rest:
            yield function(run, item)
        return
    import multiprocessing

    workers = min(int(workers), len(rest))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),  # see optics.global_lens
        initializer=_begin_work,
        initargs=(function, run),
    ) as pool:
        # the processes start here, and read these settings when they do
        added = [name for name in _ONE_THREAD if name not in os.environ]
        os.environ.update(dict.fromkeys(added, "1"))
        try:
            size = max(1, len(rest) // (4 * workers))
            results = pool.map(_work, rest, chunksize=size)
        finally:
            for name in added:
                os.environ.pop(name, None)
        done = 0
        try:
            for result in results:
                yield result
                done += 1
        except BrokenProcessPool:
            pass
    for item in rest[done:]:
        yield function(run, item)


def _traced_build(run: _Run, d) -> tuple[float, list[float], str]:
    return run.build(d)


# =============================================================================
# The metric as a function of the errors
# =============================================================================


def _quadratic(plus, minus, zero, limits) -> tuple[np.ndarray, np.ndarray]:
    """(A, B), one row per tolerance: the values at +limit and -limit are
    zero + A limit +- ... + B limit^2."""
    L = np.asarray(limits, dtype=float)[:, None]
    return (plus - minus) / (2 * L), (plus + minus - 2 * zero) / (2 * L**2)


def _sample(run: _Run, item) -> list[np.ndarray]:
    """The numbers of every response for one (errors, compensators, name)."""
    d, z, label = item
    try:
        state = run.state(d, z)
        return [p.sample(state) for p in run.parts]
    except PupilBlocked:
        raise
    except ValueError as e:
        if not label:
            raise ValueError(f"The nominal lens: {e}") from e
        raise ValueError(f"{label}: {e} (use a smaller limit)") from e


@dataclass
class _Model:
    """
    The metric of any build, from the lens traced at each limit.

    Every number of every field's response is quadratic in each tolerance,
    as traced with the compensators where they go for that error alone. For
    errors together that is where they go too, unless one reaches its limit:
    then the response's derivative ``G`` accounts for the difference.
    """

    metric: ToleranceMetric
    parts: list[Response]
    weights: np.ndarray  # of the fields
    zero: list[np.ndarray]
    A: list[np.ndarray]
    B: list[np.ndarray]
    G: list[np.ndarray]
    compensated: Callable[[np.ndarray], np.ndarray]  # D -> compensators
    z0: np.ndarray
    ZA: np.ndarray
    ZB: np.ndarray

    def fields(self, D: np.ndarray, Z: Optional[np.ndarray] = None) -> np.ndarray:
        """(builds, fields) of the metric for rows of errors, with their
        compensators where they are known."""
        D2 = D * D
        moves, slopes = [D, D2], [self.A, self.B]
        if self.G:
            if Z is None:
                Z = self.compensated(D)
            moves.append(Z - (self.z0 + D @ self.ZA + D2 @ self.ZB))
            slopes.append(self.G)
        moved = np.concatenate(moves, axis=1)
        out = np.zeros((len(D), len(self.parts)))
        # few enough builds at a time for the processors' caches
        size = 64
        with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
            for k, part in enumerate(self.parts):
                by_error = np.concatenate([slope[k] for slope in slopes])

                def values(start: int) -> np.ndarray:
                    rows = moved[start : start + size] @ by_error
                    rows += self.zero[k]
                    return part.value(rows)

                blocks = list(pool.map(values, range(0, len(D), size)))
                out[:, k] = np.concatenate(blocks)
        return out

    def values(self, D: np.ndarray) -> np.ndarray:
        return self.metric.combine(self.fields(D), self.weights)


def _fit_model(
    run: _Run,
    compensated: Callable[[np.ndarray], np.ndarray],
    at_limits: list[np.ndarray],
    z0: np.ndarray,
    pv_waves: Sequence[float],
    step: float,
    workers: Optional[int],
) -> _Model:
    """Trace the metric's responses at every limit (``at_limits``: the
    compensators at +limit and -limit of each tolerance) and fit them."""
    K, n = len(run.tolerances), len(run.compensators)
    limits = [t.limit for t in run.tolerances]
    cases: list[tuple] = [(np.zeros(K), z0, "")]
    for k, (t, Z) in enumerate(zip(run.tolerances, at_limits)):
        for sign, z in zip((1.0, -1.0), Z):
            d = np.zeros(K)
            d[k] = sign * t.limit
            cases.append((d, z, f"{t.label} at {d[k]:g}"))
    bounded = any(c.limit is not None for c in run.compensators)
    if bounded:
        for e in np.eye(n):
            for sign in (step, -step):
                cases.append((np.zeros(K), z0 + sign * e, "a compensator"))
    nominal = run.state(*cases[0][:2])
    attempts: tuple = (pv_waves, None)
    for sizes in attempts:
        try:
            run.parts = responses(run.metric, nominal, sizes)
            rows = list(_for_each(_sample, run, cases, workers))
            break
        except PupilBlocked:
            if sizes is None:
                raise
    parts = run.parts
    zero, A, B, G = [], [], [], []
    for i in range(len(parts)):
        S = np.stack([r[i] for r in rows])
        at = S[1 : 2 * K + 1]
        a, b = _quadratic(at[::2], at[1::2], S[0], limits)
        zero.append(S[0])
        A.append(a)
        B.append(b)
        if bounded:
            moved = S[2 * K + 1 :]
            G.append((moved[::2] - moved[1::2]) / (2 * step))
    Z = np.array(at_limits).reshape(K, 2, n)
    ZA, ZB = _quadratic(Z[:, 0], Z[:, 1], z0, limits)
    used = run.metric.fields_of(nominal)
    weights = _weights_of(nominal, used)
    return _Model(run.metric, parts, weights, zero, A, B, G, compensated, z0, ZA, ZB)


#: Builds traced to check an estimate.
CHECK_BUILDS = 20
#: An estimate is called poor when it is off by more than this fraction of
#: the spread of the builds.
_POOR = 0.25


def _check_estimate(
    run: _Run, D: np.ndarray, estimated: np.ndarray, workers: Optional[int]
) -> dict:
    """The estimate for some of the builds against the same ones traced and
    refocused exactly."""
    built = list(_for_each(_traced_build, run, D, workers))
    exact = np.array([v for v, _, _ in built])
    good = np.isfinite(exact)
    out: dict[str, Any] = {
        "builds": len(built),
        "failed": int(np.sum(~good)),
        "failures": _reasons(built),
        "mean_difference": None,
        "rms_difference": None,
        "relative_difference": None,
        "poor": bool(np.any(~good)),
    }
    if good.any():
        off = estimated[good] - exact[good]
        rms = float(np.sqrt(np.mean(off**2)))
        spread = max(float(exact[good].std()), float(estimated.std()))
        # a metric that no tolerance moves is not badly estimated
        floor = 1e-6 * float(np.abs(exact[good]).max())
        out["mean_difference"] = float(off.mean())
        out["rms_difference"] = rms
        out["relative_difference"] = rms / spread if spread > floor else 0.0
        out["poor"] |= out["relative_difference"] > _POOR
    return out


def _reasons(built: Sequence[tuple]) -> list[dict]:
    """Why builds have no value, the most frequent reason first."""
    counts = Counter(why for v, _, why in built if not math.isfinite(v))
    return [{"reason": why, "builds": n} for why, n in counts.most_common(5)]


def _statistics(metric: ToleranceMetric, values: np.ndarray, nominal: float) -> dict:
    """Mean, spread, percentiles and yield of estimated builds."""
    probability = np.linspace(0.0, 1.0, 51)
    larger = metric.better == "larger"
    at = np.quantile(values, 1.0 - probability if larger else probability).tolist()
    out: dict[str, Any] = {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "percentiles": {
            str(p): metric.percentile(values, p, nominal) for p in PERCENTILES
        },
        "cumulative": {"probability": probability.tolist(), "values": at},
        "yield": None,
    }
    if metric.is_rms_wavefront:
        out["cumulative"]["rms"] = at
    if metric.has_limits:
        out["yield"] = float(np.mean(metric.passes(values)))
    return out


def _check_metric(metric: ToleranceMetric, lens: LensData) -> None:
    if metric.configuration is not None:
        raise ValueError(
            "The tolerance metric takes no configuration: the one toleranced is it"
        )
    check_surface(metric, lens.surfaces)
    names = [t.name for t in lens.python_targets]
    if metric.kind == "python" and metric.function not in names:
        raise ValueError(f'The lens has no Python target "{metric.function}"')


def analyze(
    lens: LensData,
    tolerances: list[Tolerance],
    compensators: Optional[list[Compensator]] = None,
    trials: int = 20000,
    rings: int = 6,
    seed: Optional[int] = 0,
    compensator_step: float = 1e-5,
    metric: Optional[ToleranceMetric] = None,
    check: Optional[int] = None,
    workers: Optional[int] = 1,
    configuration: int = 0,
) -> ToleranceAnalysis:
    """
    Sensitivity table and predicted performance distribution.

    ``metric`` is what is measured (default: the RMS wavefront error over the
    whole field). ``check`` random builds are traced exactly to say how good
    the estimate is: by default 20, and none for the RMS wavefront without
    limits. ``workers`` is the number of processes that trace the metric and
    these builds (None: more than one if it takes long), and
    ``configuration`` the number Python targets are told.
    """
    metric = metric or RMS_WAVEFRONT
    compensators = list(compensators if compensators is not None else [Compensator()])
    _check_metric(metric, lens)
    nominal = freeze(lens)
    probe = _Probe(nominal, rings, rim=metric.kind in MTF_PROPERTIES)
    _fitted_residuals("", nominal, probe)
    fidx = _field_index(probe)
    fw = np.array([f[2] for f in probe.fields])
    apertures = _clear_apertures(lens, probe)
    cases = _compensator_cases(nominal, compensators, compensator_step)
    n = len(cases)
    cases += _limit_cases(nominal, tolerances, apertures)
    r0, *rest = _traced(nominal, cases, probe)
    m = r0.size
    G = np.zeros((m, len(compensators)))
    for k, (rp, rm) in enumerate(zip(rest[:n:2], rest[1:n:2])):
        G[:, k] = (rp - rm) / (2 * compensator_step)
    limits = [c.limit for c in compensators]
    A = np.zeros((len(tolerances), m))
    B = np.zeros((len(tolerances), m))
    traced = list(zip(rest[n::2], rest[n + 1 :: 2]))
    for k, (t, (rp, rm)) in enumerate(zip(tolerances, traced)):
        A[k] = (rp - rm) / (2 * t.limit)
        B[k] = (rp + rm - 2 * r0) / (2 * t.limit**2)
    (r0c,), Z0 = _compensate(r0[None, :], G, limits)
    base = float(np.linalg.norm(r0c))
    at_limits = [_compensate(np.stack(pair), G, limits) for pair in traced]
    # Monte Carlo on the model
    rng = np.random.default_rng(seed)
    D = (
        np.stack([_draw(t, rng, trials) for t in tolerances], axis=1)
        if tolerances
        else np.zeros((trials, 0))
    )
    R = r0 + D @ A + (D * D) @ B
    Rc, Z = _compensate(R, G, limits)
    per_field = _rms_per_field(Rc, fidx, fw)
    nominal_field_rms = _rms_per_field(r0c[None, :], fidx, fw)[0].tolist()
    run = _Run(
        nominal,
        list(tolerances),
        compensators,
        metric,
        probe,
        apertures,
        [s.semi_diameter for s in resolve(lens).surfaces],
        configuration,
    )
    run.finish()
    model = None
    if metric.is_rms_wavefront:
        values, value0 = np.linalg.norm(Rc, axis=1), base
        fields, nominal_fields = list(range(fw.size)), nominal_field_rms
        ends = [[float(np.linalg.norm(v)) for v in comp] for comp, _ in at_limits]
    else:

        def compensated(d: np.ndarray) -> np.ndarray:
            return _compensate(r0 + d @ A + (d * d) @ B, G, limits)[1]

        del R, Rc
        # the peak-to-valley of a wavefront is about 5 times its RMS
        sizes = [
            5.0 * float(np.percentile(np.nan_to_num(v), PERCENTILES[2]))
            for v in per_field.T
        ]
        model = _fit_model(
            run,
            compensated,
            [z for _, z in at_limits],
            Z0[0],
            sizes,
            compensator_step,
            workers,
        )
        K = len(tolerances)
        corners = np.zeros((2 * K + 1, K))
        for k, t in enumerate(tolerances):
            corners[2 * k + 1 : 2 * k + 3, k] = t.limit, -t.limit
        first = model.fields(corners, np.concatenate([Z0, *(z for _, z in at_limits)]))
        value0, *flat = metric.combine(first, model.weights).tolist()
        ends = [flat[2 * k : 2 * k + 2] for k in range(K)]
        state = run.state(np.zeros(K), Z0[0])
        fields = [k for k in metric.fields_of(state) if k is not None]
        nominal_fields = first[0].tolist() if fields else []
        per_field = model.fields(D, Z)
        values = metric.combine(per_field, model.weights)
    rows = []
    for t, (plus, minus), (_, Zt) in zip(tolerances, ends, at_limits):
        row = {
            "tolerance": t.label,
            "kind": t.kind,
            "surface": t.surface,
            "last_surface": t.last_surface,
            "limit": t.limit,
            "plus": plus,
            "minus": minus,
            "change_plus": plus - value0,
            "change_minus": minus - value0,
            "loss": max(metric.loss(plus, value0), metric.loss(minus, value0)),
            "compensation_plus": Zt[0].tolist(),
            "compensation_minus": Zt[1].tolist(),
        }
        if metric.is_rms_wavefront:
            row.update(rms_plus=plus, rms_minus=minus)
        rows.append(row)
    rss = math.sqrt(
        sum(max(abs(r["change_plus"]), abs(r["change_minus"])) ** 2 for r in rows)
    )
    if check is None:
        plain = metric.is_rms_wavefront and not metric.has_limits
        check = 0 if plain or not tolerances else CHECK_BUILDS
    checked = None
    if check:
        k = min(check, trials)
        checked = _check_estimate(run, D[:k], values[:k], workers)
    return ToleranceAnalysis(
        nominal_rms=base,
        nominal_field_rms=nominal_field_rms,
        sensitivities=rows,
        rss_increase=rss,
        predicted=_statistics(metric, values, value0),
        predicted_fields=[
            {str(p): metric.percentile(per_field[:, k], p, v0) for p in PERCENTILES}
            for k, v0 in enumerate(nominal_fields)
        ],
        compensators=[
            {
                "compensator": (
                    c.kind if c.surface is None else f"thickness S{c.surface}"
                ),
                # the refocus of the nominal lens itself (best focus need
                # not be the image plane), and what tolerances add to it
                "nominal": float(Z0[0, k]),
                "mean": float(Z[:, k].mean()),
                "std": float(Z[:, k].std()),
                "max_abs": float(np.max(np.abs(Z[:, k]))),
                "max_change": float(np.max(np.abs(Z[:, k] - Z0[0, k]))),
            }
            for k, c in enumerate(compensators)
        ],
        trials=trials,
        vignetting=list(probe.pupils),
        reduced_fields=probe.reduced_fields,
        metric=metric,
        nominal=value0,
        fields=fields,
        nominal_fields=nominal_fields,
        check=checked,
        _model=model,
        _r0=r0,
        _A=A,
        _B=B,
        _G=G,
        _limits=limits,
        _tolerances=list(tolerances),
    )


def inverse_limits(analysis: ToleranceAnalysis, total_increase: float) -> list[dict]:
    """
    Inverse sensitivity: the limit for each tolerance at which it alone
    worsens the metric by total_increase / sqrt(K) (an equal share of an RSS
    budget over K tolerances), from the fitted model: raises an RMS, lowers
    an MTF, moves a focal length either way. Limits far beyond those analysed
    are extrapolations of the model.
    """
    from scipy.optimize import brentq

    K = len(analysis._tolerances)
    share = total_increase / math.sqrt(max(K, 1))
    (r0c,), _ = _compensate(analysis._r0[None, :], analysis._G, analysis._limits)
    base = float(np.linalg.norm(r0c))
    model, metric = analysis._model, analysis.metric

    def change(k, d):
        if model is not None:
            row = np.zeros((1, K))
            row[0, k] = d
            return float(metric.loss(model.values(row)[0], analysis.nominal))
        r = analysis._r0 + analysis._A[k] * d + analysis._B[k] * d * d
        (rc,), _ = _compensate(r[None, :], analysis._G, analysis._limits)
        return float(np.linalg.norm(rc)) - base

    out = []
    for k, t in enumerate(analysis._tolerances):

        def worst(d):
            return max(change(k, d), change(k, -d)) - share

        hi = t.limit
        while worst(hi) < 0 and hi < 1e3 * t.limit:
            hi *= 2
        lim = brentq(worst, 1e-12 * t.limit, hi) if worst(hi) >= 0 else math.inf
        out.append(
            {
                "tolerance": t.label,
                "limit": lim,
                "analysed_limit": t.limit,
                "extrapolated": bool(lim > t.limit * 1.5),
            }
        )
    return out


# =============================================================================
# Reference Monte Carlo
# =============================================================================


def _yield_range(passed: int, builds: int) -> list[float]:
    """The 95 % confidence interval (Wilson's) of a yield counted on a
    number of builds."""
    z = 1.959964
    p = passed / builds
    scale = 1 + z * z / builds
    middle = (p + z * z / (2 * builds)) / scale
    half = z / scale * math.sqrt(p * (1 - p) / builds + (z / (2 * builds)) ** 2)
    # the counted share is in it, whatever round-off does at 0 and 1
    return [max(0.0, min(p, middle - half)), min(1.0, max(p, middle + half))]


def monte_carlo(
    lens: LensData,
    tolerances: list[Tolerance],
    compensators: Optional[list[Compensator]] = None,
    trials: int = 100,
    rings: int = 6,
    seed: Optional[int] = 0,
    metric: Optional[ToleranceMetric] = None,
    workers: Optional[int] = 1,
    configuration: int = 0,
) -> dict:
    """
    Exact Monte Carlo: each trial is perturbed, traced, its compensators
    re-optimized on the traced RMS wavefront, and its ``metric`` evaluated
    (the other parameters are as for :func:`analyze`).

    A build that cannot be traced, or on which the metric has no value, is
    counted in ``failed_trials``, with the reasons in ``failures``. It has no
    part in the mean, the spread and the percentiles, and does not pass: the
    ``yield`` is of all builds.
    """
    metric = metric or RMS_WAVEFRONT
    compensators = list(compensators if compensators is not None else [Compensator()])
    _check_metric(metric, lens)
    nominal = freeze(lens)
    probe = _Probe(nominal, rings, rim=metric.kind in MTF_PROPERTIES)
    _fitted_residuals("", nominal, probe)
    apertures = _clear_apertures(lens, probe)
    for t in tolerances:
        try:
            for label, L in _limit_cases(nominal, [t], apertures):
                _fitted_residuals(label, L, probe)
        except ValueError:
            pass  # trials near a limit the lens cannot take count as failed
    run = _Run(
        nominal,
        list(tolerances),
        compensators,
        metric,
        probe,
        apertures,
        [s.semi_diameter for s in resolve(lens).surfaces],
        configuration,
    )
    run.finish()
    value0 = math.nan
    if metric.better == "nominal":  # what the percentiles are counted from
        still = np.zeros(len(tolerances))
        value0 = run.values(run.state(still, run.refocus(still)))[0]
    rng = np.random.default_rng(seed)
    D = np.stack([_draw(t, rng, trials) for t in tolerances], axis=1)
    built = list(_for_each(_traced_build, run, D, workers))
    values = [v for v, _, _ in built if math.isfinite(v)]
    failed = trials - len(values)
    arr = np.array(values)
    out: dict[str, Any] = {
        "metric": metric.model_dump(exclude_none=True),
        "better": metric.better,
        "units": metric.units,
        "trials": len(values),
        "failed_trials": failed,
        "failures": _reasons(built),
        "values": values,
        "mean": float(arr.mean()) if arr.size else math.nan,
        "std": float(arr.std()) if arr.size else math.nan,
        "percentiles": (
            {str(p): metric.percentile(arr, p, value0) for p in PERCENTILES}
            if arr.size
            else {}
        ),
        "yield": None,
        "yield_range": None,
        "compensation": [z for v, z, _ in built if math.isfinite(v)],
        "vignetting": list(probe.pupils),
        "reduced_fields": probe.reduced_fields,
    }
    if metric.is_rms_wavefront:
        out["rms"] = values
    if metric.has_limits:
        passed = int(np.sum(metric.passes(arr)))
        out["yield"] = passed / trials
        out["yield_range"] = _yield_range(passed, trials)
    return out


# =============================================================================
# Starting tolerance set
# =============================================================================


def elements(lens: LensData) -> list[tuple[int, int]]:
    """(first, last surface) of each glass element: from a surface entering
    glass from air to the surface leaving it (cemented groups are one)."""
    out, start = [], None
    medium = None
    for i, s in enumerate(lens.surfaces):
        if s.surface_type == "coordinate_break" or s.material == "MIRROR":
            continue
        if medium is None and s.material is not None and start is None:
            start = i
        if start is not None and s.material is None:
            out.append((start, i))
            start = None
        medium = s.material
    return out


def default_tolerances(
    lens: LensData,
    fringes: float = 3.0,
    thickness: float = 0.05e-3,
    index: float = 0.0005,
    abbe_fraction: float = 0.005,
    element_decenter: float = 0.025e-3,
    element_tilt: float = math.radians(1 / 60),
    surface_tilt: float = math.radians(1 / 60),
) -> list[Tolerance]:
    """
    A starting tolerance set for every element. The default values are
    editable starting points of the kind used for commercial-precision
    optics, not a standard: set them from the fabricator's capabilities.
    """
    from .materials import abbe_number

    out: list[Tolerance] = []
    for first, last in elements(lens):
        for i in range(first, last + 1):
            s = lens.surfaces[i]
            if s.radius:
                out.append(Tolerance(kind="DLF", surface=i, limit=fringes))
            if i < last:
                out.append(Tolerance(kind="DLT", surface=i, limit=thickness))
                if s.material != "MIRROR":
                    out.append(Tolerance(kind="DLN", surface=i, limit=index))
                    vd = abbe_number(s.material) if s.material else None
                    if vd:
                        out.append(
                            Tolerance(kind="DLV", surface=i, limit=abbe_fraction * vd)
                        )
            if i > first:
                out.append(Tolerance(kind="TRX", surface=i, limit=surface_tilt))
                out.append(Tolerance(kind="TRY", surface=i, limit=surface_tilt))
        if any(lens.surfaces[i].material == "MIRROR" for i in range(first, last + 1)):
            continue  # element tolerances do not span mirrors (see _check)
        misalign: tuple[tuple[ToleranceKind, float], ...] = (
            ("DLX", element_decenter),
            ("DLY", element_decenter),
            ("BTX", element_tilt),
            ("BTY", element_tilt),
        )
        for kind, lim in misalign:
            out.append(
                Tolerance(kind=kind, surface=first, last_surface=last, limit=lim)
            )
    return out
