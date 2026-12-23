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

Performance is the RMS wavefront error in waves, piston and tilt removed,
over the field table and wavelengths (their weights) on a Gaussian pupil
quadrature; only the stop limits the beam. The composite is
sqrt(sum_f w_f RMS_f^2) with the field weights normalised.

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
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field, model_validator

from . import raytrace as rt
from .fields import (
    gaussian_pupil,
    pupil_samples,
    resolve_fields,
    wavelength_weights,
)
from .lens_data import (
    LensData,
    LensSurface,
    _build,
    _merit_system,
    _seq_index,
    _stop_semi,
    resolve,
)
from .materials import parse_perturbed_glass, perturbed_glass_name
from .pupil import vignetted_pupil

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
#: Air space (m) opened where an element touches the next surface.
_CONTACT_GAP = 1e-6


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
    variables or constraints)."""
    out = resolve(lens, fill_apertures=False)
    for s in out.surfaces:
        s.solves = {}
        s.pickups = {}
        s.variables = []
    out.constraints = []
    return LensData.model_validate(out.model_dump())


def _open_contacts(lens: LensData) -> LensData:
    """
    The lens with a :data:`_CONTACT_GAP` between each element and a surface
    listed as touching it from behind. An element tilts about its first
    vertex, which puts its last one nanometres past such a surface, and rays
    are not traced backwards. A stop or other plane in air moves within its
    air space, which changes nothing; a surface with glass behind it gains
    that much air in front.
    """
    out = lens.model_copy(deep=True)
    rows = out.surfaces
    if any(s.material == "MIRROR" for s in rows):
        return lens  # the direction of a zero thickness is not known
    for _, last in elements(lens):
        if last + 1 >= len(rows) or rows[last].thickness != 0:
            continue
        touching = rows[last + 1]
        if touching.surface_type == "coordinate_break":
            continue
        rows[last].thickness = _CONTACT_GAP
        if (
            touching.surface_type == "standard"
            and not touching.radius
            and touching.material is None
            and touching.thickness > _CONTACT_GAP
        ):
            touching.thickness -= _CONTACT_GAP
    return out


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
    DLF when no test diameter is given.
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
    # coordinate breaks, innermost span first so nested breaks wrap correctly
    start = {i: rows[i] for i in range(len(rows))}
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
    return lens.model_copy(update={"surfaces": rows})


# =============================================================================
# Wavefront performance
# =============================================================================


#: Kept between the reduced pupil and the first ray that fails, as a
#: fraction of the pupil's semi-axis, for errors acting together.
_PUPIL_MARGIN = 0.02
#: A tolerance limit may cost up to this fraction of a field's pupil area.
_MAX_PUPIL_LOSS = 0.25


class _Blocked(ValueError):
    """Rays of a field do not pass the lens."""

    def __init__(self, field_index: int):
        super().__init__(f"Rays fail in the perturbed system (field {field_index + 1})")
        self.field_index = field_index


class _Probe:
    """Fields, wavelengths and pupil samples of a tolerancing run."""

    def __init__(self, lens: LensData, rings: int):
        system = _merit_system(lens)
        tracing, fields = resolve_fields(system)
        total = sum(f.weight for f in fields) or 1.0
        self.rings = rings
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
            px, py, w = pupil_samples(self.rings, vignetting)
            out.append((*point, px[1:], py[1:], w[1:]))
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
    th = np.arange(48) * (2 * np.pi / 48)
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
        scale = low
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
        for hx, hy, _, px, py, _ in probe.fields:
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
    nominal = _open_contacts(freeze(lens))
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
    # model, for inverse sensitivity
    _r0: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _A: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _B: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _G: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _limits: list = field(repr=False, default_factory=list)
    _tolerances: list = field(repr=False, default_factory=list)

    def to_dict(self) -> dict:
        """The report without the fitted model arrays (units: waves)."""
        return {
            "units": "waves",
            "nominal_rms": self.nominal_rms,
            "nominal_field_rms": self.nominal_field_rms,
            "sensitivities": self.sensitivities,
            "rss_increase": self.rss_increase,
            "predicted": self.predicted,
            "predicted_fields": self.predicted_fields,
            "compensators": self.compensators,
            "trials": self.trials,
            "vignetting": self.vignetting,
            "reduced_fields": self.reduced_fields,
        }


def analyze(
    lens: LensData,
    tolerances: list[Tolerance],
    compensators: Optional[list[Compensator]] = None,
    trials: int = 20000,
    rings: int = 6,
    seed: Optional[int] = 0,
    compensator_step: float = 1e-5,
) -> ToleranceAnalysis:
    """Sensitivity table and predicted performance distribution."""
    compensators = list(compensators if compensators is not None else [Compensator()])
    nominal = _open_contacts(freeze(lens))
    probe = _Probe(nominal, rings)
    _fitted_residuals("", nominal, probe)
    fidx = _field_index(probe)
    fw = np.array([f[2] for f in probe.fields])
    cases = _compensator_cases(nominal, compensators, compensator_step)
    n = len(cases)
    cases += _limit_cases(nominal, tolerances, _clear_apertures(lens, probe))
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
    rows = []
    for t, (rp, rm) in zip(tolerances, traced):
        comp, Z = _compensate(np.stack([rp, rm]), G, limits)
        plus, minus = (float(np.linalg.norm(v)) for v in comp)
        rows.append(
            {
                "tolerance": t.label,
                "kind": t.kind,
                "surface": t.surface,
                "last_surface": t.last_surface,
                "limit": t.limit,
                "rms_plus": plus,
                "rms_minus": minus,
                "change_plus": plus - base,
                "change_minus": minus - base,
                "compensation_plus": Z[0].tolist(),
                "compensation_minus": Z[1].tolist(),
            }
        )
    rss = math.sqrt(
        sum(max(abs(r["change_plus"]), abs(r["change_minus"])) ** 2 for r in rows)
    )
    # Monte Carlo on the model
    rng = np.random.default_rng(seed)
    D = (
        np.stack([_draw(t, rng, trials) for t in tolerances], axis=1)
        if tolerances
        else np.zeros((trials, 0))
    )
    R = r0 + D @ A + (D * D) @ B
    Rc, Z = _compensate(R, G, limits)
    rms = np.linalg.norm(Rc, axis=1)
    per_field = _rms_per_field(Rc, fidx, fw)
    probs = np.linspace(0.0, 1.0, 51)
    predicted = {
        "mean": float(rms.mean()),
        "std": float(rms.std()),
        "percentiles": {str(p): float(np.percentile(rms, p)) for p in PERCENTILES},
        "cumulative": {
            "probability": probs.tolist(),
            "rms": np.quantile(rms, probs).tolist(),
        },
    }
    return ToleranceAnalysis(
        nominal_rms=base,
        nominal_field_rms=_rms_per_field(r0c[None, :], fidx, fw)[0].tolist(),
        sensitivities=rows,
        rss_increase=rss,
        predicted=predicted,
        predicted_fields=[
            {str(p): float(np.percentile(per_field[:, k], p)) for p in PERCENTILES}
            for k in range(fw.size)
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
    raises the composite RMS by total_increase / sqrt(K) (an equal share of
    an RSS budget over K tolerances), from the fitted model. Limits far
    beyond those analysed are extrapolations of the model.
    """
    from scipy.optimize import brentq

    K = len(analysis._tolerances)
    share = total_increase / math.sqrt(max(K, 1))
    (r0c,), _ = _compensate(analysis._r0[None, :], analysis._G, analysis._limits)
    base = float(np.linalg.norm(r0c))

    def change(k, d):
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


def monte_carlo(
    lens: LensData,
    tolerances: list[Tolerance],
    compensators: Optional[list[Compensator]] = None,
    trials: int = 100,
    rings: int = 6,
    seed: Optional[int] = 0,
) -> dict:
    """Exact Monte Carlo: each trial is perturbed, traced, and its
    compensators re-optimized on the traced RMS."""
    from scipy.optimize import minimize, minimize_scalar

    compensators = list(compensators if compensators is not None else [Compensator()])
    nominal = _open_contacts(freeze(lens))
    probe = _Probe(nominal, rings)
    _fitted_residuals("", nominal, probe)
    apertures = _clear_apertures(lens, probe)
    for t in tolerances:
        try:
            for label, L in _limit_cases(nominal, [t], apertures):
                _fitted_residuals(label, L, probe)
        except ValueError:
            pass  # trials near a limit the lens cannot take count as failed
    rng = np.random.default_rng(seed)
    D = np.stack([_draw(t, rng, trials) for t in tolerances], axis=1)
    values, failed, adjust = [], 0, []
    for d in D:
        pert = list(zip(tolerances, d))

        def rms(z):
            try:
                r = residuals(
                    apply(
                        nominal, pert, list(zip(compensators, z)), apertures=apertures
                    ),
                    probe,
                )
            except ValueError:
                return math.inf
            return float(np.linalg.norm(r))

        bounds = [(-(c.limit or 1e-2), c.limit or 1e-2) for c in compensators]
        if len(compensators) == 1:
            res = minimize_scalar(
                lambda z: rms([z]),
                bounds=bounds[0],
                method="bounded",
                options={"xatol": 1e-9},
            )
            z, v = [res.x], res.fun
        elif compensators:
            res = minimize(
                rms, np.zeros(len(compensators)), bounds=bounds, method="L-BFGS-B"
            )
            z, v = list(res.x), res.fun
        else:
            z, v = [], rms([])
        if not math.isfinite(v):
            failed += 1
            continue
        values.append(v)
        adjust.append(z)
    arr = np.array(values)
    return {
        "trials": len(values),
        "failed_trials": failed,
        "rms": values,
        "mean": float(arr.mean()) if arr.size else math.nan,
        "std": float(arr.std()) if arr.size else math.nan,
        "percentiles": (
            {str(p): float(np.percentile(arr, p)) for p in PERCENTILES}
            if arr.size
            else {}
        ),
        "compensation": adjust,
        "vignetting": list(probe.pupils),
        "reduced_fields": probe.reduced_fields,
    }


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
