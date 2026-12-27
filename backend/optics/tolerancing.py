"""
Fast tolerancing of a lens prescription (in the manner of Code V's TOR).

Tolerances are named as in Code V:

- DLF radius error in fringes of power at ``test_wavelength`` over
  ``test_diameter`` (default: the surface's clear aperture): the conic sag
  at D/2 changes by exactly N lambda / 2 (paraxially dc = 4 N lambda / D^2);
- DFA, DFS irregularity of the surface, what its error is beyond one of the
  radius, in the same fringes over the same diameter D, as the
  peak-to-valley value: N fringes are N lambda / 2 of sag between the highest
  and the lowest point. DFA is astigmatic along a random direction, DFS
  symmetric about the axis (see :func:`_figure_of`);
- DLR radius error (m); DLT thickness after the surface (m);
- DLN, DLV index and Abbe-number errors of the glass after the surface
  (the catalog dispersion is kept, see ``materials.perturbed_glass_name``);
- DSX, DSY surface decenter (m); TRX, TRY surface tilt (rad);
- DLX, DLY element decenter (m); BTX, BTY element tilt (rad) about the
  element's first vertex, for the surfaces ``surface`` .. ``last_surface``.

Decenters and tilts are applied with a coordinate break before the surfaces
and an exact inverse after them, so everything after is on the original
axis. An irregularity is added to the sag of the surface, whatever its type,
and rays meet the whole shape. Before tolerancing, solves and pickups are
frozen at their values: each surface is made independently, and only
compensators move. The compensators are the back focus (the thickness to the
image), any other thicknesses, and what centres a lens: elements, groups and
mirrors moved sideways or tilted, and a tilt of the image plane, each in two
directions (:class:`Compensator`).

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
field must not be improved by defocusing the others. As soon as one of them
centres something the fields are taken on all sides of the axis, for the
compensators and for the metric (``whole_field``): the points listed on one
side stand for the others only while the lens is the same all round.
Compensators that do the same to a lens share what there is to do, and one that
does nothing stays where it is (both in :mod:`optics.tolerance_centring`).

Many lenses cannot pass the whole pupil at the edge of the field: outer rays
miss a surface or reflect totally whatever the clear apertures. The pupil of
such a field is reduced to an ellipse (Code V's vignetting factors) that the
lens passes as given and at every tolerance limit, the same for every trace
of the run, and the fields concerned are reported (``reduced_fields``). A
limit that alone costs much of the pupil is an error naming the tolerance.

The fast analysis traces each tolerance at +limit and -limit and the
compensators by central differences, which gives a model of the wavefront
residual vector r, to second order in the tolerances d and the compensators z:
r(d, z) = r0 + sum_k (a_k d_k + b_k d_k^2) + sum_{j<k} c_jk d_j d_k + G z +
sum_k d_k F_k z + z H z / 2. The cross terms c, F and H are those of all
pairs: they come from the rays of the lens with each error alone, by the
theory in :mod:`optics.tolerance_pairs`, and no pair is traced or picked. A
tolerance to which that theory does not apply has none
(``without_cross_terms`` names it). An astigmatic irregularity of any
direction is the sum of two, along x and 45 degrees from it: these are two of
the d_k (:class:`_Errors`), and a build draws its size and its direction. The
sensitivity table has it at the direction that does most harm. Compensators
are set by least squares within their limits. The sensitivity table uses the
traced wavefronts at the limits; the statistics come from Monte Carlo on the
model, which needs no further tracing. :func:`monte_carlo` is the reference: it
perturbs, traces and re-optimizes the compensators exactly for every trial.

For another metric the lens is traced again at every limit, with the
compensators where that model puts them, and what is interpolated in the same
way is not the metric but numbers that follow the errors smoothly and give it
(:mod:`optics.tolerance_metric`): the phases of the MTF's overlap integral,
the ray errors of a spot, and the value itself of anything else. The first two
get their cross terms from the wavefront's. Of a value itself, some random
builds tell whether it needs any, and which errors take part; the lens is then
traced with the pairs of those. The estimate is then compared with some builds
traced exactly (``check``), and says so when it is poor.

A zoom lens can be toleranced at several positions in one run
(``configurations``). An error is one of the lens: the same number of fringes
over the surface's one clear aperture, the same change of an index, a
thickness, a tilt or a decenter at every position. The error of a space that
zooms adds to the length it has at each. Solves and pickups are frozen at the
values of each position. A compensator is set once, by one amount for all
positions, where the mean square over all of them (by the weights of the
configurations) is least: that is how a lens is built that stays in focus as
it zooms, and it never promises more than the lens can do. With
``per_position`` it is set anew at each, as by an autofocus. This is the same
in the sensitivities, the estimate and the Monte Carlo runs. Each build is
drawn once and measured everywhere, so what the positions have in common
stays in the statistics: the yield is the share of builds that pass at every
position, not the product of the separate yields.
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    Literal,
    Optional,
    Sequence,
    Union,
)

import numpy as np
from pydantic import BaseModel, Field, model_validator

from . import _fasttrace
from . import raytrace as rt
from .base import SurfacePlacement
from .fields import (
    gaussian_pupil,
    pupil_samples,
    resolve_fields,
    wavelength_weights,
)
from .lens_data import (
    FIELD_PROPERTIES,
    MTF_PROPERTIES,
    SHAPED_TYPES,
    LensData,
    LensSurface,
    _CB_PARAMS,
    _build,
    _merit_system,
    _seq_index,
    _stop_semi,
    check_surface,
    configured,
    placement_of,
    resolve,
    with_pupil_diameter,
)
from .placement import angles, axis_frame, surface_frame
from .materials import parse_perturbed_glass, perturbed_glass_name
from .models import FieldPoint
from .mtf_analysis import PupilBlocked, _product
from .pupil import vignetted_pupil
from .targets import LensState
from .tolerance_centring import AT_LIMIT, Hold, all_sides
from .tolerance_metric import (
    RMS_PROPERTIES,
    RMS_WAVEFRONT,
    Response,
    ToleranceMetric,
    responses,
)

if TYPE_CHECKING:
    from .tolerance_pairs import PairTerms, ValueTerms

ToleranceKind = Literal[
    "DLF",
    "DFA",
    "DFS",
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
#: Irregularities of a surface.
FIGURE_KINDS = ("DFA", "DFS")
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
    test_wavelength: float = Field(
        default=546.07e-9, description="DLF, DFA and DFS only (m)"
    )
    test_diameter: Optional[float] = Field(
        default=None,
        description="DLF, DFA and DFS only (m; default: the clear aperture)",
    )
    orientation: Optional[float] = Field(
        default=None,
        description="DFA only: the direction, from x towards y (rad), in which "
        "a positive error is highest (default: random in every build)",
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
        if self.orientation is not None and self.kind != "DFA":
            raise ValueError(f"{self.kind} has no orientation")
        return self

    @property
    def label(self) -> str:
        if self.kind in ELEMENT_KINDS:
            return f"{self.kind} S{self.surface}..S{self.last_surface}"
        if self.orientation is not None:
            angle = math.degrees(self.orientation)
            return f"{self.kind} S{self.surface} ({angle:.6g} deg)"
        return f"{self.kind} S{self.surface}"

    @property
    def turns(self) -> bool:
        """Whether every build has it along another direction."""
        return self.kind == "DFA" and self.orientation is None


#: Compensators that move elements or the image plane aside or tilt them.
CENTRING_KINDS = ("decenter", "tilt", "image_tilt")
#: Kinds of error that move surfaces as such a compensator does: for one
#: surface, and for a group of them.
_ADJUSTED: dict[tuple[str, str], tuple[ToleranceKind, ToleranceKind]] = {
    ("decenter", "x"): ("DSX", "DLX"),
    ("decenter", "y"): ("DSY", "DLY"),
    ("tilt", "x"): ("TRX", "BTX"),
    ("tilt", "y"): ("TRY", "BTY"),
}
#: How far one might go (m, rad): it does nothing if that changes nothing.
_REACH = {"decenter": 1e-3, "tilt": math.radians(1.0), "image_tilt": math.radians(1.0)}


class Compensator(BaseModel):
    """
    An adjustment made after assembly, by at most +-``limit`` (None = free):

    - ``back_focus``, ``thickness``: the thickness to the image, or after the
      surface ``surface`` (m);
    - ``decenter`` (m), ``tilt`` (rad): of the surfaces ``surface`` ..
      ``last_surface``, an element or a group, or of a mirror by itself. They
      move as with the errors DLX, DLY, BTX and BTY: a tilt is about the vertex
      of the first one. Two adjustments, along or about x and y, each with
      the limit, unless ``axis`` names one;
    - ``image_tilt`` (rad): of the image plane about the image's vertex, about
      x and y likewise.

    It is set once, by one amount for all zoom positions of a run, or with
    ``per_position`` anew at each of them.
    """

    kind: Literal["back_focus", "thickness", "decenter", "tilt", "image_tilt"] = (
        "back_focus"
    )
    surface: Optional[int] = Field(default=None, ge=0)
    last_surface: Optional[int] = Field(
        default=None,
        description="decenter and tilt: the last surface that moves with the "
        "first (default: that one alone, which must then be a mirror)",
    )
    axis: Optional[Literal["x", "y"]] = Field(
        default=None,
        description="decenter: along, tilt and image_tilt: about this axis only "
        "(default: both)",
    )
    limit: Optional[float] = Field(
        default=None, gt=0, description="m, or rad for tilt and image_tilt"
    )
    per_position: bool = Field(
        default=False,
        description="Set anew at each zoom position (default: once for all)",
    )

    @model_validator(mode="after")
    def _check(self):
        if (self.kind in ("back_focus", "image_tilt")) != (self.surface is None):
            raise ValueError(
                f"A {self.kind} compensator "
                + ("needs a surface" if self.surface is None else "takes no surface")
            )
        if self.last_surface is not None:
            if self.kind not in ("decenter", "tilt"):
                raise ValueError(f"A {self.kind} compensator takes no last_surface")
            if self.surface is not None and self.last_surface < self.surface:
                raise ValueError("last_surface precedes surface")
        if self.axis is not None and not self.centres:
            raise ValueError(f"A {self.kind} compensator has no axis")
        return self

    @property
    def centres(self) -> bool:
        """Whether it moves something off the axis."""
        return self.kind in CENTRING_KINDS

    @property
    def units(self) -> str:
        return "rad" if self.kind in ("tilt", "image_tilt") else "m"

    @property
    def last(self) -> Optional[int]:
        return self.surface if self.last_surface is None else self.last_surface

    @property
    def label(self) -> str:
        if not self.centres:
            return self.kind if self.surface is None else f"thickness S{self.surface}"
        parts = [self.kind.replace("_", " ")]
        if self.axis:
            parts.append(self.axis)
        if self.surface is not None:
            many = self.last != self.surface
            parts.append(
                f"S{self.surface}..S{self.last}" if many else f"S{self.surface}"
            )
        return " ".join(parts)

    def directions(self) -> list["Compensator"]:
        """The adjustments it is, each one number."""
        if not self.centres or self.axis:
            return [self]
        return [self.model_copy(update={"axis": axis}) for axis in ("x", "y")]

    def as_tolerance(self, limit: float = 1.0) -> Tolerance:
        """The error that moves the surfaces as this decenter or tilt does."""
        assert self.surface is not None and self.axis is not None
        one, many = _ADJUSTED[self.kind, self.axis]
        if self.last == self.surface:
            return Tolerance(kind=one, surface=self.surface, limit=limit)
        return Tolerance(
            kind=many, surface=self.surface, last_surface=self.last, limit=limit
        )

    def step(self, length: float) -> float:
        """A small move of it for one of a thickness of ``length`` (m)."""
        return 10.0 * length if self.units == "rad" else length


def _adjustments(compensators: Optional[Sequence[Compensator]]) -> list[Compensator]:
    """The compensators of a run (default: the back focus), each of one
    direction: every number of ``compensation`` in a result is one of these."""
    given = [Compensator()] if compensators is None else compensators
    return [one for c in given for one in c.directions()]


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
    if t.kind in FIGURE_KINDS and s.surface_type not in SHAPED_TYPES:
        raise ValueError(f"{t.label}: a {s.surface_type} surface has no figure")
    if t.kind in ("DLN", "DLV") and (s.material is None or s.material == "MIRROR"):
        raise ValueError(f"{t.label}: no glass after surface {t.surface}")
    if t.kind in ELEMENT_KINDS and any(
        lens.surfaces[k].material == "MIRROR" for k in range(t.surface, last + 1)
    ):
        raise ValueError(f"{t.label}: element tolerances do not span mirrors")


def _check_adjustments(
    lens: LensData, compensators: Sequence[Compensator], tolerances: Sequence[Tolerance]
) -> None:
    """ValueError for tilts and decenters that no lens can be built with."""
    n = len(lens.surfaces)
    groups = [(t.label, t) for t in tolerances if t.kind in _MISALIGN]
    for c in compensators:
        if c.kind not in ("decenter", "tilt"):
            continue
        assert c.surface is not None and c.last is not None
        if c.last >= n:
            raise ValueError(f"{c.label}: the lens has {n} surfaces")
        s = lens.surfaces[c.surface]
        if c.last_surface is None and s.material not in (None, "MIRROR"):
            raise ValueError(
                f"{c.label}: give last_surface, where the element that moves ends"
            )
        moved = c.as_tolerance()
        try:
            _check(lens, moved)
        except ValueError as e:
            raise ValueError(f"{c.label}: {str(e).partition(': ')[2]}") from e
        for label, t in groups:
            first, last = t.surface, t.last_surface or t.surface
            if first < c.surface <= last < c.last or c.surface < first <= c.last < last:
                raise ValueError(
                    f"{c.label} and {label} share some surfaces, and neither has "
                    "all of the other's: such groups cannot move by themselves"
                )
        groups.append((c.label, moved))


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


def _test_semi(
    t: Tolerance, apertures: Optional[Sequence[Optional[float]]], surface: LensSurface
) -> float:
    """Half the diameter over which the fringes of ``t`` count."""
    semi = (
        t.test_diameter / 2
        if t.test_diameter
        else (apertures[t.surface] if apertures else surface.semi_diameter)
    )
    if not semi:
        raise ValueError(f"{t.label}: needs a test diameter")
    return semi


def _figure_of(t: Tolerance, semi: float) -> tuple[float, float, float, float]:
    """
    The figure error (:class:`~optics.raytrace.FiguredShape`) of one fringe of
    an irregularity. With rho the height over ``semi``, half the test diameter,
    and theta the direction from x towards y, N fringes add to the sag

    - DFA: N lambda / 4 rho^2 cos 2 (theta - orientation), the Zernike term of
      astigmatism: highest at the edge along the orientation, lowest at the
      edge across it, and without any power;
    - DFS: 2 N lambda (rho^4 - rho^2), the Zernike term of spherical
      aberration less a constant, so that the vertex stays: lowest for N > 0
      at rho^2 = 1/2, with the edge as high as the vertex.

    Either way the highest and the lowest point differ by N lambda / 2, which
    a double-pass interferometer shows as N fringes, and the sphere that fits
    the surface best over the test diameter stays the same.
    """
    if t.kind == "DFS":
        edge = 2.0 * t.test_wavelength
        return 0.0, 0.0, -edge / semi**2, edge / semi**4
    if t.orientation is None:
        raise ValueError(f"{t.label}: an astigmatic error needs its orientation")
    size = t.test_wavelength / 4 / semi**2
    along = 2.0 * t.orientation
    return size * math.cos(along), size * math.sin(along), 0.0, 0.0


def _direction(thickness: float) -> float:
    """+1, or -1 for a thickness measured backwards (after a mirror): a
    positive error lengthens the gap either way."""
    return -1.0 if thickness < 0 else 1.0


def _break(**kw) -> LensSurface:
    return LensSurface(label="tol", surface_type="coordinate_break", **kw)


def _axis_through(rows: Sequence[LensSurface]) -> tuple[np.ndarray, np.ndarray]:
    """The axis at the last of these rows, behind it but before its
    thickness, in the frame of the axis at the first: (origin, rotation)."""
    origin, turn = np.zeros(3), np.eye(3)
    for k, s in enumerate(rows):
        if s.surface_type == "coordinate_break":
            given = SurfacePlacement(
                **{name: getattr(s, name) for name in _CB_PARAMS}, order=s.break_order
            )
            step = surface_frame(given)
        else:
            placed = placement_of(s)
            step = (np.zeros(3), np.eye(3)) if placed is None else axis_frame(placed)
        origin, turn = origin + turn @ step[0], turn @ step[1]
        if k < len(rows) - 1:
            origin = origin + turn @ np.array([0.0, 0.0, s.thickness])
    return origin, turn


def _breaks_of_moved(
    rows: Sequence[LensSurface], placed: Optional[SurfacePlacement], error: dict
) -> tuple[LensSurface, LensSurface]:
    """
    The breaks before and after a group with coordinate breaks in it, or
    surfaces that are tilted or decentered by themselves. The group moves as one about the vertex of its
    first surface, whose placement is given, and along that surface's own
    axes, as it does where breaks place the surfaces; the axis behind the
    group stays where it was, whatever mirrors in the group do to it.
    """
    shift = np.array([error.get("decenter_x", 0.0), error.get("decenter_y", 0.0), 0.0])
    turn = rt._rotation(error.get("tilt_x", 0.0), error.get("tilt_y", 0.0), 0.0)
    at, own = np.zeros(3), np.eye(3)
    if placed is not None:
        at, own = surface_frame(placed)
    # the move in the frame of the axis at the first surface, and its inverse
    # in that of the axis behind the last
    turned = own @ turn @ own.T
    moved = at + own @ shift - turned @ at
    behind, onward = _axis_through(rows)
    back = onward.T @ (turned.T @ (behind - moved) - behind)

    def as_break(origin: np.ndarray, turn: np.ndarray) -> LensSurface:
        values = [*origin, *angles(turn)]
        return _break(**{n: float(v) for n, v in zip(_CB_PARAMS, values)})

    return as_break(moved, turned), as_break(back, onward.T @ turned.T @ onward)


def apply(
    lens: LensData,
    tolerances: list[tuple[Tolerance, float]],
    compensators: Sequence[tuple[Compensator, float]] = (),
    apertures: Optional[list[Optional[float]]] = None,
) -> LensData:
    """
    The (frozen) lens with each tolerance set to its value and each
    compensator moved. ``apertures`` are the clear semi-diameters used by
    DLF, DFA and DFS when no test diameter is given. A DFA must have its
    orientation here. Tilts and decenters add rows; see :func:`_applied` for
    where the others go.

    A lens with an irregularity is one to trace: no prescription has a place
    for it, so it cannot be written to a file (``model_dump`` refuses).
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
    turned = dict.fromkeys("xy", 0.0)  # of the image plane
    lengths = []
    for c, v in compensators:
        if not c.centres:
            lengths.append((c, v))
        elif c.kind == "image_tilt":
            assert c.axis is not None
            turned[c.axis] += v
        else:
            # they add up with the errors of the same surfaces
            tolerances = [*tolerances, (c.as_tolerance(), v)]
    for t, v in tolerances:
        _check(lens, t)
        s = rows[t.surface]
        if t.kind == "DLF":
            semi = _test_semi(t, apertures, s)
            s.radius = _radius_for_sag(
                _conic_sag(s.radius, s.conic, semi) + v * t.test_wavelength / 2,
                s.conic,
                semi,
            )
        elif t.kind in FIGURE_KINDS:
            fringe = _figure_of(t, _test_semi(t, apertures, s))
            a, b, s2, s4 = s._figure or (0.0,) * 4
            s._figure = (
                a + v * fringe[0],
                b + v * fringe[1],
                s2 + v * fringe[2],
                s4 + v * fringe[3],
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
    for c, v in lengths:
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
        if any(
            placement_of(r) is not None or r.surface_type == "coordinate_break"
            for r in lens.surfaces[i : j + 1]
        ):
            p_end = next(k for k, r in enumerate(rows) if r is end[j])
            enter, leave = _breaks_of_moved(
                rows[p_in : p_end + 1], placement_of(lens.surfaces[i]), g
            )
            leave.thickness, rows[p_end].thickness = rows[p_end].thickness, 0.0
            rows.insert(p_end + 1, leave)
            rows.insert(p_in, enter)
            start[i], end[j] = enter, leave
            continue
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
    if turned["x"] or turned["y"]:
        rows.append(_break(tilt_x=turned["x"], tilt_y=turned["y"]))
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
    compensation: Sequence[tuple[Compensator, float]] = (),
) -> list[tuple[str, LensData]]:
    """(label, lens) with each tolerance at +limit, then at -limit."""
    return [
        (f"{t.label} at {v:g}", apply(nominal, [(t, v)], compensation, apertures))
        for t in tolerances
        for v in (t.limit, -t.limit)
    ]


def _compensator_cases(
    nominal: LensData,
    compensators: Sequence[Compensator],
    step: float,
    start: Optional[np.ndarray] = None,
) -> list[tuple[str, LensData]]:
    """(label, lens) with each compensator moved by +step, then by -step, from
    where they are in ``start`` (default 0). Each moves once: the sign of a
    thickness, which says what makes it longer, is that of the prescription."""
    z = np.zeros(len(compensators)) if start is None else start
    cases = []
    for k, c in enumerate(compensators):
        for v in (c.step(step), -c.step(step)):
            moved = [
                (one, float(at) + (v if j == k else 0.0))
                for j, (one, at) in enumerate(zip(compensators, z))
                if at or j == k
            ]
            cases.append((f"compensator {c.label}", apply(nominal, [], moved)))
    return cases


def _clear_apertures(
    lens: LensData, positions: Sequence[tuple[LensData, _Probe]]
) -> list[Optional[float]]:
    """Clear semi-diameters over which fringes count: those of the whole
    lens, whatever zoom ``positions`` (the lens at each, and its probe) are
    toleranced. A listed aperture can reach past the end of its sphere or
    conic, where there is no surface to test: the height of the probes' rays
    then replaces it."""
    out = [s.semi_diameter for s in resolve(lens).surfaces]
    resolved = [(resolve(one, fill_apertures=False), p) for one, p in positions]
    beyond = [
        i
        for i, semi in enumerate(out)
        if semi
        and any(
            s.radius and (1 + s.conic) * (semi / s.radius) ** 2 >= 1
            for s in (one.surfaces[i] for one, _ in resolved)
        )
    ]
    if not beyond:
        return out
    heights = dict.fromkeys(beyond, 0.0)
    for one, probe in resolved:
        system, labels = _build(one, _stop_semi(one), placeholder=True)
        system = system.model_copy(update={"object": probe.tracing_object})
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


class _Errors:
    """
    The tolerances of a run as the numbers that say what a build is, each in
    its own column. Most tolerances are one number. A DFA of random
    orientation is two: its parts along x and along 45 degrees, N cos 2 phi and
    N sin 2 phi for N fringes along phi, whose sum it is exactly.
    """

    def __init__(self, tolerances: Sequence[Tolerance]):
        self.tolerances = list(tolerances)
        #: the tolerance that each column is of, with an orientation
        self.terms: list[Tolerance] = []
        #: the columns of each tolerance
        self.columns: list[list[int]] = []
        for t in self.tolerances:
            parts = [t]
            if t.turns:
                parts = [
                    t.model_copy(update={"orientation": phi})
                    for phi in (0.0, math.pi / 4)
                ]
            first = len(self.terms)
            self.terms += parts
            self.columns.append(list(range(first, first + len(parts))))

    def draw(self, rng: np.random.Generator, trials: int) -> np.ndarray:
        """(builds, columns): random builds."""
        out = np.zeros((trials, len(self.terms)))
        for t, columns in zip(self.tolerances, self.columns):
            size = _draw(t, rng, trials)
            if t.turns:
                out[:, columns] = _parts(size, rng.uniform(0.0, math.pi, trials))
            else:
                out[:, columns[0]] = size
        return out

    def alone(self, k: int, d, orientation=0.0) -> np.ndarray:
        """Builds with the error k only, at each of ``d``, along each
        ``orientation`` if it turns."""
        d = np.asarray(d, dtype=float)
        out = np.zeros((len(d), len(self.terms)))
        if self.tolerances[k].turns:
            out[:, self.columns[k]] = _parts(d, orientation)
        else:
            out[:, self.columns[k][0]] = d
        return out

    def named(self, columns: Sequence[int]) -> list[str]:
        """The labels of the tolerances that any of these columns is of."""
        some = set(columns)
        return [
            t.label
            for t, own in zip(self.tolerances, self.columns)
            if some.intersection(own)
        ]


def _parts(size: np.ndarray, orientation) -> np.ndarray:
    """(builds, 2): the parts of astigmatic errors along x and 45 degrees."""
    along = 2.0 * np.asarray(orientation)
    return np.stack([size * np.cos(along), size * np.sin(along)], axis=1)


def _compensate(R, G, limits, start=None, hold=None):
    """Rows of R, which have the compensators at ``start`` (default 0),
    compensated by least squares over G's columns within limits, with moves
    kept as ``hold`` says; returns (compensated rows, compensator values)."""
    if G.shape[1] == 0:
        return R, np.zeros((R.shape[0], 0))
    start = np.zeros(G.shape[1]) if start is None else start
    if hold is not None:
        Z = _settle((G.T @ G)[None], R @ G, np.tile(start, (len(R), 1)), limits, hold)
        return R + (Z - start) @ G.T, Z
    pinv = np.linalg.pinv(G)
    Z = start - R @ pinv.T
    lim = np.array([np.inf if v is None else v for v in limits])
    over = np.any(np.abs(Z) > lim, axis=1)
    if over.any():
        from scipy.optimize import lsq_linear

        for i in np.flatnonzero(over):
            r = R[i] - G @ start
            Z[i] = lsq_linear(G, -r, bounds=(-lim, lim)).x
    return R + (Z - start) @ G.T, Z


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
    small (in the spirit of Code V's SAB optimization). Of an astigmatic
    irregularity it is the mean over all directions, which that over its two
    parts is.
    """
    errors = _Errors(tolerances)
    compensators = _adjustments(compensators)
    _check_adjustments(lens, compensators, tolerances)
    nominal = freeze(lens)
    if any(c.centres for c in compensators):
        nominal, _ = all_sides(nominal)
    probe = _Probe(nominal, rings)
    _fitted_residuals("", nominal, probe)
    step = 1e-5
    run = _Run(nominal, [], compensators, RMS_WAVEFRONT, probe, [], [])
    _Builds([run], [""], _Focus(compensators, [1.0]), [0]).find_alike()
    start = run.refocus([])
    moved = [(c, float(v)) for c, v in zip(compensators, start)]
    cases = _compensator_cases(nominal, compensators, step, start)
    n = len(cases)
    apertures = _clear_apertures(lens, [(lens, probe)])
    cases += _limit_cases(nominal, errors.terms, apertures, moved)
    r0, *traced = _traced(apply(nominal, [], moved), cases, probe)
    G = np.zeros((r0.size, len(compensators)))
    for k, (rp, rm) in enumerate(zip(traced[:n:2], traced[1:n:2])):
        G[:, k] = (rp - rm) / (2 * compensators[k].step(step))
    limits = [c.limit for c in compensators]
    (r0c,), _ = _compensate(r0[None, :], G, limits, start, run.hold)
    ms0 = float(np.sum(r0c**2))
    out = []
    for rp, rm in zip(traced[n::2], traced[n + 1 :: 2]):
        comp, _ = _compensate(np.stack([rp, rm]), G, limits, start, run.hold)
        d = 0.5 * float(np.sum(comp[0] ** 2) + np.sum(comp[1] ** 2)) - ms0
        out.append(d)
    return np.array(
        [
            math.sqrt(max(sum(out[c] for c in columns) / len(columns), 0.0))
            for columns in errors.columns
        ]
    )


#: How much worse each position gets with tolerance number k alone at d.
_Losses = Callable[[int, float], list[float]]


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
    #: fields added on the other sides of the axis (see whole_field)
    added_fields: list = field(default_factory=list)
    metric: ToleranceMetric = field(default_factory=lambda: RMS_WAVEFRONT)
    nominal: float = math.nan  # the metric of the refocused nominal lens
    fields: list = field(default_factory=list)  # entries (from 0) measured
    nominal_fields: list = field(default_factory=list)  # and its value at each
    check: Optional[dict] = None  # the estimate against traced builds
    #: tolerances that the estimate takes to act without regard to the others
    without_cross_terms: list = field(default_factory=list)
    #: which zoom position this is, in a run on several, and its name
    configuration: Optional[int] = None
    name: str = ""
    _losses: _Losses = field(repr=False, default=lambda k, d: [math.nan])
    # the model of its wavefronts (see _Wavefronts)
    _r0: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _A: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _B: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _G: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _start: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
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
            "added_fields": self.added_fields,
            "without_cross_terms": self.without_cross_terms,
        }
        if self.metric.is_rms_wavefront:  # as these were always called
            out["nominal_rms"] = self.nominal_rms
            out["nominal_field_rms"] = self.nominal_field_rms
        if self.configuration is not None:
            out |= {"configuration": self.configuration, "name": self.name}
        return out


@dataclass
class ZoomToleranceAnalysis:
    """
    Several zoom positions of a lens with the same errors.

    ``positions`` has the analysis of each one that is measured. The rest is
    of the lens as a whole, which is as good as its worst position: the value
    of a build is that of the position where the metric is worst; for a
    metric with no direction, which has another nominal value at each
    position, the largest departure from it (``nominal`` is then 0). A build
    passes when it does at every position.
    """

    metric: ToleranceMetric
    configurations: list  # the positions toleranced
    positions: list  # ToleranceAnalysis of those measured
    nominal: float
    sensitivities: list  # of the position where each tolerance does most harm
    rss_increase: float  # the largest of the positions
    predicted: dict
    compensators: list  # with their configuration (None: one for all)
    trials: int
    check: Optional[dict] = None
    without_cross_terms: list = field(default_factory=list)  # at any position
    _losses: _Losses = field(repr=False, default=lambda k, d: [math.nan])
    _tolerances: list = field(repr=False, default_factory=list)

    def to_dict(self) -> dict:
        """The report (SI units; waves)."""
        return {
            "metric": self.metric.model_dump(exclude_none=True),
            "better": self.metric.better,
            "units": self.metric.units,
            "configurations": self.configurations,
            "nominal": self.nominal,
            "sensitivities": self.sensitivities,
            "rss_increase": self.rss_increase,
            "predicted": self.predicted,
            "check": self.check,
            "compensators": self.compensators,
            "trials": self.trials,
            "without_cross_terms": self.without_cross_terms,
            "positions": [p.to_dict() for p in self.positions],
        }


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

    full = seq.object_angle  # of 90 degrees or more

    def place(h: float) -> float:
        if full:
            return h * full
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
    if full:
        kind = "polar_angle"  # as fractions of the angle are
    return nominal.model_copy(update={"fields": fields, "field_type": kind})


_Numbers = Union[Sequence[float], np.ndarray]
#: The metric of a build, its compensators, and why it has no value.
_Built = tuple[float, list[float], str]


@dataclass
class _Run:
    """What it takes to trace any build of a run exactly, also in another
    process."""

    nominal: LensData  # frozen
    tolerances: list[Tolerance]  # one for each number: _Errors.terms
    compensators: list[Compensator]
    metric: ToleranceMetric
    probe: _Probe
    apertures: list[Optional[float]]  # over which fringes count
    semi_diameters: list[Optional[float]]  # of the glass, for edge thicknesses
    configuration: int = 0
    measured: Optional[LensData] = None  # the nominal lens as targets see it
    parts: list[Response] = field(default_factory=list)  # one for each field
    slopes: Optional[np.ndarray] = None  # of the nominal lens, by refocus
    hold: Optional[Hold] = None  # of its compensators, unless positions share one
    #: of which listed field each one is an image that was added
    images: list[int] = field(default_factory=list)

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
        steps = [c.step(step) for c in self.compensators]
        columns = [
            (self.residuals(d, z + step * e) - self.residuals(d, z - step * e))
            / (2 * step)
            for step, e in zip(steps, np.eye(len(z)))
        ]
        return np.stack(columns, axis=1) if columns else np.zeros((0, 0))

    def refocus(self, d: _Numbers) -> np.ndarray:
        """The compensators at the least RMS wavefront of a build, within
        their limits: Gauss-Newton steps, which converge at once because the
        wavefront is all but linear in them. The first step takes the slopes
        of the nominal lens, which are nearly the build's."""
        if self.slopes is None:
            still = np.zeros(len(self.tolerances)), np.zeros(len(self.compensators))
            self.slopes = self._focus_slopes(*still)
        return _least_squares(
            lambda z: self.residuals(d, z),
            lambda z: self._focus_slopes(d, z),
            self.slopes,
            [c.limit for c in self.compensators],
            self.hold,
        )

    def values(self, state: LensState) -> tuple[float, list[float]]:
        """(metric, its value at each field)."""
        used = self.metric.fields_of(state)
        at = [state.value(self.metric.at_field(k)) for k in used]
        weights = _weights_of(state, used)
        return float(self.metric.combine(np.array(at), weights)), at

    def build(self, d: _Numbers) -> _Built:
        """(metric, compensators, why it has no value) of one random build."""
        try:
            z = self.refocus(d)
        except ValueError as e:
            return math.nan, [], str(e)
        return self.measure(d, z)

    def measure(self, d: _Numbers, z: np.ndarray) -> _Built:
        """:meth:`build` with its compensators known."""
        try:
            if self.metric.is_rms_wavefront:
                value = _norm(self.residuals(d, z))
            else:
                value, _ = self.values(self.state(d, z))
        except ValueError as e:
            return math.nan, [], str(e)
        if not math.isfinite(value):
            return math.nan, [], "The metric is not a finite number"
        return value, z.tolist(), ""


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


def _least_squares(
    residuals: Callable[[np.ndarray], np.ndarray],
    slopes: Callable[[np.ndarray], np.ndarray],
    first: np.ndarray,
    limits: Sequence[Optional[float]],
    hold: Optional[Hold] = None,
) -> np.ndarray:
    """The z within +-limits with the least sum of squares of ``residuals``,
    which are nearly linear in it. The first step takes the slopes ``first``.
    Moves that ``hold`` has are not made."""
    z, G = np.zeros(len(limits)), first
    if not limits:
        return z
    moved, slow = 0.0, True
    for k in range(12):
        r = residuals(z)
        # with several compensators the slopes are most of the work, and those
        # near the end do as long as steps get much shorter with them
        if k and (hold is None or slow):
            G = slopes(z)
        at = z if hold is None else hold.along(z)
        new = _solve(r - np.einsum("ij,j->i", G, at), G, limits, hold)
        before, moved, z = moved, _norm(G @ (new - z)), new
        slow = k < 1 or moved > 0.1 * before
        # a step leaves an error of the order of its square, or with slopes of
        # an earlier one of a share of it
        near = 1e-4 if hold is None else 1e-5
        if k and moved < near * max(1.0, _norm(r)):
            break
    return z


def _solve(
    r: np.ndarray,
    G: np.ndarray,
    limits: Sequence[Optional[float]],
    hold: Optional[Hold] = None,
) -> np.ndarray:
    """The z within +-limits with the least |r + G z|, by sums that no
    threads share."""
    H, g = np.einsum("ij,ik->jk", G, G), np.einsum("ij,i->j", G, r)
    if hold is not None:
        return hold.solve(H[None], g[None], limits)[0]
    return _solve_normal(H, g, limits)


def _solve_normal(H: np.ndarray, g: np.ndarray, limits: Sequence[Optional[float]]):
    """:func:`_solve` from H = G'G and g = G'r: the z of the small problem
    |b - A z| with A'A = H."""
    values, V = np.linalg.eigh(H)
    keep = values > 1e-14 * values.max()
    root, V = np.sqrt(values[keep]), V[:, keep]
    b = -(V.T @ g) / root
    z = V @ (b / root)
    most = np.array([np.inf if v is None else v for v in limits])
    if np.any(np.abs(z) > most):
        from scipy.optimize import lsq_linear

        z = lsq_linear(root[:, None] * V.T, b, bounds=(-most, most), tol=1e-14).x
    return z


#: The estimate starts from the best focus to this, m: far less than matters.
_START = 1e-10
#: Seconds that a series of traced builds may take in this process before
#: others are started for it, which itself takes a few seconds.
_PATIENCE = 12.0
#: The run and function of a worker process.
_WORK: list = []


#: Settings by which linear algebra libraries start with one thread.
_ONE_THREAD = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _begin_work(function: Callable, run: Any) -> None:
    _fasttrace.use_one_thread()  # the workers share the cores
    _WORK[:] = [function, run]


def _work(item):
    function, run = _WORK
    return function(run, item)


def _for_each(
    function: Callable, run: Any, items: Iterable, workers: Optional[int]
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


class _Focus:
    """
    Which adjustments the compensators of a run on several positions are. One
    that is set once is the same number everywhere, one set at each position
    a number for each. ``columns[p]`` says which of all numbers are those of
    the compensators at position p.
    """

    def __init__(self, compensators: Sequence[Compensator], weights: Sequence[float]):
        count = len(weights)
        #: whether positions share one: else each is focused by itself
        self.shared = count > 1 and any(not c.per_position for c in compensators)
        self.columns = [np.zeros(len(compensators), dtype=int) for _ in weights]
        self.limits: list[Optional[float]] = []
        #: (compensator, position; None: all of them) of each number
        self.used_at: list[tuple[int, Optional[int]]] = []
        for j, c in enumerate(compensators):
            once = self.shared and not c.per_position
            for p in range(count):
                if p == 0 or not once:
                    self.limits.append(c.limit)
                    self.used_at.append((j, None if once else p))
                self.columns[p][j] = len(self.limits) - 1
        total = sum(weights)
        #: of each position in the sum of squares they are set by
        self.weights = [w / total if total else 1.0 / count for w in weights]
        #: about which wavefronts are taken as linear in them
        self.start = np.zeros(len(self.limits))
        #: which moves are not made, where positions share a compensator
        self.hold: Optional[Hold] = None


def _settle(
    H: np.ndarray,
    g: np.ndarray,
    start: np.ndarray,
    limits: Sequence[Optional[float]],
    hold: Optional[Hold] = None,
) -> np.ndarray:
    """All numbers of the compensators of each build within +-limits, from
    its G'G (one for all, or one each) and G'r, with the residuals r where the
    compensators are at ``start`` (builds, numbers)."""
    if hold is not None:
        start = hold.along(start)
    # as if at 0, from where limits count
    g = g - np.einsum("nij,nj->ni", np.broadcast_to(H, (len(g), *H.shape[1:])), start)
    if hold is not None:
        return hold.solve(H, g, limits)
    most = np.array([np.inf if v is None else v for v in limits])
    if len(most) == 1:
        slope = H[:, 0]
        flat = slope <= 0
        Z = np.where(flat, 0.0, -g / np.where(flat, 1.0, slope))
        return np.clip(Z, -most, most)
    values, V = np.linalg.eigh(np.broadcast_to(H, (len(g), *H.shape[1:])))
    keep = values > 1e-14 * values.max(axis=1, keepdims=True)
    inverse = np.where(keep, 1.0 / np.where(keep, values, 1.0), 0.0)
    Z = -np.einsum("nij,nj->ni", V, np.einsum("nij,ni->nj", V, g) * inverse)
    for i in np.flatnonzero(np.any(np.abs(Z) > most, axis=1)):
        Z[i] = _solve_normal(H[i if len(H) > 1 else 0], g[i], limits)
    return Z


@contextmanager
def _named(name: str):
    """Says of an error at which zoom position it is."""
    try:
        yield
    except PupilBlocked:
        raise
    except ValueError as e:
        if name:
            raise ValueError(f"{name}: {e}") from e
        raise


@dataclass
class _Builds:
    """What it takes to trace any build exactly at every position."""

    runs: list[_Run]
    names: list[str]  # of the positions ("" when there is one)
    focus: _Focus
    measured: list[int]  # the runs that the metric is taken of
    slopes: Optional[np.ndarray] = None  # of the nominal lens, by refocus

    def _residuals(self, d: _Numbers, z: np.ndarray) -> np.ndarray:
        """Those of all positions, whose sum of squares the focus reduces."""
        parts = []
        for run, name, columns, w in self._positions():
            with _named(name):
                parts.append(math.sqrt(w) * run.residuals(d, z[columns]))
        return np.concatenate(parts)

    def _slopes(self, d: _Numbers, z: np.ndarray) -> np.ndarray:
        parts = []
        for run, name, columns, w in self._positions():
            with _named(name):
                G = run._focus_slopes(d, z[columns])
            part = np.zeros((len(G), len(z)))
            part[:, columns] = math.sqrt(w) * G
            parts.append(part)
        return np.concatenate(parts)

    def _positions(self):
        return zip(self.runs, self.names, self.focus.columns, self.focus.weights)

    def refocus(self, d: _Numbers) -> list[np.ndarray]:
        """The compensators of a build at each position."""
        if not self.focus.shared:
            return [run.refocus(d) for run in self.runs]
        z = self.refocus_together(d)
        return [z[columns] for columns in self.focus.columns]

    def refocus_together(self, d: _Numbers) -> np.ndarray:
        """All numbers of the compensators that are best over all positions."""
        if self.slopes is None:
            still = np.zeros(len(self.runs[0].tolerances))
            self.slopes = self._slopes(still, np.zeros(len(self.focus.limits)))
        return _least_squares(
            lambda z: self._residuals(d, z),
            lambda z: self._slopes(d, z),
            self.slopes,
            self.focus.limits,
            self.focus.hold,
        )

    def find_alike(self) -> None:
        """Finds which moves of tilts and decenters do the same or nothing.
        Call again once the probes' pupils are settled."""
        first = self.runs[0]
        if not any(c.centres for c in first.compensators):
            return
        reach = [_REACH.get(c.kind) for c in first.compensators]
        still = np.zeros(len(first.tolerances))
        if self.focus.shared:
            self.slopes = self._slopes(still, np.zeros(len(self.focus.limits)))
            of_all = [reach[j] for j, _ in self.focus.used_at]
            self.focus.hold = Hold(self.slopes, of_all)
            return
        for run, name in zip(self.runs, self.names):
            with _named(name):
                run.slopes = run._focus_slopes(still, np.zeros(len(reach)))
            run.hold = Hold(run.slopes, reach)

    def hold_of(self, p: int) -> tuple[Optional[Hold], np.ndarray]:
        """What is held of the compensators at position p, and which of its
        numbers are theirs."""
        if self.focus.shared:
            return self.focus.hold, self.focus.columns[p]
        return self.runs[p].hold, np.arange(len(self.runs[p].compensators))

    def best_focus(self) -> np.ndarray:
        """All numbers of the compensators of the nominal lens, to
        ``_START``: the last digits of a search differ between machines, and
        the estimate, which only starts here, would follow them."""
        self.find_alike()
        still = np.zeros(len(self.runs[0].tolerances))
        if self.focus.shared:
            start = self.refocus_together(still)
        else:
            start = np.zeros(len(self.focus.limits))
            for run, name, columns, _ in self._positions():
                with _named(name):
                    start[columns] = run.refocus(still)
        # what these were found with changes if the pupils still do
        self.slopes = None
        for run in self.runs:
            run.slopes = None
        most = np.array([np.inf if v is None else v for v in self.focus.limits])
        return np.clip(np.round(start / _START) * _START, -most, most)

    def build(self, d: _Numbers) -> list[_Built]:
        """One random build at each position that is measured. A lens that
        cannot be focused at one, where it has one focus, has no value at
        any."""
        if self.focus.shared:
            try:
                Z = self.refocus(d)
            except ValueError as e:
                return [(math.nan, [], str(e))] * len(self.measured)
            built = [self.runs[p].measure(d, Z[p]) for p in self.measured]
        else:
            built = [self.runs[p].build(d) for p in self.measured]
        return [
            (v, z, f"{self.names[p]}: {why}" if why and self.names[p] else why)
            for p, (v, z, why) in zip(self.measured, built)
        ]


def _traced_build(builds: _Builds, d) -> list[_Built]:
    return builds.build(d)


def _begin(
    lens: LensData,
    tolerances: Sequence[Tolerance],
    compensators: Sequence[Compensator],
    metric: ToleranceMetric,
    rings: int,
    configuration: int,
    configurations: Union[Literal["all"], Sequence[int], None],
    whole_field: Optional[bool] = None,
) -> tuple[_Builds, list[int]]:
    """The runs of the positions toleranced, on pupils that the nominal lens
    passes, and the numbers of these positions. Each of the ``compensators``
    is one number (see :func:`_adjustments`)."""
    _check_adjustments(lens, compensators, tolerances)
    if whole_field is None:
        whole_field = any(c.centres for c in compensators)
    count = lens.num_configurations
    if configurations is None:
        numbers, lenses = [configuration], [lens]
    else:
        numbers = (
            list(range(count)) if configurations == "all" else sorted(configurations)
        )
        if not numbers or len(set(numbers)) < len(numbers):
            raise ValueError("Give each configuration to tolerance once")
        for k in numbers:
            if not 0 <= k < count:
                raise ValueError(
                    f"Configuration {k} does not exist (the lens has {count})"
                )
        lenses = [configured(lens, k) if count > 1 else lens for k in numbers]
    _check_metric(metric, lens, None if configurations is None else numbers)
    names = [""]
    if len(numbers) > 1:
        names = [lens.configuration_names[k] or str(k + 1) for k in numbers]
    nominals, probes, added = [], [], []
    for one, name in zip(lenses, names):
        nominal = freeze(one)
        images: list[int] = []
        if whole_field:
            nominal, images = all_sides(nominal)
        added.append(images)
        probe = _Probe(nominal, rings, rim=metric.kind in MTF_PROPERTIES)
        with _named(name):
            _fitted_residuals("", nominal, probe)
        nominals.append(nominal)
        probes.append(probe)
    if (
        any(added)
        and metric.kind in FIELD_PROPERTIES
        and metric.over_fields is None
        and metric.field is None
    ):  # the last of the listed fields, not of those added
        last = len(nominals[0].fields or []) - len(added[0]) - 1
        metric = metric.model_copy(update={"field": last})
    apertures = _clear_apertures(lens, list(zip(lenses, probes)))
    semi_diameters = [s.semi_diameter for s in resolve(lens).surfaces]
    runs = [
        _Run(
            nominal,
            list(tolerances),
            list(compensators),
            metric,
            probe,
            apertures,
            semi_diameters,
            k,
            images=images,
        )
        for nominal, probe, k, images in zip(nominals, probes, numbers, added)
    ]
    weights = lens.configuration_weights or [1.0] * count
    focus = _Focus(compensators, [weights[k] if len(runs) > 1 else 1 for k in numbers])
    measured = [
        p
        for p, k in enumerate(numbers)
        if configurations is None or metric.configuration in (None, k)
    ]
    return _Builds(runs, names, focus, measured), numbers


# =============================================================================
# The metric as a function of the errors
# =============================================================================


def _quadratic(plus, minus, zero, limits) -> tuple[np.ndarray, np.ndarray]:
    """(A, B), one row per tolerance: the values at +limit and -limit are
    zero + A limit +- ... + B limit^2."""
    L = np.asarray(limits, dtype=float)[:, None]
    return (plus - minus) / (2 * L), (plus + minus - 2 * zero) / (2 * L**2)


def _sample(builds: _Builds, item) -> Union[list[np.ndarray], PupilBlocked]:
    """The numbers of every response for one (position, errors, compensators,
    name), or why they do not follow the errors."""
    p, d, z, label = item
    run = builds.runs[p]
    try:
        with _named(builds.names[p]):
            try:
                state = run.state(d, z)
                return [part.sample(state) for part in run.parts]
            except PupilBlocked:
                raise
            except ValueError as e:
                if not label:
                    raise ValueError(f"The nominal lens: {e}") from e
                raise ValueError(f"{label}: {e} (use a smaller limit)") from e
    except PupilBlocked as e:
        return e


@dataclass
class _Model:
    """
    The metric of any build, from the lens traced at each limit.

    Every number of every field's response is quadratic in each tolerance,
    as traced with the compensators where they go for that error alone. For
    errors together they go elsewhere, by the products of two errors and where
    one reaches its limit: the response's derivative ``G`` accounts for that.
    ``C`` has what each of the changes of ``pairs`` is in the response.
    ``complete`` is False where the products of two errors are not known.
    """

    metric: ToleranceMetric
    parts: list[Response]
    weights: np.ndarray  # of the fields
    zero: list[np.ndarray]
    A: list[np.ndarray]
    B: list[np.ndarray]
    G: list[np.ndarray]
    z0: np.ndarray
    ZA: np.ndarray
    ZB: np.ndarray
    pairs: Union["PairTerms", "ValueTerms", None] = None
    C: list[np.ndarray] = field(default_factory=list)
    complete: bool = True

    def fields(self, D: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """(builds, fields) of the metric for rows of errors and of their
        compensators."""
        D2 = D * D
        moves, slopes = [D, D2], [self.A, self.B]
        if self.G:
            moves.append(Z - (self.z0 + D @ self.ZA + D2 @ self.ZB))
            slopes.append(self.G)
        if self.pairs is not None and self.C:
            single = D[:, :, None] * self.ZA + D2[:, :, None] * self.ZB
            moves.append(self.pairs.moves(D, Z - self.z0, single))
            slopes.append(self.C)
        moved = np.concatenate(moves, axis=1)
        out = np.zeros((len(D), len(self.parts)))
        # few enough builds at a time for the processors' caches
        size = 64
        with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
            for k, part in enumerate(self.parts):
                by_error = np.concatenate([slope[k] for slope in slopes])

                def values(start: int) -> np.ndarray:
                    rows = _product(moved[start : start + size], by_error)
                    rows += self.zero[k]
                    return part.value(rows)

                blocks = list(pool.map(values, range(0, len(D), size)))
                out[:, k] = np.concatenate(blocks)
        return out

    def values(self, D: np.ndarray, Z: np.ndarray) -> np.ndarray:
        return self.metric.combine(self.fields(D, Z), self.weights)


def _fit_models(
    builds: _Builds,
    at_limits: Sequence[Sequence[np.ndarray]],
    z0: Sequence[np.ndarray],
    pv_waves: Sequence[Sequence[float]],
    pairs: Sequence[Optional["PairTerms"]],
    step: float,
    workers: Optional[int],
) -> list[_Model]:
    """Trace the metric's responses at every limit of each measured position
    and fit them. By position, ``at_limits`` has the compensators at +limit
    and -limit of each tolerance, ``z0`` those of the nominal lens,
    ``pv_waves`` how large the wavefronts of its fields get, and ``pairs`` the
    products of two errors."""
    first = builds.runs[0]
    K, n = len(first.tolerances), len(first.compensators)
    limits = [t.limit for t in first.tolerances]
    steps = [c.step(step) for c in first.compensators]
    bounded = n > 0 and (
        any(c.limit is not None for c in first.compensators)
        or any(p is not None for p in pairs)
    )
    cases: list[list[tuple]] = []
    for p, Zp, zp in zip(builds.measured, at_limits, z0):
        cases.append([(p, np.zeros(K), zp, "")])
        for k, (t, Z) in enumerate(zip(first.tolerances, Zp)):
            for sign, z in zip((1.0, -1.0), Z):
                d = np.zeros(K)
                d[k] = sign * t.limit
                cases[-1].append((p, d, z, f"{t.label} at {d[k]:g}"))
        if bounded:
            for e in np.diag(steps):
                for move in (e, -e):
                    cases[-1].append((p, np.zeros(K), zp + move, "a compensator"))
    runs = [builds.runs[p] for p in builds.measured]
    nominal = [run.state(*c[0][1:3]) for run, c in zip(runs, cases)]
    rows: list[list] = [[] for _ in runs]
    smooth = [True] * len(runs)  # else the values themselves are fitted
    todo = list(range(len(runs)))
    while todo:
        for i in todo:
            rows[i] = []
            with _named(builds.names[builds.measured[i]]):
                try:
                    runs[i].parts = responses(
                        first.metric, nominal[i], pv_waves[i] if smooth[i] else None
                    )
                except PupilBlocked:
                    if not smooth[i]:
                        raise
                    smooth[i] = False
                    runs[i].parts = responses(first.metric, nominal[i], None)
        blocked = set()
        items = [(i, case) for i in todo for case in cases[i]]
        traced = _for_each(_sample, builds, [case for _, case in items], workers)
        for (i, _), sample in zip(items, traced):
            if isinstance(sample, PupilBlocked):
                if not smooth[i]:
                    raise sample
                blocked.add(i)
                if len(blocked) == len(todo):
                    break
            else:
                rows[i].append(sample)
        for i in blocked:
            smooth[i] = False
        todo = sorted(blocked)
    models = []
    for run, state, samples, Zp, zp, terms in zip(
        runs, nominal, rows, at_limits, z0, pairs
    ):
        zero, A, B, G = [], [], [], []
        for i in range(len(run.parts)):
            S = np.stack([r[i] for r in samples])
            at = S[1 : 2 * K + 1]
            a, b = _quadratic(at[::2], at[1::2], S[0], limits)
            zero.append(S[0])
            A.append(a)
            B.append(b)
            if bounded:
                moved = S[2 * K + 1 :]
                G.append((moved[::2] - moved[1::2]) / (2 * np.array(steps)[:, None]))
        Z = np.array(Zp).reshape(K, 2, n)
        ZA, ZB = _quadratic(Z[:, 0], Z[:, 1], zp, limits)
        weights = _weights_of(state, run.metric.fields_of(state))
        model = _Model(run.metric, run.parts, weights, zero, A, B, G, zp, ZA, ZB)
        if terms is not None:
            model.pairs = terms
            model.C = _pair_rows(run, state, terms)
        model.complete = bool(model.C)
        models.append(model)
    return models


def _join_values(
    builds: _Builds,
    p: int,
    model: _Model,
    D: np.ndarray,
    focused: Callable[[np.ndarray], Iterable[tuple[np.ndarray, np.ndarray]]],
    workers: Optional[int],
) -> None:
    """Gives the ``model`` of position p, whose values are fitted themselves,
    the products of two errors that matter to them. ``D`` are random builds,
    and ``focused(D)`` has the compensators of builds at each position."""
    from .tolerance_pairs import _TRIED, value_terms

    limits = np.array([t.limit for t in builds.runs[p].tolerances])

    def missing(rows: np.ndarray) -> np.ndarray:
        both = np.concatenate([rows, -rows])
        Z = list(focused(both))[p][1]
        items = [(p, d, z, "Several errors together") for d, z in zip(both, Z)]
        values = []
        for sample in _for_each(_sample, builds, items, workers):
            if isinstance(sample, PupilBlocked):
                raise sample
            values.append(np.concatenate(sample))
        off = np.array(values) - model.fields(both, Z)
        if not np.all(np.isfinite(off)):
            raise ValueError("The metric is not a finite number")
        return 0.5 * (off[: len(rows)] + off[len(rows) :])

    some = D[:200]
    values = model.fields(some, list(focused(some))[p][1])
    # no tolerance moves a value that changes less than this
    floor = 1e-6 * np.abs(values).max(axis=0)
    try:
        terms, model.complete = value_terms(
            missing, limits, D[:_TRIED], values.std(axis=0), floor
        )
    except ValueError:  # some of these builds have no value
        return
    if terms is not None:
        model.pairs = terms
        model.C = [row[:, None] for row in np.eye(len(floor))]


def _pair_rows(run: _Run, state: LensState, pairs: "PairTerms") -> list[np.ndarray]:
    """What the changes of ``pairs`` are in the numbers of each response of a
    run. Empty where a response is not a matter of the wavefront."""
    out = []
    for part, k in zip(run.parts, run.metric.fields_of(state)):
        rows = None if k is None else part.changes(state, pairs.at_field(run.probe, k))
        if rows is None:
            return []
        out.append(rows)
    return out


@dataclass
class _Wavefronts:
    """The wavefront residuals of one position in any build: quadratic in the
    errors, as traced at the limits, with the products of two from
    :mod:`optics.tolerance_pairs`, and linear in the compensators, about where
    these are in ``start``; with ``pairs`` also quadratic, with slopes that
    follow the errors."""

    r0: np.ndarray
    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    at_limits: list[np.ndarray]  # rows at +limit and -limit of each tolerance
    start: np.ndarray
    pairs: Optional["PairTerms"] = None
    #: residuals of the wavefronts of ``pairs`` in rows, what each error at
    #: its limit adds to G (errors, compensators, residuals), and what the
    #: compensators do (compensators, compensators, residuals)
    C: np.ndarray = field(default_factory=lambda: np.zeros(0))
    F: np.ndarray = field(default_factory=lambda: np.zeros(0))
    H: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @classmethod
    def traced(cls, run: _Run, step: float, start: np.ndarray) -> "_Wavefronts":
        nominal, moved = run.nominal, []
        if start.any():
            moved = [(c, float(v)) for c, v in zip(run.compensators, start)]
            nominal = apply(nominal, [], moved)
        cases = _compensator_cases(run.nominal, run.compensators, step, start)
        n = len(cases)
        cases += _limit_cases(run.nominal, run.tolerances, run.apertures, moved)
        r0, *rest = _traced(nominal, cases, run.probe)
        m = r0.size
        G = np.zeros((m, len(run.compensators)))
        for k, (rp, rm) in enumerate(zip(rest[:n:2], rest[1:n:2])):
            G[:, k] = (rp - rm) / (2 * run.compensators[k].step(step))
        A = np.zeros((len(run.tolerances), m))
        B = np.zeros((len(run.tolerances), m))
        pairs = list(zip(rest[n::2], rest[n + 1 :: 2]))
        for k, (t, (rp, rm)) in enumerate(zip(run.tolerances, pairs)):
            A[k] = (rp - rm) / (2 * t.limit)
            B[k] = (rp + rm - 2 * r0) / (2 * t.limit**2)
        return cls(r0, A, B, G, [np.stack(pair) for pair in pairs], start)

    def join(self, pairs: Optional["PairTerms"], probe: _Probe) -> None:
        """Takes the products of two errors into account."""
        from .tolerance_pairs import residual_rows

        self.pairs = pairs
        if pairs is not None:
            K, n = self.A.shape[0], self.G.shape[1]
            rows = residual_rows(probe, pairs.changes().waves)
            self.C, F, H = np.split(rows, [len(rows) - n * (K + n), len(rows) - n * n])
            self.F = np.swapaxes(F.reshape(n, K, self.r0.size), 0, 1)
            self.H = H.reshape(n, n, self.r0.size)

    def builds(self, D: np.ndarray) -> np.ndarray:
        """The residuals for rows of errors, the compensators at ``start``."""
        out = self.r0 + D @ self.A + (D * D) @ self.B
        if self.pairs is not None:
            out += self.pairs.amounts(D) @ self.C
        return out

    def focused(
        self, D: np.ndarray, r: np.ndarray, at: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The residuals ``r`` of builds with the compensators moved from
        ``start`` to ``at``, and the derivatives there by each of them
        (builds, compensators, residuals; one row where all are the same)."""
        moved = at - self.start
        n, m = self.G.shape[1], self.r0.size
        if self.pairs is None or not n:
            return r + moved @ self.G.T, self.G.T[None]
        by = (D / self.pairs.limits) @ self.F.reshape(-1, n * m)
        G = self.G.T + by.reshape(len(D), n, m)
        bent = (moved @ self.H.reshape(n, n * m)).reshape(len(D), n, m)
        r = r + np.einsum("ni,nim->nm", moved, G + 0.5 * bent)
        return r, G + bent


#: Builds worked out at a time, for the memory that takes.
_BLOCK = 1000


def _compensated(
    waves: Sequence[_Wavefronts],
    focus: _Focus,
    D: np.ndarray,
    rows: Optional[Sequence[np.ndarray]] = None,
    only: Optional[int] = None,
    holds: Optional[Sequence[Optional[Hold]]] = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """At each position the residuals of builds with the errors ``D`` and
    their compensators where they are best, and these. ``rows`` are the
    residuals with the compensators at the start where they are known from
    tracing. With ``only`` one position is given: of the others the rows count
    where they share a compensator with it. ``holds`` has the moves that are
    not made at each position, where it is adjusted by itself."""
    n, blocks = len(focus.limits), range(0, len(D), _BLOCK)

    def at_start(p: int) -> list[np.ndarray]:
        """The residuals with the compensators at the start, by blocks."""
        if rows is None:
            return [waves[p].builds(D[i : i + _BLOCK]) for i in blocks]
        return [rows[p][i : i + _BLOCK] for i in blocks]

    def moved(p: int, some: list[np.ndarray], Z: np.ndarray) -> Iterator[tuple]:
        """These residuals with the compensators at ``Z``, and the slopes."""
        for i, r in zip(blocks, some):
            here = slice(i, i + _BLOCK)
            yield waves[p].focused(D[here], r, Z[here][:, focus.columns[p]])

    def normal(p: int, some: list[np.ndarray], Z: np.ndarray) -> tuple:
        """G'G (one for all or one each) and G'r of each build at a position,
        as if all were linear with the slopes at ``Z``."""
        H, g = [], []
        for r, G in moved(p, some, Z):
            H.append(np.einsum("nim,njm->nij", G, G))
            G = np.broadcast_to(G, (len(r), *G.shape[1:]))
            g.append(np.einsum("nim,nm->ni", G, r))
        same = waves[p].pairs is None
        return H[0] if same else np.concatenate(H), np.concatenate(g)

    # The residuals are linear in the compensators or nearly: the second step
    # corrects the first for what they are not.
    steps = 2 if any(w.pairs is not None for w in waves) else 1
    Z = np.tile(focus.start, (len(D), 1))
    if focus.shared:
        for _ in range(steps):
            whole, along = np.zeros((1, n, n)), np.zeros_like(Z)
            for p, (columns, weight) in enumerate(zip(focus.columns, focus.weights)):
                # one position's rows at a time: they are the bulk of the memory
                H, g = normal(p, at_start(p), Z)
                wide = np.zeros((len(H), n, n))
                wide[:, columns[:, None], columns] = H
                whole = whole + weight * wide
                along[:, columns] += weight * g
            Z = _settle(whole, along, Z, focus.limits, focus.hold)
    for p, columns in enumerate(focus.columns):
        if only not in (None, p):
            continue
        some = at_start(p)
        if len(columns) and not focus.shared:
            limits = [focus.limits[c] for c in columns]
            hold = holds[p] if holds else None
            for _ in range(steps):
                H, g = normal(p, some, Z)
                Z[:, columns] = _settle(H, g, Z[:, columns], limits, hold)
        yield np.concatenate([r for r, _ in moved(p, some, Z)]), Z[:, columns]


#: Builds traced to check an estimate.
CHECK_BUILDS = 20
#: An estimate is called poor when it is off by more than this fraction of
#: the spread of the builds.
_POOR = 0.25


def _compare(built: Sequence[_Built], estimated: np.ndarray) -> dict:
    """The estimate for some of the builds against the same ones traced and
    refocused exactly."""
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


def _whole_lens(
    metric: ToleranceMetric, values: np.ndarray, nominal: Sequence[float]
) -> tuple[np.ndarray, float]:
    """(value of each build, of the nominal lens) for the lens as a whole
    from those at each position (builds, positions): see
    :class:`ZoomToleranceAnalysis`. NaN where a position has no value."""
    if metric.better == "nominal":
        return np.abs(values - np.array(nominal)).max(axis=1), 0.0
    worst = np.min if metric.better == "larger" else np.max
    return worst(values, axis=1), float(worst(nominal))


def _whole_builds(
    metric: ToleranceMetric, built: Sequence[list[_Built]], nominal: Sequence[float]
) -> list[_Built]:
    """:func:`_whole_lens` of builds traced exactly, with the reason of the
    first position without a value."""
    exact = np.array([[v for v, _, _ in b] for b in built]).reshape(-1, len(nominal))
    values, _ = _whole_lens(metric, exact, nominal)
    return [
        (float(v), [], next((why for _, _, why in b if why), ""))
        for v, b in zip(values, built)
    ]


def _reasons(built: Sequence[tuple]) -> list[dict]:
    """Why builds have no value, the most frequent reason first."""
    counts = Counter(why for v, _, why in built if not math.isfinite(v))
    return [{"reason": why, "builds": n} for why, n in counts.most_common(5)]


def _statistics(
    metric: ToleranceMetric, values: np.ndarray, nominal: float, passed: np.ndarray
) -> dict:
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
        out["yield"] = float(np.mean(passed))
    return out


def _check_metric(
    metric: ToleranceMetric, lens: LensData, positions: Optional[list[int]]
) -> None:
    if metric.configuration is not None:
        if positions is None:
            raise ValueError(
                "The tolerance metric takes no configuration: the one toleranced is it"
            )
        if metric.configuration not in positions:
            raise ValueError(
                f"The metric's configuration {metric.configuration + 1} is not "
                "toleranced"
            )
    check_surface(metric, lens.surfaces)
    names = [t.name for t in lens.python_targets]
    if metric.kind == "python" and metric.function not in names:
        raise ValueError(f'The lens has no Python target "{metric.function}"')


#: The zoom positions to tolerance, by their numbers from 0.
Configurations = Union[Literal["all"], Sequence[int], None]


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
    configurations: Configurations = None,
    cross_terms: bool = True,
    whole_field: Optional[bool] = None,
) -> Union[ToleranceAnalysis, ZoomToleranceAnalysis]:
    """
    Sensitivity table and predicted performance distribution.

    ``metric`` is what is measured (default: the RMS wavefront error over the
    whole field). ``check`` random builds are traced exactly to say how good
    the estimate is: by default 20, and none for the RMS wavefront without
    limits. ``workers`` is the number of processes that trace the metric and
    these builds (None: more than one if it takes long).

    ``configurations`` are the zoom positions of the lens that have the same
    errors, "all" or their numbers from 0. Several give a
    :class:`ZoomToleranceAnalysis`, one a :class:`ToleranceAnalysis` of that
    position. None is the lens as its surface table shows it, and
    ``configuration`` the number that Python targets are then told.

    ``cross_terms`` False leaves out how errors act together, which is
    quicker: see the head of this module. ``without_cross_terms`` of the
    result names the tolerances for which it had to be left out anyway.

    ``whole_field`` adds the field points that the listed ones stand for on
    the other sides of the axis (:func:`~optics.tolerance_centring.all_sides`),
    for the compensators and the metric alike. None does so when a compensator
    tilts or decenters: a run without one that is to be compared needs True.
    """
    metric = metric or RMS_WAVEFRONT
    compensators = _adjustments(compensators)
    errors = _Errors(tolerances)
    builds, numbers = _begin(
        lens,
        errors.terms,
        compensators,
        metric,
        rings,
        configuration,
        configurations,
        whole_field,
    )
    metric = builds.runs[0].metric
    focus, waves = builds.focus, []
    # The wavefront is taken as linear in the compensators, which holds near
    # the exact best focus of the nominal lens and not where it needs a large
    # refocus: start from there.
    focus.start = builds.best_focus()
    for run, name, columns in zip(builds.runs, builds.names, focus.columns):
        with _named(name):
            waves.append(
                _Wavefronts.traced(run, compensator_step, focus.start[columns])
            )
        run.finish()
    builds.find_alike()
    if cross_terms and tolerances:
        from .tolerance_pairs import pair_terms

        found = pair_terms(
            builds.runs,
            [w.start for w in waves],
            [w.A for w in waves],
            metric.kind == "spot_rms",
            workers,
        )
        for run, w, pairs in zip(builds.runs, waves, found):
            w.join(pairs, run.probe)

    def focused(D: np.ndarray, rows: Optional[Sequence[np.ndarray]] = None, **only):
        holds = [run.hold for run in builds.runs]
        return _compensated(waves, focus, D, rows, holds=holds, **only)

    still = list(focused(np.zeros((1, len(errors.terms)))))
    ends = []
    for k, t in enumerate(errors.terms):
        single = np.zeros((2, len(errors.terms)))
        single[:, k] = t.limit, -t.limit
        ends.append(list(focused(single, [w.at_limits[k] for w in waves])))
    # Monte Carlo on the model: the same errors at every position
    D = errors.draw(np.random.default_rng(seed), trials)
    parts = []
    for p, (Rc, Z) in enumerate(focused(D)):
        if p in builds.measured:
            part = _Part(builds, p, still[p], [e[p] for e in ends], errors)
            parts.append(part.drawn(Rc, Z))
        del Rc
    models: list[_Model] = []
    if not metric.is_rms_wavefront:
        models = _fit_models(
            builds,
            [part.Z_limits for part in parts],
            [part.Z0[0] for part in parts],
            [part.pv_waves() for part in parts],
            [waves[p].pairs for p in builds.measured],
            compensator_step,
            workers,
        )
        # an MTF or RMS value that is fitted itself bends too much for more
        # terms to help
        smooth = metric.kind not in (*MTF_PROPERTIES, *RMS_PROPERTIES)
        for p, part, model in zip(builds.measured, parts, models):
            if cross_terms and len(errors.terms) > 1 and smooth and not model.C:
                _join_values(builds, p, model, D, focused, workers)
            part.model(model, D)
    values = np.stack([part.values for part in parts], axis=1)
    if check is None:
        plain = metric.is_rms_wavefront and not metric.has_limits
        check = 0 if plain or not tolerances else CHECK_BUILDS
    checked = min(check, trials)
    built = list(_for_each(_traced_build, builds, D[:checked], workers))
    base = [part.value0 for part in parts]

    def losses_of(rows: np.ndarray) -> np.ndarray:
        """(positions, builds) by the model."""
        out: list[list[float]] = []
        for p, (Rc, Z) in enumerate(focused(rows)):
            if p in builds.measured:
                i = len(out)
                v = models[i].values(rows, Z) if models else np.linalg.norm(Rc, axis=1)
                out.append([float(metric.loss(float(one), base[i])) for one in v])
        return np.array(out)

    turned = _worst_orientations(errors, losses_of)
    for (k, i), phi in turned.items():
        _at_orientation(builds, errors, k, i, phi, parts[i], focused, models)

    def losses(k: int, d: float) -> list[float]:
        if not errors.tolerances[k].turns:
            return losses_of(errors.alone(k, [d]))[:, 0].tolist()
        # along any direction: those of the table are the worst at the limit
        phi = np.array([*_AROUND, *(turned[k, i] for i in range(len(builds.measured)))])
        return losses_of(errors.alone(k, np.full(len(phi), d), phi)).max(1).tolist()

    def losses_at(i: int) -> _Losses:
        return lambda k, d: [losses(k, d)[i]]

    several = len(numbers) > 1
    positions = []
    for i, (p, part) in enumerate(zip(builds.measured, parts)):
        positions.append(
            part.report(
                waves[p],
                trials,
                (
                    _compare([b[i] for b in built], part.values[:checked])
                    if check
                    else None
                ),
                losses_at(i),
            )
        )
        if several:
            positions[-1].configuration = numbers[p]
            positions[-1].name = builds.names[p]
    if not several:
        return positions[0]
    whole, nominal = _whole_lens(metric, values, base)
    rows = []
    for k in range(len(tolerances)):
        worst = max(positions, key=lambda a: a.sensitivities[k]["loss"])
        rows.append(worst.sensitivities[k] | {"configuration": worst.configuration})
    passed = metric.passes(values).all(axis=1)
    # a compensator set once is the same in the report of every position
    adjusted = []
    for j, at in focus.used_at:
        if at is None:
            adjusted.append(positions[0].compensators[j] | {"configuration": None})
        elif at in builds.measured:
            one = positions[builds.measured.index(at)]
            adjusted.append(one.compensators[j] | {"configuration": numbers[at]})
    return ZoomToleranceAnalysis(
        metric=metric,
        configurations=numbers,
        positions=positions,
        nominal=nominal,
        sensitivities=rows,
        rss_increase=max(a.rss_increase for a in positions),
        predicted=_statistics(metric, whole, nominal, passed),
        compensators=adjusted,
        trials=trials,
        check=(
            _compare(_whole_builds(metric, built, base), whole[:checked])
            if check
            else None
        ),
        without_cross_terms=[
            t.label
            for t in tolerances
            if any(t.label in a.without_cross_terms for a in positions)
        ],
        _losses=losses,
        _tolerances=list(tolerances),
    )


#: Directions of an astigmatic error that are tried first, and around the best
#: of these again: the loss is then that of the worst within 1e-4 of itself.
_AROUND = np.radians(np.arange(0.0, 180.0, 5.0))
_BESIDE = np.radians(np.arange(-4.5, 5.0, 0.5))


def _worst_orientations(
    errors: _Errors, losses_of: Callable[[np.ndarray], np.ndarray]
) -> dict[tuple[int, int], float]:
    """For each (tolerance that turns, measured position) the direction, in
    -90..90 degrees, along which it does most harm at its limit. An error of the
    other sign is one across it, so all are tried. Of directions that hardly
    differ the first, whatever the last digits: on the axis all are alike."""
    out = {}
    for k, t in enumerate(errors.tolerances):
        if not t.turns:
            continue
        coarse = losses_of(errors.alone(k, np.full(len(_AROUND), t.limit), _AROUND))
        for i, loss in enumerate(coarse):
            little = 1e-4 * np.abs(loss).max()
            first = int(np.argmax(loss >= loss.max() - little))
            phi = _AROUND[first]
            near = phi + _BESIDE
            fine = losses_of(errors.alone(k, np.full(len(near), t.limit), near))[i]
            if fine.max() > loss[first] + little:
                phi = near[int(np.argmax(fine))]
            out[k, i] = float(phi if phi <= math.pi / 2 else phi - math.pi)
    return out


def _at_orientation(
    builds: _Builds,
    errors: _Errors,
    k: int,
    i: int,
    phi: float,
    part: "_Part",
    focused: Callable,
    models: Sequence[_Model],
) -> None:
    """Gives ``part``, of the measured position number i, its row of the
    sensitivity table for the tolerance k along ``phi``, traced like those of
    the others."""
    p, limit = builds.measured[i], errors.tolerances[k].limit
    D = errors.alone(k, [limit, -limit], phi)
    rows = []
    for q, run in enumerate(builds.runs):
        if q == p or builds.focus.shared:
            start = builds.focus.start[builds.focus.columns[q]]
            with _named(builds.names[q]):
                rows.append(np.stack([run.residuals(d, start) for d in D]))
        else:  # its focus has no part in that of the others
            rows.append(np.zeros((2, 1)))
    ((R, Z),) = focused(D, rows, only=p)
    if models:
        label = f"{errors.tolerances[k].label} at {limit:g}"
        values = []
        for d, z in zip(D, Z):
            sample = _sample(builds, (p, d, z, label))
            if isinstance(sample, PupilBlocked):
                raise sample
            fields = [r.value(s[None])[0] for r, s in zip(models[i].parts, sample)]
            values.append(np.array(fields))
        ends = part.run.metric.combine(np.stack(values), models[i].weights).tolist()
    else:
        ends = [float(np.linalg.norm(r)) for r in R]
    part.turned[k] = (ends, Z, phi)


class _Part:
    """The analysis of one position, as it is worked out."""

    def __init__(
        self,
        builds: _Builds,
        p: int,
        still: tuple[np.ndarray, np.ndarray],
        ends: list,
        errors: _Errors,
    ):
        """``still`` has the residuals and compensators of the nominal lens
        (one row), ``ends`` those at the two limits of each of the
        ``errors``."""
        self.errors = errors
        #: of the tolerances that turn: the metric and the compensators at the
        #: two limits, and along which direction
        self.turned: dict[int, tuple[list[float], np.ndarray, float]] = {}
        R0, self.Z0 = still
        self.run = run = builds.runs[p]
        self.hold = builds.hold_of(p)
        self._fidx = _field_index(run.probe)
        self._weights = np.array([f[2] for f in run.probe.fields])
        self.rms0 = float(np.linalg.norm(R0[0]))
        self.fields_rms0 = self._per_field(R0)[0].tolist()
        self.Z_limits = [Z for _, Z in ends]
        # the RMS wavefront, unless a model of the metric replaces them
        self.value0 = self.rms0
        self.complete = True
        self.fields = list(range(self._weights.size))
        self.nominal_fields = self.fields_rms0
        self.ends = [[float(np.linalg.norm(r)) for r in R] for R, _ in ends]

    def _per_field(self, R: np.ndarray) -> np.ndarray:
        return _rms_per_field(R, self._fidx, self._weights)

    def drawn(self, R: np.ndarray, Z: np.ndarray) -> "_Part":
        """With the residuals and compensators of the random builds."""
        self.Z = Z
        self.per_field = self._per_field(R)
        self.values = np.linalg.norm(R, axis=1)
        return self

    def pv_waves(self) -> list[float]:
        """How large the wavefronts of each field get: the peak-to-valley of
        a wavefront is about 5 times its RMS."""
        return [
            5.0 * float(np.percentile(np.nan_to_num(v), PERCENTILES[2]))
            for v in self.per_field.T
        ]

    def model(self, model: _Model, D: np.ndarray) -> None:
        """Takes the metric of the builds D from its model."""
        metric, K = self.run.metric, D.shape[1]
        corners = np.zeros((2 * K + 1, K))
        for k, t in enumerate(self.run.tolerances):
            corners[2 * k + 1 : 2 * k + 3, k] = t.limit, -t.limit
        self.complete = model.complete
        first = model.fields(corners, np.concatenate([self.Z0, *self.Z_limits]))
        self.value0, *flat = metric.combine(first, model.weights).tolist()
        self.ends = [flat[2 * k : 2 * k + 2] for k in range(K)]
        state = self.run.state(np.zeros(K), self.Z0[0])
        self.fields = [k for k in metric.fields_of(state) if k is not None]
        self.nominal_fields = first[0].tolist() if self.fields else []
        self.per_field = model.fields(D, self.Z)
        self.values = metric.combine(self.per_field, model.weights)

    def _alone(self, waves: _Wavefronts) -> list[str]:
        """The tolerances whose products with others are not in the model."""
        K = len(self.run.tolerances)
        if K > 1 and (waves.pairs is None or not self.complete):
            return self.errors.named(range(K))
        return self.errors.named(waves.pairs.without) if waves.pairs else []

    def _end(self, k: int) -> tuple[list[float], np.ndarray, Optional[float]]:
        """Of the tolerance k: the metric at its limits, the compensators
        there, and the direction if it is one of many."""
        if k in self.turned:
            return self.turned[k]
        (column,) = self.errors.columns[k]
        return self.ends[column], self.Z_limits[column], None

    def report(
        self,
        waves: _Wavefronts,
        trials: int,
        check: Optional[dict],
        losses: _Losses,
    ) -> ToleranceAnalysis:
        metric, value0, probe = self.run.metric, self.value0, self.run.probe
        tolerances = self.errors.tolerances
        rows = []
        for k, t in enumerate(tolerances):
            (plus, minus), Zt, phi = self._end(k)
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
                "at_limit": [
                    c.label
                    for c, z in zip(self.run.compensators, Zt.T)
                    if _at_limit(z, c.limit).any()
                ],
            }
            if t.kind == "DFA":
                row["orientation"] = t.orientation if phi is None else phi
            if metric.is_rms_wavefront:
                row.update(rms_plus=plus, rms_minus=minus)
            rows.append(row)
        rss = math.sqrt(
            sum(max(abs(r["change_plus"]), abs(r["change_minus"])) ** 2 for r in rows)
        )
        Z, Z0 = self.Z, self.Z0
        return ToleranceAnalysis(
            nominal_rms=self.rms0,
            nominal_field_rms=self.fields_rms0,
            sensitivities=rows,
            rss_increase=rss,
            predicted=_statistics(
                metric, self.values, value0, metric.passes(self.values)
            ),
            predicted_fields=[
                {
                    str(p): metric.percentile(self.per_field[:, k], p, v0)
                    for p in PERCENTILES
                }
                for k, v0 in enumerate(self.nominal_fields)
            ],
            compensators=_moves(self.run.compensators, Z, Z0[0], *self.hold),
            trials=trials,
            vignetting=list(probe.pupils),
            reduced_fields=probe.reduced_fields,
            added_fields=_added(self.run),
            metric=metric,
            nominal=value0,
            fields=self.fields,
            nominal_fields=self.nominal_fields,
            check=check,
            without_cross_terms=self._alone(waves),
            _losses=losses,
            _r0=waves.r0,
            _A=waves.A,
            _B=waves.B,
            _G=waves.G,
            _start=waves.start,
            _limits=[c.limit for c in self.run.compensators],
            _tolerances=tolerances,
        )


def _moves(
    compensators: Sequence[Compensator],
    Z: np.ndarray,
    nominal: np.ndarray,
    hold: Optional[Hold] = None,
    columns: Optional[np.ndarray] = None,
) -> list[dict]:
    """How far each compensator went in builds whose settings are the rows of
    ``Z``; ``hold`` has theirs in ``columns``."""
    out = []
    for k, c in enumerate(compensators):
        z = Z[:, k]
        change = np.abs(z - nominal[k])
        alike: list[str] = []
        if hold is not None and columns is not None:
            at = columns.tolist()
            for group in hold.alike:
                if at[k] in group:
                    alike = [
                        compensators[at.index(j)].label
                        for j in group
                        if j != at[k] and j in at
                    ]
        out.append(
            {
                "compensator": c.label,
                "kind": c.kind,
                "units": c.units,
                "limit": c.limit,
                # the refocus of the nominal lens itself (best focus need
                # not be the image plane), and what tolerances add to it
                "nominal": float(nominal[k]),
                "mean": float(z.mean()),
                "std": float(z.std()),
                "max_abs": float(np.max(np.abs(z))),
                "typical_change": float(np.sqrt(np.mean(change**2))),
                "max_change": float(np.max(change)),
                "at_limit": (
                    0.0 if c.limit is None else float(np.mean(_at_limit(z, c.limit)))
                ),
                # by nature: what it does another one does too, or it does
                # nothing to this lens
                "same_as": alike,
                "idle": bool(
                    hold is not None
                    and columns is not None
                    and hold.idle[columns.tolist()[k]]
                ),
            }
        )
    return out


def _at_limit(z: Any, limit: Optional[float]) -> Any:
    return np.abs(z) >= (math.inf if limit is None else AT_LIMIT * limit)


def _added(run: _Run) -> list[dict]:
    """The fields added to those listed: number (from 0), where it is, in the
    units of the field table, and of which listed one it is an image."""
    fields = run.nominal.fields or []
    first = len(fields) - len(run.images)
    return [
        {
            "field": first + k,
            "x": fields[first + k].x,
            "y": fields[first + k].y,
            "of": i,
        }
        for k, i in enumerate(run.images)
    ]


def inverse_limits(
    analysis: Union[ToleranceAnalysis, ZoomToleranceAnalysis], total_increase: float
) -> list[dict]:
    """
    Inverse sensitivity: the limit for each tolerance at which it alone
    worsens the metric by total_increase / sqrt(K) (an equal share of an RSS
    budget over K tolerances), from the fitted model: raises an RMS, lowers
    an MTF, moves a focal length either way. Limits far beyond those analysed
    are extrapolations of the model.

    Of several zoom positions the one that worsens most sets the limit
    (``configuration``), so that the budget holds at each.
    """
    from scipy.optimize import brentq

    K = len(analysis._tolerances)
    share = total_increase / math.sqrt(max(K, 1))
    out = []
    for k, t in enumerate(analysis._tolerances):

        def at(d) -> np.ndarray:
            """The larger loss at +d and -d at each position."""
            return np.maximum(analysis._losses(k, d), analysis._losses(k, -d))

        def worst(d) -> float:
            return float(at(d).max()) - share

        hi = t.limit
        while worst(hi) < 0 and hi < 1e3 * t.limit:
            hi *= 2
        lim = brentq(worst, 1e-12 * t.limit, hi) if worst(hi) >= 0 else math.inf
        row = {
            "tolerance": t.label,
            "limit": lim,
            "analysed_limit": t.limit,
            "extrapolated": bool(lim > t.limit * 1.5),
        }
        if isinstance(analysis, ZoomToleranceAnalysis):
            k_worst = int(np.argmax(at(min(lim, hi))))
            row["configuration"] = analysis.positions[k_worst].configuration
        out.append(row)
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
    configurations: Configurations = None,
    whole_field: Optional[bool] = None,
) -> dict:
    """
    Exact Monte Carlo: each trial is perturbed, traced, its compensators
    re-optimized on the traced RMS wavefront, and its ``metric`` evaluated
    (the other parameters are as for :func:`analyze`).

    A build that cannot be traced, or on which the metric has no value, is
    counted in ``failed_trials``, with the reasons in ``failures``. It has no
    part in the mean, the spread and the percentiles, and does not pass: the
    ``yield`` is of all builds.

    With several ``configurations`` every build is measured at each of them
    (``positions``). The rest is then of the lens as a whole, as in
    :class:`ZoomToleranceAnalysis`; a build without a value at any position
    has none.
    """
    metric = metric or RMS_WAVEFRONT
    compensators = _adjustments(compensators)
    errors = _Errors(tolerances)
    builds, numbers = _begin(
        lens,
        errors.terms,
        compensators,
        metric,
        rings,
        configuration,
        configurations,
        whole_field,
    )
    metric = builds.runs[0].metric
    for run in builds.runs:
        for t in errors.terms:
            try:
                for label, L in _limit_cases(run.nominal, [t], run.apertures):
                    _fitted_residuals(label, L, run.probe)
            except ValueError:
                pass  # trials near a limit the lens cannot take count as failed
        run.finish()
    builds.find_alike()
    nominal = [math.nan] * len(builds.measured)
    still = np.zeros(len(errors.terms))
    Z = builds.refocus(still)
    if metric.better == "nominal":  # what the percentiles are counted from
        for i, p in enumerate(builds.measured):
            with _named(builds.names[p]):
                run = builds.runs[p]
                nominal[i] = run.values(run.state(still, Z[p]))[0]
    D = errors.draw(np.random.default_rng(seed), trials)
    built = list(_for_each(_traced_build, builds, D, workers))
    positions = []
    for i, p in enumerate(builds.measured):
        one = [b[i] for b in built]
        out = _counted(metric, one, nominal[i])
        out["compensation"] = [z for v, z, _ in one if math.isfinite(v)]
        out["compensators"] = (
            _moves(
                compensators,
                np.array(out["compensation"]),
                np.asarray(Z[p]),
                *builds.hold_of(p),
            )
            if out["compensation"]
            else []
        )
        out["vignetting"] = list(builds.runs[p].probe.pupils)
        out["reduced_fields"] = builds.runs[p].probe.reduced_fields
        out["added_fields"] = _added(builds.runs[p])
        if len(numbers) > 1:
            out |= {"configuration": numbers[p], "name": builds.names[p]}
        positions.append(out)
    if len(numbers) == 1:
        return positions[0]
    passed = np.all([metric.passes([b[0] for b in at]) for at in zip(*built)], axis=0)
    whole = _whole_builds(metric, built, nominal)
    out = _counted(metric, whole, 0.0, int(passed.sum()))
    return out | {"configurations": numbers, "positions": positions}


def _counted(
    metric: ToleranceMetric,
    built: Sequence[_Built],
    nominal: float,
    passed: Optional[int] = None,
) -> dict:
    """The statistics of traced builds, of which ``passed`` pass."""
    trials = len(built)
    values = [v for v, _, _ in built if math.isfinite(v)]
    arr = np.array(values)
    out: dict[str, Any] = {
        "metric": metric.model_dump(exclude_none=True),
        "better": metric.better,
        "units": metric.units,
        "trials": len(values),
        "failed_trials": trials - len(values),
        "failures": _reasons(built),
        "values": values,
        "mean": float(arr.mean()) if arr.size else math.nan,
        "std": float(arr.std()) if arr.size else math.nan,
        "percentiles": (
            {str(p): metric.percentile(arr, p, nominal) for p in PERCENTILES}
            if arr.size
            else {}
        ),
        "yield": None,
        "yield_range": None,
    }
    if metric.is_rms_wavefront:
        out["rms"] = values
    if metric.has_limits:
        if passed is None:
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


#: Irregularity that goes with the default tolerances, fringes.
IRREGULARITY = 1.0


def default_tolerances(
    lens: LensData,
    fringes: float = 3.0,
    thickness: float = 0.05e-3,
    index: float = 0.0005,
    abbe_fraction: float = 0.005,
    element_decenter: float = 0.025e-3,
    element_tilt: float = math.radians(1 / 60),
    surface_tilt: float = math.radians(1 / 60),
    irregularity: Optional[float] = None,
    symmetric_irregularity: Optional[float] = None,
) -> list[Tolerance]:
    """
    A starting tolerance set for every element. The default values are
    editable starting points of the kind used for commercial-precision
    optics, not a standard: set them from the fabricator's capabilities.

    Irregularities are left out unless asked for: ``irregularity`` (DFA) and
    ``symmetric_irregularity`` (DFS) are their limits in fringes, for every
    surface of the elements and every mirror. One fringe
    (:data:`IRREGULARITY`) goes with the default power of 3.
    """

    def figure(i: int) -> list[Tolerance]:
        limits: tuple[tuple[ToleranceKind, Optional[float]], ...] = (
            ("DFA", irregularity),
            ("DFS", symmetric_irregularity),
        )
        return [Tolerance(kind=kind, surface=i, limit=v) for kind, v in limits if v]

    from .materials import abbe_number

    out: list[Tolerance] = []
    for first, last in elements(lens):
        for i in range(first, last + 1):
            s = lens.surfaces[i]
            if s.radius:
                out.append(Tolerance(kind="DLF", surface=i, limit=fringes))
            out += figure(i)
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
    within = {i for first, last in elements(lens) for i in range(first, last + 1)}
    for i, s in enumerate(lens.surfaces):
        if s.material == "MIRROR" and i not in within:
            out += figure(i)
    return out
