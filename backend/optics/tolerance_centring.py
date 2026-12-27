"""
What tolerancing needs when a lens is centred as it is built: when elements
are moved sideways or tilted to undo errors (the "decenter" and "tilt"
compensators of :mod:`optics.tolerancing`).

**The field on all sides.** The field table of a centred lens usually lists
points on one side of the axis, which stand for the whole field: the image is
the same all round. A lens with decentered elements has no such symmetry, and
an adjustment that is best for one side alone can spoil the others. It would,
say, tilt the image to follow the curvature of the field on the side listed.
:func:`all_sides` adds the points that the listed ones stand for.

**Adjustments that do the same, or nothing.** A sphere moved sideways and one
turned about a point near by are the same, so any amount of the one can be
undone by the other, and least squares would find huge moves that cancel.
:class:`Hold` finds such combinations once for a run, from the nominal lens,
and holds them: compensators that do the same share what there is to do, and
one that does nothing stays where it is.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np

from . import raytrace as rt
from .fields import resolve_fields
from .lens_data import LensData, _merit_system
from .models import FieldPoint

# =============================================================================
# The field on all sides of the axis
# =============================================================================

_Turn = Callable[[FieldPoint], FieldPoint]


def _moved(f: FieldPoint, x: float, y: float, v: tuple) -> FieldPoint:
    vux, vlx, vuy, vly = v
    return f.model_copy(
        update={"x": x, "y": y, "vux": vux, "vlx": vlx, "vuy": vuy, "vly": vly}
    )


def _across_x(f: FieldPoint) -> FieldPoint:
    """The mirror image with -x for x, of the point and of its pupil."""
    return _moved(f, -f.x, f.y, (f.vlx, f.vux, f.vuy, f.vly))


def _across_y(f: FieldPoint) -> FieldPoint:
    return _moved(f, f.x, -f.y, (f.vux, f.vlx, f.vly, f.vuy))


def _quarter(f: FieldPoint) -> FieldPoint:
    """The point turned by 90 degrees, from x towards y, with its pupil."""
    return _moved(f, -f.y, f.x, (f.vly, f.vuy, f.vux, f.vlx))


def _mirrored(seq: rt.Sequence, axis: int) -> bool:
    """Whether a lens is its own mirror image across the plane where x (axis
    0) or y (axis 1) is 0."""
    flip = np.eye(3)
    flip[axis, axis] = -1.0

    def same_place(origin, rotation) -> bool:
        return bool(
            abs(origin[axis]) < 1e-12
            and np.allclose(flip @ rotation @ flip, rotation, atol=1e-12)
        )

    if not same_place(seq.image_origin, seq.image_rotation):
        return False
    for s in seq.surfaces:
        if not same_place(s.origin, s.rotation):
            return False
        if s.shape.rotationally_symmetric:
            continue
        r = 0.5 * s.semi_aperture if math.isfinite(s.semi_aperture) else 1e-3
        x, y = r * np.array([0.3, 0.7, 0.45]), r * np.array([0.6, 0.2, -0.5])
        other = s.shape.sag(-x, y) if axis == 0 else s.shape.sag(x, -y)
        if not np.allclose(s.shape.sag(x, y), other, rtol=1e-9, atol=1e-15):
            return False
    return True


def _listed(lens: LensData) -> tuple[Optional[str], list[FieldPoint]]:
    """The field type and table, also of a lens that leaves them out."""
    if lens.fields:
        return lens.field_type, list(lens.fields)
    tracing, fields = resolve_fields(_merit_system(lens))
    seq = rt.build_sequence(tracing)
    height, distance = tracing.object.height, seq.surfaces[0].z - seq.object_z
    if not seq.object_infinite:
        points = [FieldPoint(y=f.hy * height, weight=f.weight) for f in fields]
        return "object_height", points
    return "angle", [
        FieldPoint(y=math.atan(f.hy * height / distance), weight=f.weight)
        for f in fields
    ]


def all_sides(lens: LensData) -> tuple[LensData, list[int]]:
    """
    (the lens with the field points added that the listed ones stand for by
    its symmetry, of which entry each of those is an image). The listed ones
    keep their places, and share their weights with their images, so that what
    is averaged over the field of the lens as designed stays the same.

    - A lens that is symmetric about the axis, with all fields on one line
      through it: each point also at 90, 180 and 270 degrees. The list stands
      for a round field.
    - Otherwise, where the lens is its own mirror image in x or y: each point
      also mirrored. Fields listed in x and y are those of a sensor, whose
      four quarters are then all there.
    - A lens without such a symmetry has the fields listed.
    """
    kind, listed = _listed(lens)
    seq = rt.build_sequence(_merit_system(lens))
    size = max(math.hypot(f.x, f.y) for f in listed)
    if not size:
        return lens, []
    farthest = max(listed, key=lambda f: math.hypot(f.x, f.y))
    on_a_line = all(
        abs(f.x * farthest.y - f.y * farthest.x) <= 1e-9 * size**2 for f in listed
    )
    turns: list[_Turn] = [lambda f: f]
    if on_a_line and rt._centred(seq):
        turns += [
            _quarter,
            lambda f: _quarter(_quarter(f)),
            lambda f: _quarter(_quarter(_quarter(f))),
        ]
    else:
        across = [_mirrored(seq, 0), _mirrored(seq, 1)]
        if across[0]:
            turns.append(_across_x)
        if across[1]:
            turns.append(_across_y)
        if all(across):
            turns.append(lambda f: _across_x(_across_y(f)))

    points: list[FieldPoint] = [f.model_copy() for f in listed]
    weights = [0.0] * len(points)
    images: list[int] = []

    def place(f: FieldPoint) -> Optional[int]:
        near = 1e-9 * size
        for k, p in enumerate(points):
            if abs(p.x - f.x) <= near and abs(p.y - f.y) <= near:
                return k
        return None

    for i, f in enumerate(listed):
        orbit: list[int] = []
        for turn in turns:
            image = turn(f)
            k = place(image) if orbit else i
            if k is None:
                k = len(points)
                points.append(image)
                weights.append(0.0)
                images.append(i)
            if k not in orbit:
                orbit.append(k)
        for k in orbit:
            weights[k] += f.weight / len(orbit)
    if not images:
        return lens, []
    fields = [p.model_copy(update={"weight": w}) for p, w in zip(points, weights)]
    return lens.model_copy(update={"fields": fields, "field_type": kind}), images


# =============================================================================
# Adjustments that do the same, or nothing
# =============================================================================

#: Of a combination of moves, each scaled to have an effect of 1 by itself, the
#: least effect for which it is made.
ALIKE = 0.05
#: RMS wavefront (waves) that the longest reach of a compensator changes when
#: it is said to do nothing.
_NOTHING = 1e-4
#: The cost of moves that do nothing, over that of what they would be for: as
#: good as none, but what decides between moves that do the same.
_COST = 1e-3
#: A compensator is at its limit from this share of it.
AT_LIMIT = 1.0 - 1e-6


class Hold:
    """
    Which moves of a run's compensators are made, from the derivatives ``G``
    (residuals, compensators) of the nominal lens's wavefronts by each.
    ``reach`` is None for a thickness, and for a tilt or a decenter how far
    such a compensator might go.

    Each compensator counts in units of what it does. Of the tilts and
    decenters, less what the thicknesses can do as well, the combinations are
    found (principal axes) that do less than :data:`ALIKE` where the moves by
    themselves would do 1. These are held at 0: among settings that do the
    same, the one that moves least is taken. The choice belongs to the run, so
    builds do not differ by it, and everything else is exact least squares.
    Where a compensator is at its limit, one that does the same goes on.
    """

    def __init__(self, G: np.ndarray, reach: Sequence[Optional[float]]):
        n = G.shape[1]
        size = np.sqrt(np.einsum("ij,ij->j", G, G))
        far = np.array([1.0 if r is None else r for r in reach])
        idle = size * far <= np.where([r is None for r in reach], 0.0, _NOTHING)
        #: how far each goes for an effect of 1
        self.scale = np.where(idle, far, 1.0 / np.where(idle, 1.0, size))
        #: which do nothing by themselves
        self.idle = idle
        moves = np.array([k for k in range(n) if reach[k] is not None and not idle[k]])
        others = [k for k in range(n) if reach[k] is None and not idle[k]]
        held = np.zeros((n, n))
        held[idle, idle] = 1.0
        if len(moves):
            unit = G * self.scale
            C, T = unit[:, moves], unit[:, others]
            if others:
                C = C - T @ np.linalg.lstsq(T, C, rcond=1e-7)[0]
            values, V = np.linalg.eigh(np.einsum("ij,ik->jk", C, C))
            weak = V[:, values < ALIKE**2]
            held[moves[:, None], moves] = weak @ weak.T
        self._held = held
        self._kept = np.eye(n) - held
        #: groups of compensators that do the same
        self.alike = _groups(held, moves.tolist())

    @property
    def matters(self) -> bool:
        return bool(self._held.any())

    def slopes(self, G: np.ndarray) -> np.ndarray:
        """The derivatives ``G`` (..., compensators) by the moves made."""
        kept = self.scale[:, None] * self._kept / self.scale
        return np.einsum("...j,jk->...k", G, kept)

    def along(self, Z: np.ndarray) -> np.ndarray:
        """The part of the moves ``Z`` (..., compensators) that does
        something."""
        return np.einsum("...j,kj->...k", Z / self.scale, self._kept) * self.scale

    def solve(
        self, H: np.ndarray, g: np.ndarray, limits: Sequence[Optional[float]]
    ) -> np.ndarray:
        """The moves (builds, compensators) within +-limits that make
        z'Hz / 2 + g'z least, for one H or one of each build and g of each."""
        s, kept = self.scale, self._kept
        H = np.einsum("ij,njk,kl->nil", kept, s[:, None] * H * s, kept)
        H = 0.5 * (H + np.swapaxes(H, 1, 2)) + _COST**2 * self._held
        g = (g * s) @ kept
        most = np.array([np.inf if v is None else v for v in limits]) / s
        return bounded(H, g, most) * s


def _groups(held: np.ndarray, moves: list[int]) -> list[list[int]]:
    """The compensators that share a held combination, a group each."""
    left, out = list(moves), []
    while left:
        group = [left.pop(0)]
        for k in group:
            joined = [j for j in left if abs(held[k, j]) > 1e-3]
            group += joined
            left = [j for j in left if j not in joined]
        if len(group) > 1:
            out.append(sorted(group))
    return out


def bounded(H: np.ndarray, g: np.ndarray, most: np.ndarray) -> np.ndarray:
    """
    The y (builds, n) within +-``most`` that makes y'Hy / 2 + g'y least, for
    H (1 or builds, n, n) and g (builds, n), all builds at once by a
    primal-dual active set: it guesses which are at a limit, solves for the
    others, and corrects the guess by the signs of the multipliers. Where the
    guesses go round in circles one build at a time is solved.
    """
    count, n = g.shape
    # variables without effect stay at 0
    H = H + 1e-14 * np.eye(n)
    out = np.linalg.solve(np.broadcast_to(H, (count, n, n)), -g[:, :, None])[:, :, 0]
    todo = np.flatnonzero(np.any(np.abs(out) > most, axis=1))
    if not len(todo):
        return out
    finite = np.where(np.isfinite(most), most, 0.0)
    H, g = np.broadcast_to(H, (count, n, n))[todo], g[todo]
    along = np.einsum("nii->ni", H)
    y, side = out[todo], np.zeros((len(todo), n))
    going = np.ones(len(todo), dtype=bool)
    for _ in range(3**n + 1 if n < 4 else 40):
        push = -(np.einsum("nij,nj->ni", H, y) + g)  # what a limit holds back
        now = (push + along * (y - most) > 0).astype(float)
        now -= push + along * (y + most) < 0
        going = np.any(now != side, axis=1)
        if not going.any():
            break
        side = np.where(going[:, None], now, side)
        some, at = np.flatnonzero(going), side[going]
        fixed = at != 0
        value = at * finite
        A = np.where(fixed[:, :, None], np.eye(n), H[some])
        b = np.where(fixed, value, -g[some])
        y[some] = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    for i in np.flatnonzero(going):
        y[i] = _bounded_one(H[i], g[i], most)
    out[todo] = np.clip(y, -most, most)
    return out


def _bounded_one(H: np.ndarray, g: np.ndarray, most: np.ndarray) -> np.ndarray:
    from scipy.optimize import lsq_linear

    L = np.linalg.cholesky(H)
    b = -np.linalg.solve(L, g)
    return lsq_linear(L.T, b, bounds=(-most, most), tol=1e-14).x
