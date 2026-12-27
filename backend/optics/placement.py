"""
Surfaces that are tilted and decentered by themselves.

A coordinate break moves every surface after it. A placement moves one
surface, and then either

- **returns** (decenter-and-return): the axis goes on as if the surface had
  not been moved, and the thickness after it is measured from where the axis
  met the undisturbed vertex; or
- **bends** (mirrors only): the axis goes on from the mirror's own vertex
  along the reflection of the axis that came in, so that a fold mirror is one
  row and not a mirror between two coordinate breaks.

A frame is an origin and a rotation whose columns are its x, y and z axes.
OPTICS.md ("Tilted and decentered surfaces") gives the definitions.
"""

from __future__ import annotations

import math

import numpy as np

from .base import SurfacePlacement

#: 180 degrees about z: what a reflection makes of a frame that is not turned.
_HALF_TURN = np.diag([-1.0, -1.0, 1.0])


def rotation(tx: float, ty: float, tz: float) -> np.ndarray:
    """Rotation matrix for tilts about x, then y, then z (radians)."""
    cx, sx = math.cos(tx), math.sin(tx)
    cy, sy = math.cos(ty), math.sin(ty)
    cz, sz = math.cos(tz), math.sin(tz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def angles(R: np.ndarray) -> tuple[float, float, float]:
    """The tilts (about x, y and z) of a rotation: the inverse of
    :func:`rotation`. With a y tilt of 90 degrees, where only the sum or the
    difference of the other two counts, the z tilt is 0."""
    flat = math.hypot(R[0, 0], R[1, 0])
    ty = math.atan2(-R[2, 0], flat)
    if flat < 1e-12:
        return math.atan2(-R[1, 2], R[1, 1]), ty, 0.0
    return math.atan2(R[2, 1], R[2, 2]), ty, math.atan2(R[1, 0], R[0, 0])


def surface_frame(p: SurfacePlacement) -> tuple[np.ndarray, np.ndarray]:
    """(origin, rotation) of the surface in the frame of the axis at it."""
    turn = rotation(p.tilt_x, p.tilt_y, p.tilt_z)
    shift = np.array([p.decenter_x, p.decenter_y, p.decenter_z])
    if p.order != "decenter_then_tilt":
        shift = turn @ shift
    return shift, turn


def bent(turn: np.ndarray) -> np.ndarray:
    """
    The rotation of the axis after a mirror turned by ``turn``: its x and y
    axes are the mirror images of those of the axis that came in, and its z
    axis is the mirror image of theirs reversed, because light travels
    towards -z after a mirror. Two breaks give the same: ``turn`` before the
    mirror and tilts x, y and -z in the reverse order after it, which for a
    tilt about x or y alone is the same tilt again.
    """
    return turn @ _HALF_TURN @ turn.T @ _HALF_TURN


def axis_frame(p: SurfacePlacement) -> tuple[np.ndarray, np.ndarray]:
    """(origin, rotation) of the axis after the surface in that before it."""
    if not p.bend:
        return np.zeros(3), np.eye(3)
    shift, turn = surface_frame(p)
    return shift, bent(turn)
