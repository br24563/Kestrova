"""
Field angles of an object at infinity, up to and beyond 90 degrees.

A field point (:class:`~optics.models.FieldPoint`) states its direction by two
angles x and y, in one of two ways:

- ``angle``: they are the angles of the direction seen from above and from the
  side: its tangents are (tan x, tan y). This is how lens files give fields.
  With both angles set it ends at 90 degrees, where the tangents do. A point
  with only one of them set lies on that axis at that angle, below 180 degrees.
- ``polar_angle``: the angle to the axis is hypot(x, y), towards (x, y).

On the x and y axes the two are the same. Towards a corner they are not: x and
y of 30 degrees are 39.2 degrees off axis in the first and 42.4 in the second.

A *relative* field, such as 0.7, is a fraction of the largest one: of its
tangent while that is below 90 degrees, as it is of an object height, and of
the angle itself from there on (:func:`relative_angle`).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .models import WIDE_FIELD, FieldPoint, FieldType

#: The field types that state an object at infinity's directions.
ANGLE_TYPES = ("angle", "polar_angle")


def relative_angle(full: float, h: float) -> float:
    """
    Field angle at the fraction ``h`` of a full field angle ``full`` (rad).

    The fraction is one of the tangent, as of an object height, while the full
    field is below 90 degrees, and one of the angle itself from there on,
    where the tangent ends.
    """
    if abs(full) < WIDE_FIELD:
        return math.atan(math.tan(full) * h)
    return full * h


def field_direction(full: float, hx: float, hy: float) -> np.ndarray:
    """Unit direction of the collimated beam of field (hx, hy), fractions of
    the full field angle ``full`` (see relative_angle), towards (hx, hy)."""
    if abs(full) < WIDE_FIELD:
        t = math.tan(full)
        dvec = np.array([t * hx, t * hy, 1.0])
        return dvec / np.linalg.norm(dvec)
    r = math.hypot(hx, hy)
    if r == 0.0:
        return np.array([0.0, 0.0, 1.0])
    s = math.sin(full * r) / r
    return np.array([s * hx, s * hy, math.cos(full * r)])


def check_full_field(angle: float) -> float:
    """The angle, if an object at infinity can be at it."""
    if not abs(angle) < math.pi:
        raise ValueError(
            f"A field angle must be below 180 degrees, not {math.degrees(angle):.6g}"
        )
    return angle


def off_axis(point: FieldPoint, kind: str) -> tuple[float, float, float]:
    """(angle to the axis (rad, 0 or more), and the unit vector towards which,
    in x and y) of a field point of one of the ANGLE_TYPES."""
    x, y = point.x, point.y
    if kind == "polar_angle" or not (x and y):
        angle = check_full_field(math.hypot(x, y))
        return (angle, x / angle, y / angle) if angle else (0.0, 0.0, 1.0)
    if max(abs(x), abs(y)) >= WIDE_FIELD:
        raise ValueError(
            "A field with angles in both x and y takes them as direction "
            "tangents, which end at 90 degrees: "
            f"({math.degrees(x):.6g}, {math.degrees(y):.6g}) degrees has no "
            "direction. Give the field table as polar angles (field_type "
            "'polar_angle'), whose x and y may reach further"
        )
    tx, ty = math.tan(x), math.tan(y)
    r = math.hypot(tx, ty)
    return math.atan(r), tx / r, ty / r


def is_wide(points: Sequence[FieldPoint], kind: str) -> bool:
    """Whether a point of a table of one of the ANGLE_TYPES is at 90 degrees
    or more."""
    return any(off_axis(p, kind)[0] >= WIDE_FIELD for p in points)


def as_type(point: FieldPoint, kind: str, to: str) -> FieldPoint:
    """The point with its direction stated as the other angle type. Raises
    ValueError where ``angle`` cannot state it."""
    if kind == to or not (point.x and point.y):
        return point
    angle, sx, sy = off_axis(point, kind)
    return point.model_copy(update=_stated(angle, sx, sy, to))


def _stated(angle: float, sx: float, sy: float, kind: str) -> dict:
    """x and y of the direction at ``angle`` off axis towards (sx, sy)."""
    if kind == "polar_angle" or not (sx and sy):
        return {"x": angle * sx, "y": angle * sy}
    if angle >= WIDE_FIELD:
        raise ValueError(
            f"Direction tangents end at 90 degrees: they cannot state a field "
            f"{math.degrees(angle):.6g} degrees off axis in both x and y"
        )
    t = math.tan(angle)
    return {"x": math.atan(t * sx), "y": math.atan(t * sy)}


def scaled(
    points: Sequence[FieldPoint], kind: FieldType, old: float, new: float
) -> tuple[list[FieldPoint], FieldType]:
    """
    (the table, its type) when its full field changes from the angle ``old`` to
    ``new``. Each point keeps its relative field: tangents scale while all
    angles are below 90 degrees, else the angles themselves. The table becomes
    one of polar angles if direction tangents cannot state it any more.
    """
    check_full_field(new)
    wide = max(abs(old), abs(new)) >= WIDE_FIELD or is_wide(points, kind)
    if not wide and kind == "angle":
        r = math.tan(new) / math.tan(old)
        return [
            p.model_copy(
                update={
                    "x": math.atan(math.tan(p.x) * r),
                    "y": math.atan(math.tan(p.y) * r),
                }
            )
            for p in points
        ], kind
    r = new / old if wide else math.tan(new) / math.tan(old)
    places = []
    for p in points:
        angle, sx, sy = off_axis(p, kind)
        angle = angle * r if wide else math.atan(math.tan(angle) * r)
        if angle < 0:
            angle, sx, sy = -angle, -sx, -sy
        places.append((check_full_field(angle), sx, sy))
    if any(a >= WIDE_FIELD and sx and sy for a, sx, sy in places):
        kind = "polar_angle"
    return [
        p.model_copy(update=_stated(*place, kind)) for p, place in zip(points, places)
    ], kind
