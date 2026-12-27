"""
A lens written with coordinate breaks alone.

Lens files have no place for Kestrova's tilts and decenters of one surface
(:mod:`optics.placement`), so a file gets the same geometry from coordinate
breaks: one before the surface, and after it what undoes the first (an axis
that returns) or turns the axis on (a mirror that bends it). A decenter and
tilt are undone by two breaks, first the tilt, then the decenter: some programs
read a break's order from a file only as decenter first. A z decenter becomes
part of the thicknesses, which every format has.

The result is for a file: it has no merit function or constraints, and what
varied or was picked up in a tilt or decenter of such a surface is written as
its value, which the returned warnings say.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..lens_data import (
    _CB_PARAMS,
    LensData,
    LensSurface,
    MeritSpec,
    Pickup,
    ZoomRow,
    configured,
    placement_of,
    resolve,
)
from ..placement import angles, bent, rotation

_DECENTER_FIRST = "decenter_then_tilt"
_TILT_FIRST = "tilt_then_decenter"


def _turn(s: LensSurface) -> np.ndarray:
    return rotation(s.tilt_x, s.tilt_y, s.tilt_z)


def _break(label: str, turn: Optional[np.ndarray] = None, **kw) -> LensSurface:
    if turn is not None:
        kw.update(zip(("tilt_x", "tilt_y", "tilt_z"), angles(turn)))
    return LensSurface(label=label, surface_type="coordinate_break", **kw)


def _around(
    s: LensSurface, along: bool, apart: bool
) -> tuple[list[LensSurface], list[LensSurface]]:
    """The breaks before a surface and those after it, of which the last takes
    the surface's thickness. ``along`` keeps a place for a z decenter,
    ``apart`` one for the tilt back before the decenter back."""
    turn, dz = _turn(s), s.decenter_z
    first = s.break_order == _DECENTER_FIRST
    before = []
    if along and first:
        before.append(_break("", thickness=dz))
    enter = _break(
        "",
        decenter_x=s.decenter_x,
        decenter_y=s.decenter_y,
        tilt_x=s.tilt_x,
        tilt_y=s.tilt_y,
        tilt_z=s.tilt_z,
        break_order=s.break_order,
    )
    if not first:
        enter.thickness = dz
    before.append(enter)
    if s.axis_after == "bend":
        after = [_break("", turn.T @ bent(turn), thickness=s.thickness)]
        s.thickness = 0.0
        return before, after
    back = _break(
        "",
        None if apart else turn.T,
        decenter_x=-s.decenter_x,
        decenter_y=-s.decenter_y,
        thickness=s.thickness - (dz if first else 0.0),
    )
    s.thickness = 0.0 if first else -dz
    return before, [_break("", turn.T), back] if apart else [back]


def _shifted(s: LensSurface) -> bool:
    return bool(s.decenter_x or s.decenter_y)


def _tilted(s: LensSurface) -> bool:
    return bool(s.tilt_x or s.tilt_y or s.tilt_z)


def _decenter_first(s: LensSurface) -> None:
    """The same break with its decenter before its tilt."""
    if s.break_order != _DECENTER_FIRST:
        shift = _turn(s) @ [s.decenter_x, s.decenter_y, s.decenter_z]
        s.decenter_x, s.decenter_y, s.decenter_z = (float(v) for v in shift)
        s.break_order = _DECENTER_FIRST


def with_coordinate_breaks(
    lens: LensData, decenter_first: bool = False
) -> tuple[LensData, list[int], list[str]]:
    """
    (the lens with coordinate breaks in place of its surfaces' own tilts and
    decenters, the row of each surface in it, warnings). ``decenter_first``
    writes every break with its decenter before its tilt, for a format that
    knows no other order. The lens itself where it has nothing to replace.
    """
    n = lens.num_configurations
    each = [
        resolve(configured(lens, k) if n > 1 else lens, fill_apertures=False)
        for k in range(n)
    ]
    placed = {
        i
        for i in range(len(lens.surfaces))
        if any(placement_of(one.surfaces[i]) is not None for one in each)
    }
    turned = {
        i
        for i, s in enumerate(lens.surfaces)
        if s.surface_type == "coordinate_break" and s.break_order != _DECENTER_FIRST
    }
    if not placed and not (decenter_first and turned):
        return lens, list(range(len(lens.surfaces))), []

    warnings: list[str] = []
    rows: list[LensSurface] = []
    where: list[int] = []  # each surface's row
    thickness: dict[int, tuple[int, float]] = {}  # of placed ones: row, less
    built: list[list[LensSurface]] = [[] for _ in each]
    for i, s in enumerate(lens.surfaces):
        kept = s.model_copy(deep=True)
        if i not in placed:
            where.append(len(rows))
            rows.append(kept)
            for new, one in zip(built, each):
                new.append(one.surfaces[i].model_copy(deep=True))
            continue
        along = any(one.surfaces[i].decenter_z for one in each)
        apart = s.break_order == _DECENTER_FIRST and any(
            _shifted(one.surfaces[i]) and _tilted(one.surfaces[i]) for one in each
        )
        apart = apart and s.axis_after == "return"
        groups = []
        for new, one in zip(built, each):
            own = one.surfaces[i].model_copy(deep=True)
            before, behind = _around(own, along, apart)
            groups.append((before, behind))
            new += [*before, own, *behind]
        before, behind = groups[0]
        after = behind[-1]
        fixed = sorted((set(s.variables) | set(s.pickups)) & set(_CB_PARAMS))
        fixed += [
            r.parameter
            for r in lens.zoom
            if r.surface == i and r.variable and r.parameter in _CB_PARAMS
        ]
        note = f"Surface {i} is tilted or decentered by itself: written between"
        warnings.append(
            f"{note} coordinate breaks"
            + " (rows of their own in the file)"
            + (f", with {', '.join(fixed)} as a fixed value" if fixed else "")
        )
        less = each[0].surfaces[i].thickness - after.thickness
        zoomed = {
            one.surfaces[i].thickness - b[-1].thickness
            for one, (_, b) in zip(each, groups)
        }
        if len(zoomed) > 1 and _picked_up(lens, i, ("thickness",)):
            raise ValueError(
                f"Surface {i}: a file cannot hold a z decenter that zooms where "
                "the thickness is picked up"
            )
        if _picked_up(lens, i, ("decenter_z",), others=True) or (
            _picked_up(lens, i, _CB_PARAMS[:2], others=True)
            and decenter_first
            and s.break_order != _DECENTER_FIRST
        ):
            raise ValueError(
                f"Surface {i}: a file cannot hold a pickup from its decenter"
            )
        where.append(len(rows) + len(before))
        thickness[i] = where[i] + len(behind), less
        kept.thickness = built[0][where[i]].thickness
        for held in (kept.solves, kept.pickups):
            if "thickness" in held:
                getattr(after, "solves" if held is kept.solves else "pickups")[
                    "thickness"
                ] = held.pop("thickness")
        if "thickness" in kept.variables:
            after.variables = ["thickness"]
        kept.variables = [
            v for v in kept.variables if v != "thickness" and v not in _CB_PARAMS
        ]
        kept.pickups = {k: p for k, p in kept.pickups.items() if k not in _CB_PARAMS}
        rows += [*(b.model_copy(deep=True) for b in before), kept]
        rows += [b if b is after else b.model_copy(deep=True) for b in behind]
        if "thickness" in after.pickups:
            p = after.pickups["thickness"]
            after.pickups["thickness"] = p.model_copy(
                update={"offset": p.offset - less}
            )
    for new in [rows, *built]:
        for i, k in enumerate(where):
            new[k].axis_after = "return"
            if i in placed:
                for name in _CB_PARAMS:
                    setattr(new[k], name, 0.0)
                new[k].break_order = _DECENTER_FIRST
    if decenter_first:
        for new in [rows, *built]:
            for s in new:
                if s.surface_type == "coordinate_break":
                    _decenter_first(s)

    for s in rows:
        s.pickups = {
            name: _moved_pickup(name, p, where, thickness, placed)
            for name, p in s.pickups.items()
        }
    zoom, seen = [], set()
    for r in lens.zoom:
        if r.surface is None:
            zoom.append(r.model_copy(deep=True))
            continue
        k = where[r.surface]
        if r.surface in placed and r.parameter in (*_CB_PARAMS, "thickness"):
            continue  # its breaks zoom, below
        if decenter_first and r.surface in turned and r.parameter in _CB_PARAMS:
            continue
        zoom.append(r.model_copy(update={"surface": k}, deep=True))
        seen.add((k, r.parameter))
    follows = {
        k: any(
            r.surface == i and r.parameter == "thickness" and r.variable
            for r in lens.zoom
        )
        for i, (k, _) in thickness.items()
    }
    for k in range(len(rows)):
        if rows[k].surface_type != "coordinate_break" and k not in where:
            continue
        for name in ("thickness", *_CB_PARAMS):
            values: list[Optional[float]] = [getattr(new[k], name) for new in built]
            if (k, name) in seen or all(v == values[0] for v in values):
                continue
            if name in rows[k].solves or name in rows[k].pickups:
                continue  # found anew at each position
            zoom.append(
                ZoomRow(
                    surface=k,
                    parameter=name,
                    values=values,
                    variable=name == "thickness" and follows.get(k, False),
                )
            )
    out = lens.model_copy(
        update={
            "surfaces": rows,
            "zoom": zoom,
            "constraints": [],
            "merit": MeritSpec(),
            "python_targets": [],
        }
    )
    return LensData.model_validate(out.model_dump()), where, warnings


def _picked_up(
    lens: LensData, i: int, names: tuple[str, ...], others: bool = False
) -> bool:
    """Whether another surface, or without ``others`` the surface itself too,
    picks up one of these parameters of surface i."""
    if not others and any(name in lens.surfaces[i].pickups for name in names):
        return True
    return any(
        p.source == i and (p.parameter or name) in names
        for s in lens.surfaces
        for name, p in s.pickups.items()
    )


def _moved_pickup(
    name: str,
    p: Pickup,
    where: list[int],
    thickness: dict[int, tuple[int, float]],
    placed: set[int],
) -> Pickup:
    """A pickup from the same parameter where it is now."""
    source, what = p.source, p.parameter or name
    if source not in placed:
        return p.model_copy(update={"source": where[source]})
    if what == "thickness":
        row, less = thickness[source]
        return p.model_copy(update={"source": row, "offset": p.offset + p.scale * less})
    if what in _CB_PARAMS:  # held by the break before the surface
        return p.model_copy(update={"source": where[source] - 1})
    return p.model_copy(update={"source": where[source]})
