"""
Beam footprints: where each field's beam meets a surface, and what is lost.

Rays are aimed across the pupil of each field (the area samples of
:func:`optics.fields.pupil_samples`, so the shares below are shares of pupil
area) and traced without clipping. Each is then given one status, by the
first thing that stops it on its way to the image:

- ``passed``: it reaches the image;
- ``blocked_here``: it meets the chosen surface outside its clear aperture;
- ``blocked_after``, ``failed_after``: it passes the chosen surface and is
  lost at a later one;
- ``blocked_before``, ``failed_before``: it is lost earlier and does not
  arrive.

"Blocked" is by a clear aperture (its edge, shape or obscuration), as in
every ray trace; "failed" is a ray that misses a surface, is reflected
totally or cannot be aimed. No ray is left out: ``lost`` counts them by the
surface that stops them.

Positions are in the surface's own coordinates (metres from its vertex;
tilted with it), as its clear aperture is. Vignetting factors reduce the
pupil that is sampled, as in every other analysis: ``pupil_fraction`` is
what they leave.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Optional, Sequence

import numpy as np

from . import lens_data as ld
from . import raytrace as rt
from .fields import pupil_samples, resolve_fields
from .pupil import vignetted_pupil

#: Rays along the edge of the pupil, for the outline.
_RIM = 72
#: A surface that is not one of the trace's: flat, no change of medium.
_NOWHERE = 1e6  # m, half-width of an aperture that blocks nothing


def _modelled(lens: ld.LensData, surface: int):
    """(system, label of the chosen surface, labels) of a resolved lens, with
    ``surface`` kept as a surface of the trace even if it does nothing."""
    row = lens.surfaces[surface]
    if row.surface_type == "coordinate_break":
        raise ValueError(f"Surface {surface} is a coordinate break: no beam meets it")
    stop_semi = lens.surfaces[lens.stop_index].semi_diameter or 0.0
    system, labels = ld._build(lens, stop_semi, placeholder=False)
    if surface in labels:
        return system, labels
    # a reference surface: give it an aperture that blocks nothing
    kept = lens.model_copy(deep=True)
    kept.surfaces[surface].semi_diameter = None
    kept.surfaces[surface].aperture_shape = "rectangular"
    kept.surfaces[surface].aperture_half_x = _NOWHERE
    kept.surfaces[surface].aperture_half_y = _NOWHERE
    return ld._build(kept, stop_semi, placeholder=False)


def _up_to(seq: rt.Sequence, k: int) -> rt.Sequence:
    """The sequence that ends where rays meet surface ``k``: a ray is valid
    in it if it gets there, whatever happens to it there."""
    last = seq.surfaces[k]
    if last.kind in ("ideal", "stop", "dummy"):
        met = replace(last, kind="dummy", focal_length=None, n_after=last.n_before)
    else:
        met = replace(last, kind="refract", phase=None, n_after=last.n_before)
        if last.kind == "reflect":  # the ray goes on as it came
            met.direction = -last.direction
    return rt.Sequence(
        surfaces=[*seq.surfaces[:k], met],
        wavelength=seq.wavelength,
        object_z=seq.object_z,
        object_height=seq.object_height,
        object_infinite=seq.object_infinite,
        image_z=last.z,
        image_origin=last.origin,
        image_rotation=last.rotation,
        image_direction=seq.image_direction,
        n_object=seq.n_object,
        n_image=last.n_before,
        stop_index=min(seq.stop_index, k),
        object_angle=seq.object_angle,
    )


def _hits(surface: rt.Surface, points: np.ndarray) -> np.ndarray:
    """Global points in a surface's coordinates."""
    return (points - surface.origin) @ surface.rotation


def _fates(seq: rt.Sequence, p0, d0, aimed):
    """For each ray, the sequence surface that first stops it (the number of
    surfaces for the image or none, -1 if it cannot be aimed) and whether an
    aperture does (True) or the ray fails (False)."""
    n, m = len(p0), len(seq.surfaces)
    bundle = rt.trace_bundle(seq, p0, d0, clip=False)
    stopped = np.full(n, m)
    by_aperture = np.zeros(n, dtype=bool)
    whole = aimed & bundle.valid
    alive = np.ones(n, dtype=bool)
    broken = np.flatnonzero(aimed & ~bundle.valid)
    for j, s in enumerate(seq.surfaces):
        points = bundle.points[:, j + 1].copy()
        arrives = whole.copy()
        if broken.size:
            # traced to here only: a ray that fails later still arrives
            part = rt.trace_bundle(_up_to(seq, j), p0[broken], d0[broken], clip=False)
            points[broken] = part.points[:, j + 1]
            arrives[broken] = part.valid
        misses = alive & aimed & ~arrives
        local = _hits(s, points)
        r = np.hypot(local[:, 0], local[:, 1])
        with np.errstate(invalid="ignore"):
            inside = rt._inside_aperture(s, local[:, 0], local[:, 1], r)
        cut = alive & arrives & ~inside
        stopped[misses | cut] = j
        by_aperture[cut] = True
        alive &= arrives & inside
    failed_at_image = alive & aimed & ~bundle.valid
    stopped[~aimed] = -1
    lost = ~aimed | (stopped < m) | failed_at_image
    return bundle, stopped, by_aperture, lost


def _clear_aperture(s: rt.Surface, automatic: bool) -> Optional[dict]:
    if s.semi_aperture is None and s.aperture_xy is None and not s.obscuration:
        return None
    shape, half_x, half_y = s.aperture_xy or ("circular", None, None)
    return {
        "shape": shape,
        "semi_diameter": s.semi_aperture,
        "half_x": half_x,
        "half_y": half_y,
        "obscuration": s.obscuration or None,
        "automatic": automatic,
    }


def footprint(
    lens: ld.LensData,
    surface: int,
    configuration: int = 0,
    fields: Optional[Sequence[int]] = None,
    wavelengths: Optional[Sequence[float]] = None,
    rings: int = 6,
) -> dict:
    """
    The footprint of the chosen fields' beams on a surface of the lens.

    Args:
        lens: The prescription.
        surface: Its surface number (from 0, as in the editor); the number
            of surfaces stands for the image.
        configuration: Zoom position. Clear apertures are those of the whole
            lens, sized for every position.
        fields: Entries of the field table (default: all).
        wavelengths: Wavelengths traced (m; default: the reference one).
        rings: Rings of rays across the pupil, 4 x rings rays on each.

    Returns a dict (metres) with ``surface_name``, the ``clear_aperture``
    (None without one), ``max_radius``, the farthest from the vertex that any
    arriving ray lands, and one entry of ``beams`` per field and wavelength:
    ray positions ``x`` and ``y`` (None where a ray does not get that far)
    with their ``status``, the ``outline`` of the arriving beam (its pupil's
    edge; None where it is cut), the ``chief`` ray, the shares of the pupil's
    area that arrive and that reach the image, and the rays ``lost`` by
    surface (null: cannot be aimed; the number of surfaces: the image).
    """
    n_rows = len(lens.surfaces)
    if not 0 <= surface <= n_rows:
        raise ValueError(
            f"There is no surface {surface}: the lens has surfaces 0 to "
            f"{n_rows - 1}, and {n_rows} is the image"
        )
    whole = ld.resolve(lens)
    automatic = [bool(s.semi_diameter_auto) for s in whole.surfaces]
    one = ld.configured(whole, configuration)
    for s in one.surfaces:
        s.semi_diameter_auto = False  # keep the apertures of every position
    one = ld.resolve(one)
    at_image = surface == n_rows
    system, labels = _modelled(one, one.stop_index if at_image else surface)
    tracing, table = resolve_fields(system)
    if fields is None:
        chosen = table
    else:
        for i in fields:
            if not 0 <= i < len(table):
                raise ValueError(f"Field {i} does not exist ({len(table)} fields)")
        chosen = [table[i] for i in fields]
    waves = list(wavelengths) if wavelengths else [system.analysis_settings.wavelength]

    beams: list[dict[str, Any]] = []
    clear: Optional[dict] = None
    for wl in waves:
        seq = rt.build_sequence(tracing, wl)
        fo = rt.first_order(tracing, seq=seq)
        rows = {s.label: i for i, s in enumerate(seq.surfaces)}
        row_of = {rows[label]: i for i, label in labels.items() if label in rows}
        for j in reversed(range(len(seq.surfaces))):
            # the stop can be a surface of its own, before the row it is on
            row_of.setdefault(j, row_of.get(j + 1, n_rows))
        k = len(seq.surfaces) if at_image else rows[labels[surface]]
        if not at_image:
            clear = _clear_aperture(seq.surfaces[k], automatic[surface])
            if clear and clear["half_x"] == _NOWHERE:
                clear = None
        for f in chosen:
            beams.append(_beam(seq, fo, f, k, rings, row_of, n_rows))

    radii = [b["max_radius"] for b in beams if b["max_radius"] is not None]
    label = "" if at_image else lens.surfaces[surface].label
    return {
        "surface": surface,
        "surface_name": (
            "Image"
            if at_image
            else f"Surface {surface}" + (f" ({label})" * bool(label))
        ),
        "configuration": configuration,
        "clear_aperture": clear,
        "max_radius": max(radii) if radii else None,
        "beams": beams,
    }


def _beam(seq, fo, f, k: int, rings: int, row_of: dict, n_rows: int) -> dict:
    """One field's beam at sequence surface ``k`` at the sequence's wavelength."""
    px, py, area = pupil_samples(rings, f.vignetting)
    cx, cy, ax, ay = vignetted_pupil(f.vignetting)
    t = np.arange(_RIM) * 2 * np.pi / _RIM
    n = len(px)
    p0, d0, aimed = rt.aim_rays(
        seq,
        fo,
        f.hx,
        f.hy,
        np.concatenate([px, cx + ax * np.sin(t)]),
        np.concatenate([py, cy + ay * np.cos(t)]),
    )
    aimed = np.asarray(aimed, dtype=bool)
    bundle, stopped, by_aperture, lost = _fates(seq, p0, d0, aimed)
    m = len(seq.surfaces)
    if k == m:
        lands = aimed & bundle.valid
        local = (bundle.image - seq.image_origin) @ seq.image_rotation
    else:
        here = rt.trace_bundle(_up_to(seq, k), p0, d0, clip=False)
        lands = aimed & here.valid
        local = _hits(seq.surfaces[k], here.points[:, k + 1])
    # it gets to the surface unless something stops it on the way: an
    # aperture before it, or a failure to reach it
    arrives = np.where(by_aperture, stopped >= k, stopped > k) | ~lost
    arrives &= lands

    def status(i: int) -> str:
        if not lost[i]:
            return "passed"
        kind = "blocked" if by_aperture[i] else "failed"
        if by_aperture[i] and stopped[i] == k:
            return "blocked_here"
        return f"{kind}_{'after' if arrives[i] else 'before'}"

    def point(i: int) -> Optional[list[float]]:
        return [float(local[i, 0]), float(local[i, 1])] if lands[i] else None

    counts: dict[tuple, int] = {}
    for i in range(1, n):
        if lost[i]:
            j = int(stopped[i])
            place = None if j < 0 else n_rows if j == m else row_of[j]
            key = (place, "aperture" if by_aperture[i] else "fails")
            counts[key] = counts.get(key, 0) + 1
    places = [point(i) for i in range(1, n)]
    r = np.hypot(local[:, 0], local[:, 1])
    seen = arrives.copy()
    seen[0] = False  # the chief ray adds nothing to the beam's size
    return {
        "field": f.index,
        "wavelength": seq.wavelength,
        "rays": n - 1,
        "x": [None if p is None else p[0] for p in places],
        "y": [None if p is None else p[1] for p in places],
        "status": [status(i) for i in range(1, n)],
        "outline": (
            [point(i) if arrives[i] else None for i in range(n, n + _RIM)]
            if arrives[n:].any()
            else []
        ),
        "chief": point(0),
        "chief_status": status(0),
        "max_radius": float(r[seen].max()) if seen.any() else None,
        "pupil_fraction": ax * ay,
        "arrived_fraction": math.fsum(area[1:][arrives[1:n]]),
        "passed_fraction": math.fsum(area[1:][~lost[1:n]]),
        "lost": [
            {"surface": place, "reason": reason, "rays": count}
            for (place, reason), count in sorted(
                counts.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0])
            )
        ],
    }
