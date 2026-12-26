"""
The value of a target on one state of a lens.

A :class:`~optics.lens_data.Target` (an operand of the merit or a
constraint) names a property and where it is measured. :class:`LensState`
is one configuration of a lens with everything traced for it, so targets
that need the same rays or wavefront share them. The optimizer, the merit
and constraint reports and the scripting API all evaluate targets here::

    LensState(lens).value(Operand(kind="mtf_tangential", frequency=50))

or :func:`target_value` for a single one. ``value`` is the only place that
knows the kinds; a new one is a branch there and an entry in
``lens_data.ConstraintKind``.

Only the aperture stop limits the beam, as while optimizing, unless the
state is given another system (``to_system(lens)`` clips at the clear
apertures, as the analyses do).

Rays that fail
--------------
A target is a number or a ValueError that says what failed, never a stand-in
value. (A target in Python whose code the user has not approved, or that does
not return, raises :class:`~optics.python_targets.TargetNotRun`, which says
nothing about the lens and stops whatever is asking.) The optimizer refuses a step to a lens on which a target has no value,
and a starting lens on which one has none.

- A ray target has no value when its ray misses a surface up to the one
  asked about or is totally reflected there. Clear apertures never stop it,
  and what happens to it after that surface does not matter.
- The MTF and the Zernike terms are those of the pupil that passes, as in
  the analyses: a ray that fails is an opaque point of the pupil. They have no
  value when no ray passes, and Zernike terms when the rays that do cannot
  determine a fit.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Sequence

import numpy as np

from . import raytrace as rt
from .fields import ResolvedField, field_mtf, resolve_fields
from .lens_data import (
    MTF_PROPERTIES,
    RAY_PROPERTIES,
    SHAPED_TYPES,
    LensData,
    Target,
    _build_rows,
    _unclipped,
    configured,
    resolve,
    surface_shape,
)
from .merit import property_value, zernike_coefficients
from .models import OpticalSystem
from .python_targets import evaluate as evaluate_python


def _surface_sag(surface, h: float) -> float:
    """Sag at height h along y of a surface with a shape (m)."""
    if surface.surface_type not in SHAPED_TYPES:
        raise ValueError(
            f"Edge thickness needs surfaces with a shape, not {surface.surface_type}"
        )
    sag = float(surface_shape(surface).sag(np.array(0.0), np.array(h)))
    if not math.isfinite(sag):
        raise ValueError("The semi-diameter exceeds the conic's extent")
    return sag


def edge_thickness(lens: LensData, i: int) -> float:
    """Thickness after surface i at the smaller of the two semi-diameters,
    measured along the direction of travel (the lens must be resolved)."""
    s1, s2 = lens.surfaces[i], lens.surfaces[i + 1]
    return _edge_thickness(lens, i, s1.semi_diameter, s2.semi_diameter)


def _edge_thickness(
    lens: LensData, i: int, semi1: Optional[float], semi2: Optional[float]
) -> float:
    if semi1 is None or semi2 is None:
        raise ValueError(
            "Edge thickness needs both semi-diameters (resolve the lens first)"
        )
    s1, s2 = lens.surfaces[i], lens.surfaces[i + 1]
    h = min(semi1, semi2)
    sign = 1.0 if s1.thickness >= 0 else -1.0
    return sign * (s1.thickness - _surface_sag(s1, h) + _surface_sag(s2, h))


def _angle(d: np.ndarray, normal: np.ndarray) -> float:
    """Angle (rad, 0 to pi/2) between a direction and a surface normal."""
    return math.atan2(
        float(np.linalg.norm(np.cross(d, normal))), abs(float(d @ normal))
    )


class LensState:
    """
    One configuration of a lens, on which targets are evaluated.

    ``lens`` has a single configuration (:func:`optics.lens_data.configured`
    gives one); its solves and pickups are applied here. ``system`` replaces
    the traced system, by default the one the optimizer traces.
    ``apertures`` are the semi-diameters at which edge thicknesses are
    measured, by default the lens's own; a zoom lens's cover every
    configuration. ``targets`` are those about to be evaluated: MTFs of one
    field at several frequencies then cost little more than one.
    ``configuration`` is the number that Python targets are told.

    A lens to which rows were added (the coordinate breaks by which
    tolerancing tilts and decenters surfaces) can keep the numbers its
    surfaces had: ``numbered`` is the lens without those rows, by whose
    surfaces targets, Python code, messages and ``apertures`` count, and
    ``rows`` says where each of them is in ``lens``. Thicknesses, materials
    and the like are then those of ``numbered``; rays go through ``lens``.
    """

    def __init__(
        self,
        lens: LensData,
        system: Optional[OpticalSystem] = None,
        apertures: Optional[Sequence[Optional[float]]] = None,
        targets: Sequence[Target] = (),
        configuration: int = 0,
        numbered: Optional[LensData] = None,
        rows: Optional[Sequence[int]] = None,
    ):
        self._lens = lens
        self._numbered, self._rows = numbered, rows
        self._model = _unclipped(lens)
        self.system = system or _build_rows(*self._model, placeholder=True)[0]
        self._apertures = apertures
        self._targets = targets
        self.configuration = configuration
        self._mtf_values: dict[tuple, tuple[float, float]] = {}
        self._zernikes: dict[tuple, np.ndarray] = {}
        self._sequences: dict[Optional[int], tuple] = {}

    @property
    def lens(self) -> LensData:
        """The lens with solves and pickups applied, its surfaces numbered as
        targets number them."""
        return self._model[0] if self._numbered is None else self._numbered

    @property
    def apertures(self) -> Sequence[Optional[float]]:
        """Each surface's semi-diameter, automatic ones measured."""
        if self._apertures is None:
            lens = self._lens if self._numbered is None else self._numbered
            self._apertures = [s.semi_diameter for s in resolve(lens).surfaces]
        return self._apertures

    @property
    def fields(self) -> list[ResolvedField]:
        """The entries of the field table."""
        return resolve_fields(self.system)[1]

    @property
    def num_fields(self) -> int:
        """The number of entries of the field table."""
        return len(self.fields)

    @functools.cached_property
    def first_order(self) -> rt.FirstOrder:
        """First-order properties at the reference wavelength."""
        return rt.first_order(self.system)

    def value(self, target: Target) -> float:
        """The value of a target, in SI units (waves for wavefronts). Raises
        ValueError where it has none."""
        kind, lens = target.kind, self.lens
        if kind in ("efl", "bfl", "working_f_number", "magnification"):
            return getattr(self.first_order, kind)
        if kind == "total_track":
            return abs(sum(s.thickness for s in lens.surfaces))
        if kind == "center_thickness":
            assert target.surface is not None
            return abs(lens.surfaces[target.surface].thickness)
        if kind == "edge_thickness":
            assert target.surface is not None
            i = target.surface
            return _edge_thickness(lens, i, *self.apertures[i : i + 2])
        if kind in RAY_PROPERTIES:
            return self._ray(target)
        if kind in MTF_PROPERTIES:
            return self._mtf(target)
        if kind == "zernike":
            assert target.term is not None
            return self._zernike(target)[target.term - 1]
        if kind == "python":
            for python_target in lens.python_targets:
                if python_target.name == target.function:
                    return evaluate_python(python_target, self)
            raise ValueError(f'The lens has no Python target "{target.function}"')
        return property_value(kind, self.system, target.field)

    # -- where a target is measured ------------------------------------------

    def _wavelength(self, index: Optional[int]) -> float:
        """A wavelength of the lens; the reference wavelength for None."""
        if index is None:
            return self.system.analysis_settings.wavelength
        if index >= len(self.system.wavelengths):
            raise ValueError(
                f"Wavelength {index} does not exist (the lens has "
                f"{len(self.system.wavelengths)})"
            )
        return self.system.wavelengths[index]

    @staticmethod
    def _field(fields: list[ResolvedField], index: Optional[int]) -> ResolvedField:
        k = len(fields) - 1 if index is None else index
        if k >= len(fields):
            raise ValueError(
                f"Field {k} does not exist (the field table has {len(fields)})"
            )
        return fields[k]

    # -- one real ray --------------------------------------------------------

    @functools.cached_property
    def _ray_model(self) -> tuple:
        """(system, fields, labels): the lens with every surface but the
        coordinate breaks a surface of the trace, dummies too."""
        system, _, rows = _build_rows(*self._model, placeholder=True, keep_dummies=True)
        return *resolve_fields(system), rows

    def _ray(self, target: Target) -> float:
        system, fields, rows = self._ray_model
        f = self._field(fields, target.field)
        if target.wavelength not in self._sequences:
            seq = rt.build_sequence(system, self._wavelength(target.wavelength))
            self._sequences[target.wavelength] = (seq, rt.first_order(system, seq=seq))
        seq, fo = self._sequences[target.wavelength]
        px, py = np.array([target.pupil_x or 0.0]), np.array([target.pupil_y or 0.0])
        p0, d0, aimed = rt.aim_rays(seq, fo, f.hx, f.hy, px, py)
        if not aimed[0]:
            raise ValueError(
                f"No ray of field {f.index} reaches the point "
                f"({px[0]:g}, {py[0]:g}) of the stop"
            )

        def through(k: int) -> rt.RayBundle:
            """The ray up to and including surface k of the sequence."""
            if k < len(seq.surfaces):
                b = rt.trace_bundle(rt.sequence_through(seq, k), p0, d0, clip=False)
            else:
                b = rt.trace_bundle(seq, p0, d0, clip=False)
            if not b.valid[0]:
                raise ValueError(self._where_it_fails(seq, p0, d0, k))
            return b

        if target.surface is None:
            k = len(seq.surfaces)
            origin, rotation = seq.image_origin, seq.image_rotation
        else:
            labels = [s.label for s in seq.surfaces]
            row = target.surface if self._rows is None else self._rows[target.surface]
            k = labels.index(rows[row])
            origin, rotation = seq.surfaces[k].origin, seq.surfaces[k].rotation
        bundle = through(k)
        point, after = rt._to_local(
            origin, rotation, bundle.points[:, k + 1], bundle.directions
        )
        kind = target.kind
        if kind.startswith("ray_dir_"):
            return float(after[0, "xyz".index(kind[-1])])
        if kind in ("ray_x", "ray_y", "ray_z"):
            return float(point[0, "xyz".index(kind[-1])])
        normal = np.array([0.0, 0.0, 1.0])
        if k < len(seq.surfaces) and seq.surfaces[k].kind in ("refract", "reflect"):
            normal = rt._normals(seq.surfaces[k].shape, point)[0]
        if kind == "ray_refraction":
            return _angle(after[0], normal)
        before = through(k - 1).directions if k else d0
        return _angle((before @ rotation)[0], normal)

    def _where_it_fails(self, seq, p0, d0, last: int) -> str:
        """A message naming the first surface up to ``last`` the ray fails at."""
        for k in range(min(last, len(seq.surfaces) - 1) + 1):
            part = rt.sequence_through(seq, k)
            if not rt.trace_bundle(part, p0, d0, clip=False).valid[0]:
                rows = self._ray_model[2]
                label = seq.surfaces[k].label
                row = next((i for i, name in rows.items() if name == label), None)
                if row is not None and self._rows is not None:
                    row = list(self._rows).index(row)
                where = "the stop" if row is None else f"surface {row}"
                return f"The ray misses {where} or is totally reflected there"
        return "The ray does not reach the image surface"

    # -- wavefronts ----------------------------------------------------------

    def mtf_pupil(self, target: Target) -> tuple:
        """(system, tracing system, field) of an MTF: the system with the
        wavelengths it is taken over, and the field resolved for it."""
        system = self.system
        if target.wavelength is not None:
            one = [self._wavelength(target.wavelength)]
            system = system.model_copy(
                update={"wavelengths": one, "wavelength_weights": None}
            )
        tracing, fields = resolve_fields(system)
        return system, tracing, self._field(fields, target.field)

    def _mtf(self, target: Target) -> float:
        """The MTF as :func:`optics.fields.field_mtf` gives it, with the
        other frequencies wanted at this field and wavelength."""

        def key(t) -> tuple:
            return t.field, t.wavelength, t.frequency

        if key(target) not in self._mtf_values:
            system, _, resolved = self.mtf_pupil(target)
            field = resolved.index
            wanted = {
                key(t)
                for t in (*self._targets, target)
                if t.kind in MTF_PROPERTIES and key(t)[:2] == key(target)[:2]
            }
            keys = sorted(wanted, key=lambda k: k[2])
            with np.errstate(invalid="ignore"):  # by FFT, no ray gives 0 / 0
                r = field_mtf(system, field, [k[2] for k in keys])
            if not np.all(np.isfinite([r["tangential"], r["sagittal"]])):
                raise ValueError(f"No rays of field {field} pass the lens")
            self._mtf_values.update(zip(keys, zip(r["tangential"], r["sagittal"])))
        tangential, sagittal = self._mtf_values[key(target)]
        if target.kind == "mtf_tangential":
            return tangential
        if target.kind == "mtf_sagittal":
            return sagittal
        return (tangential + sagittal) / 2.0

    def _zernike(self, target: Target) -> np.ndarray:
        key = (target.field, target.wavelength)
        if key not in self._zernikes:
            tracing, fields = resolve_fields(self.system)
            self._zernikes[key] = zernike_coefficients(
                tracing,
                self._field(fields, target.field),
                self._wavelength(target.wavelength),
            )
        return self._zernikes[key]


def target_value(target: Target, lens: LensData, configuration: int = 0) -> float:
    """The value of one target on one configuration of a lens, as the merit
    sees it (only the stop limits the beam)."""
    if lens.num_configurations > 1:
        apertures = [s.semi_diameter for s in resolve(lens).surfaces]
        one = configured(lens, configuration)
        state = LensState(one, apertures=apertures, configuration=configuration)
        return state.value(target)
    return LensState(lens).value(target)
