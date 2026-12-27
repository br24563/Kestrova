"""
Surface-by-surface lens prescription (the Code V / Zemax lens data model).

A :class:`LensData` is an ordered list of :class:`LensSurface` rows. Each row
holds the surface's shape, the material after it and the *thickness to the
next surface*, so changing one thickness moves everything after it, as in
Code V. On top of the plain values a row can carry

- **variables**: parameters the optimizer may change;
- **solves**: parameters computed from paraxial rays every time the lens is
  resolved (Code V's height and angle solves);
- **pickups**: parameters copied from another surface as
  ``scale * source + offset``.

:func:`resolve` applies pickups and solves and fills unset clear apertures;
:func:`to_system` turns the resolved lens into the component-based
:class:`~optics.models.OpticalSystem` every analysis in the engine uses, and
:func:`from_system` goes the other way. Conversion both ways keeps the
optics identical (same surfaces, media, apertures and stop).

Conventions
-----------
- Lengths in meters, angles in radians; radius 0 means flat.
- ``material`` is the medium after the surface (None = air); ``"MIRROR"``
  reflects and keeps the medium. After a mirror light travels toward -z
  and thicknesses are negative, as in Zemax and Code V.
- Solve slopes are measured in the direction of travel (they keep their
  meaning after a mirror). An F-number solve sets the marginal-ray slope to
  -1/(2N) after the surface.
- Automatic semi-diameters (``semi_diameter=None``) are the largest real-ray
  height at the surface over the pupil edge at the axial, +field and -field
  points for every wavelength, so they never vignette those beams.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    TypeAdapter,
    field_validator,
    model_serializer,
    model_validator,
)

from . import raytrace as rt
from .base import SurfacePlacement
from .coating_spec import CoatingSpec
from .field_angles import ANGLE_TYPES, check_full_field, scaled
from .advanced_surfaces import (
    AsphericSurface,
    CoordinateBreak,
    DiffractiveOpticalElement,
    OddAsphericSurface,
    QAsphericSurface,
    ToricSurface,
    XYPolynomialSurface,
    ZernikeSurface,
)
from .placement import surface_frame
from .models import (
    WIDE_FIELD,
    AnalysisSettings,
    ApertureStop,
    FieldPoint,
    FieldType,
    ImagePlane,
    Mirror,
    Object,
    OpticalComponent,
    OpticalSystem,
    SphericalSurface,
    ThickLens,
    ThinLens,
)

#: Object distance used for an object at infinity (beyond the engine's
#: INFINITE_OBJECT_DISTANCE, so it is traced as collimated).
FAR_OBJECT = 1.0e6
#: Aperture given to surfaces without a clear aperture while solving: it
#: never limits the beam. Infinite, so that the ray trace can tell it from a
#: real aperture and size the start of the rays from the beam instead.
_PLACEHOLDER_SEMI = math.inf

SurfaceType = Literal[
    "standard",
    "even_asphere",
    "odd_asphere",
    "q_asphere",
    "toroid",
    "zernike",
    "xy_polynomial",
    "diffractive",
    "paraxial",
    "coordinate_break",
    "component",
]
SolveKind = Literal[
    "marginal_height", "chief_height", "marginal_angle", "chief_angle", "f_number"
]

THICKNESS_SOLVES = ("marginal_height", "chief_height")
RADIUS_SOLVES = ("marginal_angle", "chief_angle", "f_number")
_ASPHERE_ORDERS = tuple(range(4, 22, 2))  # A4 .. A20
_ASPHERE_PARAMS = tuple(f"asphere_{k}" for k in _ASPHERE_ORDERS)
_ODD_ORDERS = tuple(range(3, 21, 2))  # A3 .. A19 of an odd asphere
#: Forbes Q terms q_0 .. q_12, standard (Noll) Zernike terms z_1 .. z_37,
#: XY polynomial terms x<i>y<j> with 1 <= i + j <= 10 and diffractive phase
#: terms phase_2 .. phase_20 (r^2 .. r^20).
_Q_PARAMS = tuple(f"q_{m}" for m in range(13))
_ZERNIKE_PARAMS = tuple(f"z_{j}" for j in range(1, 38))
XY_MAX_ORDER = 10
_XY_PARAMS = tuple(
    f"x{i}y{n - i}" for n in range(1, XY_MAX_ORDER + 1) for i in range(n, -1, -1)
)
_PHASE_ORDERS = tuple(range(2, 22, 2))
_PHASE_PARAMS = tuple(f"phase_{k}" for k in _PHASE_ORDERS)
#: Surface types whose shape is a base conic plus extra terms (they share
#: radius, conic and the clear-aperture fields of a standard surface).
SHAPED_TYPES = (
    "standard",
    "even_asphere",
    "odd_asphere",
    "q_asphere",
    "toroid",
    "zernike",
    "xy_polynomial",
    "diffractive",
)
_CB_PARAMS = ("decenter_x", "decenter_y", "decenter_z", "tilt_x", "tilt_y", "tilt_z")

#: Parameters each surface type has (all numeric).
#: Model-glass parameters (only for a surface whose material is a model
#: glass, "MODEL:<nd>:<vd>").
GLASS_PARAMS = ("glass_nd", "glass_vd")

PARAMETERS: dict[str, tuple[str, ...]] = {
    "standard": ("radius", "thickness", "conic", "semi_diameter") + GLASS_PARAMS,
    "even_asphere": ("radius", "thickness", "conic", "semi_diameter")
    + _ASPHERE_PARAMS
    + GLASS_PARAMS,
    "odd_asphere": ("radius", "thickness", "conic", "semi_diameter")
    + tuple(f"asphere_{k}" for k in sorted(_ASPHERE_ORDERS + _ODD_ORDERS))
    + GLASS_PARAMS,
    "q_asphere": ("radius", "thickness", "conic", "semi_diameter")
    + _Q_PARAMS
    + GLASS_PARAMS,
    "toroid": ("radius", "radius_x", "thickness", "conic", "semi_diameter")
    + GLASS_PARAMS,
    "zernike": ("radius", "thickness", "conic", "semi_diameter")
    + _ZERNIKE_PARAMS
    + GLASS_PARAMS,
    "xy_polynomial": ("radius", "thickness", "conic", "semi_diameter")
    + _XY_PARAMS
    + GLASS_PARAMS,
    "diffractive": ("radius", "thickness", "conic", "semi_diameter")
    + _PHASE_PARAMS
    + GLASS_PARAMS,
    "paraxial": ("focal_length", "thickness", "semi_diameter"),
    "coordinate_break": ("thickness",) + _CB_PARAMS,
    "component": ("thickness",),
}
# every surface can be tilted and decentered, as a coordinate break is
PARAMETERS = {
    kind: names if kind == "coordinate_break" else names + _CB_PARAMS
    for kind, names in PARAMETERS.items()
}


class Solve(BaseModel):
    """A parameter computed from a paraxial ray.

    marginal_height / chief_height (on ``thickness``): the ray reaches
        height ``target`` (m) at the next surface; marginal_height with
        target 0 on the last surface is the paraxial image solve.
    marginal_angle / chief_angle (on ``radius``): the ray leaves the surface
        with slope ``target`` (in the direction of travel).
    f_number (on ``radius``): the marginal ray leaves with slope -1/(2N),
        N = ``target``, giving working F-number N in image space.
    """

    kind: SolveKind
    target: float = 0.0


class Pickup(BaseModel):
    """parameter = scale * (surface ``source``'s ``parameter``) + offset."""

    source: int = Field(..., ge=0, description="0-based index of the source surface")
    parameter: Optional[str] = Field(
        default=None, description="Source parameter (default: the same one)"
    )
    scale: float = 1.0
    offset: float = 0.0


class LensSurface(BaseModel):
    """One row of the lens data editor."""

    label: str = ""
    element: Optional[str] = Field(
        default=None,
        description="Lens element name; two adjacent rows with the same element form a singlet",
    )
    surface_type: SurfaceType = "standard"
    radius: float = 0.0
    conic: float = 0.0
    aspheric_coefficients: list[float] = Field(
        default_factory=list, description="A4, A6, ..."
    )
    odd_coefficients: list[float] = Field(
        default_factory=list,
        description="Odd asphere terms A3, A5, ... (r^3, r^5, ...); odd_asphere only",
    )
    radius_x: float = Field(
        default=0.0,
        description="Toroid: radius in the x-z plane (0 = flat, a cylinder)",
    )
    norm_radius: Optional[float] = Field(
        default=None,
        description="Normalisation radius of Q, Zernike and XY polynomial terms (m)",
    )
    q_type: Literal["qbfs", "qcon"] = "qbfs"
    q_coefficients: list[float] = Field(
        default_factory=list, description="Forbes Q terms q_0, q_1, ... (m)"
    )
    zernike_coefficients: list[float] = Field(
        default_factory=list,
        description="Standard (Noll) Zernike sag terms Z1, Z2, ... (m)",
    )
    xy_coefficients: dict[str, float] = Field(
        default_factory=dict,
        description='XY polynomial terms by name, "x<i>y<j>": C_ij (m)',
    )
    phase_coefficients: list[float] = Field(
        default_factory=list,
        description="Diffractive phase terms (rad) of r^2, r^4, ... (r in m)",
    )
    diffraction_order: int = 1
    obscuration_semi: Optional[float] = Field(
        default=None, description="Radius of a central circular obscuration (m)"
    )
    aperture_shape: Literal["circular", "rectangular", "elliptical"] = "circular"
    aperture_half_x: Optional[float] = Field(
        default=None, description="Half-width in x of a rectangular/elliptical aperture"
    )
    aperture_half_y: Optional[float] = Field(
        default=None, description="Half-width in y of a rectangular/elliptical aperture"
    )
    coating: Optional[CoatingSpec] = Field(
        default=None, description="Thin-film coating (None = a bare surface)"
    )
    thickness: float = 0.0
    material: Optional[str] = Field(
        default=None, description='Medium after (None = air, "MIRROR" reflects)'
    )
    semi_diameter: Optional[float] = Field(
        default=None, description="Clear semi-aperture (None = automatic)"
    )
    is_stop: bool = False
    focal_length: Optional[float] = Field(
        default=None, description="Paraxial (ideal) lens focal length"
    )
    ideal_lens_glass: str = Field(
        default="N-BK7", description="Glass giving a paraxial lens its dispersion"
    )
    decenter_x: float = Field(
        default=0.0,
        description="Decenter of the surface alone or, on a coordinate break, "
        "of everything after it (m)",
    )
    decenter_y: float = 0.0
    decenter_z: float = 0.0
    tilt_x: float = Field(
        default=0.0,
        description="Tilt of the surface alone or, on a coordinate break, of "
        "everything after it (rad), about x, then y, then z",
    )
    tilt_y: float = 0.0
    tilt_z: float = 0.0
    break_order: str = "decenter_then_tilt"
    axis_after: Literal["return", "bend"] = Field(
        default="return",
        description="How the axis goes on after a surface that is tilted or "
        "decentered: as if it had not been (return), or along its reflection "
        "at the mirror (bend; mirrors only)",
    )
    component: Optional[dict[str, Any]] = Field(
        default=None,
        description="Engine component for surface types without a native row (surface_type 'component')",
    )
    variables: list[str] = Field(default_factory=list)
    solves: dict[str, Solve] = Field(default_factory=dict)
    pickups: dict[str, Pickup] = Field(default_factory=dict)
    semi_diameter_auto: bool = Field(
        default=False, description="Set by resolve when the semi-diameter was computed"
    )
    #: A manufacturing error of the figure (raytrace.FiguredShape), which
    #: optics.tolerancing.apply gives a perturbed lens. A prescription has none.
    _figure: Optional[tuple[float, float, float, float]] = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _as_prescription(self, handler):
        """Nothing that is saved or sent has a place for a figure error:
        better no file than one without it."""
        if self._figure is not None:
            raise ValueError(
                "A surface with a figure error, as tolerancing makes it, "
                "cannot be saved as a prescription"
            )
        return handler(self)

    @model_validator(mode="after")
    def _check(self):
        allowed = PARAMETERS[self.surface_type]
        if self.surface_type == "paraxial" and self.focal_length is None:
            raise ValueError("A paraxial surface needs a focal_length")
        if self.surface_type == "component" and not self.component:
            raise ValueError("A 'component' surface needs its component data")
        if self.surface_type in ("q_asphere", "zernike", "xy_polynomial") and not (
            self.norm_radius and self.norm_radius > 0
        ):
            raise ValueError(
                f"A {self.surface_type} surface needs a positive norm_radius"
            )
        for key in self.xy_coefficients:
            if key not in _XY_PARAMS:
                raise ValueError(
                    f"'{key}' is not an XY polynomial term (x<i>y<j>, "
                    f"1 <= i + j <= {XY_MAX_ORDER})"
                )
        if self.aperture_shape != "circular" and not (
            self.aperture_half_x
            and self.aperture_half_y
            and self.aperture_half_x > 0
            and self.aperture_half_y > 0
        ):
            raise ValueError(
                f"A {self.aperture_shape} aperture needs positive aperture_half_x "
                "and aperture_half_y"
            )
        if self.is_stop and (self.aperture_shape != "circular"):
            raise ValueError("The aperture stop must be circular")
        if self.material is not None and self.material.lower() == "air":
            self.material = None
        if self.axis_after == "bend" and self.material != "MIRROR":
            raise ValueError(
                "Only a mirror can bend the axis: after any other surface it "
                "returns (axis_after 'return') or, with a coordinate break, "
                "stays tilted"
            )
        if self.material is not None:
            from .glass_library import expand

            self.material = expand(self.material)
        for name in self.variables:
            if name not in allowed:
                raise ValueError(
                    f"'{name}' is not a parameter of a {self.surface_type} surface"
                )
        uses_glass = set(self.variables) | set(self.pickups)
        if uses_glass & set(GLASS_PARAMS):
            from .materials import parse_model_glass

            if self.material is None or parse_model_glass(self.material) is None:
                raise ValueError(
                    "Glass nd/Vd can vary only for a model glass material "
                    "('MODEL:<nd>:<vd>')"
                )
        for name, solve in self.solves.items():
            if name == "thickness" and solve.kind not in THICKNESS_SOLVES:
                raise ValueError(f"A thickness solve must be one of {THICKNESS_SOLVES}")
            if name == "radius" and solve.kind not in RADIUS_SOLVES:
                raise ValueError(f"A radius solve must be one of {RADIUS_SOLVES}")
            if name not in ("thickness", "radius") or name not in allowed:
                raise ValueError(f"Solves apply to thickness or radius, not '{name}'")
            if solve.kind == "f_number" and solve.target <= 0:
                raise ValueError("An F-number solve needs a positive F-number")
        for name in self.pickups:
            if name not in allowed:
                raise ValueError(
                    f"'{name}' is not a parameter of a {self.surface_type} surface"
                )
        for name in set(self.variables) & (set(self.solves) | set(self.pickups)):
            raise ValueError(
                f"'{name}' cannot be both a variable and solved or picked up"
            )
        for name in set(self.solves) & set(self.pickups):
            raise ValueError(f"'{name}' cannot be both solved and picked up")
        return self


ConstraintKind = Literal[
    "efl",
    "bfl",
    "working_f_number",
    "magnification",
    "total_track",
    "center_thickness",
    "edge_thickness",
    "distortion",
    "chief_ray_angle",
    "image_height",
    "spot_rms",
    "wavefront_rms",
    "lateral_color",
    "axial_color",
    "seidel_S1",
    "seidel_S2",
    "seidel_S3",
    "seidel_S4",
    "seidel_S5",
    "ray_x",
    "ray_y",
    "ray_z",
    "ray_dir_x",
    "ray_dir_y",
    "ray_dir_z",
    "ray_incidence",
    "ray_refraction",
    "mtf_tangential",
    "mtf_sagittal",
    "mtf_average",
    "zernike",
    "python",
]
#: Constraints that refer to one surface (its thickness to the next).
SURFACE_CONSTRAINTS = ("center_thickness", "edge_thickness")
#: Data of one real ray at one surface (None = the image surface).
RAY_PROPERTIES = (
    "ray_x",
    "ray_y",
    "ray_z",
    "ray_dir_x",
    "ray_dir_y",
    "ray_dir_z",
    "ray_incidence",
    "ray_refraction",
)
#: The MTF at one frequency.
MTF_PROPERTIES = ("mtf_tangential", "mtf_sagittal", "mtf_average")
#: Properties measured at one field (default: the last of the field table).
FIELD_PROPERTIES = (
    "distortion",
    "chief_ray_angle",
    "image_height",
    "spot_rms",
    "wavefront_rms",
    "lateral_color",
    *RAY_PROPERTIES,
    *MTF_PROPERTIES,
    "zernike",
)
#: Zernike terms fitted to a wavefront for the ``zernike`` property.
ZERNIKE_TERMS = 37
#: The settings only some properties take, and which.
_PROPERTY_SETTINGS = {
    "wavelength": (*RAY_PROPERTIES, *MTF_PROPERTIES, "zernike"),
    "pupil_x": RAY_PROPERTIES,
    "pupil_y": RAY_PROPERTIES,
    "frequency": MTF_PROPERTIES,
    "term": ("zernike",),
    "function": ("python",),
}


class PythonTarget(BaseModel):
    """
    A merit target the user wrote in Python, kept with the lens: ``code``
    defines ``target(lens)``, which returns a number (:mod:`optics.python_targets`).
    An operand or a constraint of kind "python" names it.

    The code is text here. Nothing in this model runs it or says that it may
    run: only :func:`optics.python_targets.evaluate` does, once the user has
    approved it on this computer.
    """

    name: str = Field(min_length=1, max_length=60)
    code: str = Field(
        max_length=20_000, description="Python source that defines target(lens)"
    )

    @field_validator("name")
    @classmethod
    def _check_name(cls, name: str) -> str:
        if not name.isprintable() or name != name.strip():
            raise ValueError(
                "The name of a Python target must be printable, without spaces "
                "at its ends"
            )
        return name

    @field_validator("code")
    @classmethod
    def _one_kind_of_line_end(cls, code: str) -> str:
        """Editors change line ends; approval is for the exact text."""
        return code.replace("\r\n", "\n").replace("\r", "\n")


class Target(BaseModel):
    """
    A property of the lens and where it is measured, in SI units
    (:class:`optics.targets.LensState` gives its value).

    efl, bfl, working_f_number, magnification: first-order values.
    total_track: first surface to image (m).
    center_thickness (``surface``): axial thickness after the surface (m).
    edge_thickness (``surface``): thickness after the surface measured at
        the smaller of the two surfaces' semi-diameters (m).
    At one field (``field``, default the last): distortion (fraction, real
    chief-ray height over paraxial, at the paraxial focus), chief_ray_angle
    (rad, in image space), image_height (m, real chief ray), spot_rms (m,
    about the centroid, all wavelengths), wavefront_rms (waves, piston and
    tilt removed, all wavelengths), lateral_color (m, chief-ray height at
    the longest minus the shortest wavelength).
    axial_color: paraxial focus at the longest minus the shortest
    wavelength (m). seidel_S1 .. seidel_S5: Seidel sums (m).

    One real ray (``field``, ``wavelength``, ``pupil_x``, ``pupil_y``) at
    ``surface``, or at the image surface without one, in the surface's own
    coordinates (origin at its vertex): ray_x, ray_y, ray_z (m, where it
    meets the surface), ray_dir_x, ray_dir_y, ray_dir_z (direction cosines
    after it), ray_incidence and ray_refraction (rad, 0 to pi/2, between the
    surface normal and the ray before and after it; at a mirror both are the
    angle of incidence).
    mtf_tangential, mtf_sagittal and mtf_average (the mean of the two): the
    diffraction MTF at ``frequency``, of all wavelengths by their weights or
    of ``wavelength`` alone.
    zernike: coefficient ``term`` (Noll order and normalisation) of the
    wavefront over the stop, in waves of its wavelength.
    python: what the Python target ``function`` of the lens returns, in its
    own unit.
    """

    kind: ConstraintKind
    surface: Optional[int] = Field(
        default=None,
        ge=0,
        description="Surface of a thickness or of a ray (a ray: None = the image)",
    )
    field: Optional[int] = Field(
        default=None,
        ge=0,
        description="Field-table entry of a field property (None = the last)",
    )
    configuration: Optional[int] = Field(
        default=None,
        ge=0,
        description="Configuration it applies to (None = every configuration)",
    )
    wavelength: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Entry of the lens's wavelengths, for a ray, an MTF or a Zernike "
            "term (None = the reference wavelength; for an MTF all of them, "
            "weighted)"
        ),
    )
    pupil_x: Optional[float] = Field(
        default=None,
        description=(
            "Where a ray crosses the aperture stop, as a fraction of its "
            "radius (None = 0: at the centre in x and y, the chief ray)"
        ),
    )
    pupil_y: Optional[float] = None
    frequency: Optional[float] = Field(
        default=None, gt=0, description="Spatial frequency of an MTF (cycles/mm)"
    )
    term: Optional[int] = Field(
        default=None,
        ge=1,
        le=ZERNIKE_TERMS,
        description="Noll index of a Zernike term",
    )
    function: Optional[str] = Field(
        default=None, description="Name of one of the lens's Python targets"
    )

    @model_validator(mode="after")
    def _check_settings(self):
        kind = self.kind
        if kind in SURFACE_CONSTRAINTS and self.surface is None:
            raise ValueError(f"{kind} needs a surface")
        if self.surface is not None and kind not in (
            *SURFACE_CONSTRAINTS,
            *RAY_PROPERTIES,
        ):
            raise ValueError(f"{kind} does not take a surface")
        for name, kinds in _PROPERTY_SETTINGS.items():
            if getattr(self, name) is not None and kind not in kinds:
                raise ValueError(f"{kind} does not take a {name}")
        if kind in MTF_PROPERTIES and self.frequency is None:
            raise ValueError(f"{kind} needs a frequency (cycles/mm)")
        if kind == "zernike" and self.term is None:
            raise ValueError("zernike needs a term (its Noll index)")
        if kind == "python" and self.function is None:
            raise ValueError("python needs a function (the Python target's name)")
        if math.hypot(self.pupil_x or 0.0, self.pupil_y or 0.0) > 1 + 1e-9:
            raise ValueError(f"{kind}: the pupil point lies outside the stop")
        return self


class Constraint(Target):
    """
    A property held during optimization: equal to ``target``, or within
    ``minimum`` / ``maximum`` (see :class:`Target` for the properties and
    units).
    """

    target: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    @model_validator(mode="after")
    def _check(self):
        if self.target is None and self.minimum is None and self.maximum is None:
            raise ValueError("A constraint needs a target, a minimum or a maximum")
        if self.target is not None and (
            self.minimum is not None or self.maximum is not None
        ):
            raise ValueError("Give a target or limits, not both")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("The minimum exceeds the maximum")
        return self


#: The ways to give a lens's aperture, each a field of :class:`LensData`. At
#: most one is set; with none, the stop's semi-diameter is the aperture.
APERTURE_KINDS = (
    "entrance_pupil_diameter",
    "image_f_number",
    "working_f_number",
    "image_na",
    "object_na",
)

#: System parameters a zoom row can vary.
SYSTEM_ZOOM_PARAMS = (
    "object_distance",
    "object_height",
    "field_angle",
    *APERTURE_KINDS,
)


class ZoomRow(BaseModel):
    """
    One row of the configuration (zoom) table: a parameter and its value in
    each configuration. ``surface`` None means a system parameter
    (``SYSTEM_ZOOM_PARAMS``; an object distance of None is at infinity).
    ``variable`` lets the optimizer vary each configuration's value
    independently (Code V's zoomed variables).
    """

    surface: Optional[int] = Field(default=None, ge=0)
    parameter: str
    values: list[Optional[float]]
    variable: bool = False


class Operand(Target):
    """
    A weighted target in the merit function (Code V's user-defined
    constraints in the error function): adds weight * (value - target) to
    the residuals, in the property's own unit (see :class:`Target` for the
    properties and units).
    """

    target: float = 0.0
    weight: float = Field(default=1.0, ge=0.0)

    @model_validator(mode="after")
    def _check(self):
        if self.field is not None and self.kind not in FIELD_PROPERTIES:
            raise ValueError(f"Operand {self.kind} does not take a field")
        return self


def check_surface(t: Target, surfaces: list[LensSurface]) -> None:
    """Raise ValueError if the target's surface is not one of ``surfaces``
    or has no such property."""
    if t.surface is None:
        return
    if t.surface >= len(surfaces) - (1 if t.kind == "edge_thickness" else 0):
        raise ValueError(
            f"{t.kind}: surface {t.surface} "
            + ("does not exist" if t.kind in RAY_PROPERTIES else "has no next surface")
        )
    if (
        t.kind in RAY_PROPERTIES
        and surfaces[t.surface].surface_type == "coordinate_break"
    ):
        raise ValueError(
            f"{t.kind}: surface {t.surface} is a coordinate break, "
            "which rays do not meet"
        )


class Desensitize(BaseModel):
    """
    A desensitizing term in the merit (in the spirit of Code V's SAB): for
    each tolerance, ``weight`` times the square root of the predicted
    increase of the compensated mean-square wavefront (waves^2) at its
    limits (:func:`optics.tolerancing.sensitivity_residuals`). Its squares
    add up to the predicted degradation, so the optimizer trades nominal
    performance for a design that is easier to build.
    """

    weight: float = Field(default=1.0, ge=0.0)
    tolerances: list[dict[str, Any]] = Field(
        default_factory=list,
        description="optics.tolerancing.Tolerance entries (empty = the default set)",
    )
    rings: int = Field(default=4, ge=2, le=12)


class MeritSpec(BaseModel):
    """
    The merit function the optimizer minimises (Code V's default error
    function plus user operands).

    kind "transverse": transverse ray errors at the image (m) over a
    Gaussian pupil sampling of ``rings`` rings, at every field and
    wavelength with their weights, measured from the chief ray or from the
    centroid of each field's spot. kind "wavefront": the wavefront error in
    waves with piston and tilt removed over the same sampling.
    """

    kind: Literal["transverse", "wavefront"] = "transverse"
    rings: int = Field(default=3, ge=1, le=12)
    reference: Literal["chief", "centroid"] = "chief"
    image_weight: float = Field(
        default=1.0, ge=0.0, description="Weight of the image term (0 = operands only)"
    )
    operands: list[Operand] = Field(default_factory=list)
    desensitize: Optional[Desensitize] = None

    @model_validator(mode="after")
    def _check(self):
        if self.desensitize is not None and self.kind != "wavefront":
            raise ValueError(
                "Desensitizing needs the wavefront merit (both terms are in waves)"
            )
        return self


class LensData(BaseModel):
    """A sequential lens prescription."""

    name: str = ""
    surfaces: list[LensSurface]
    object_distance: Optional[float] = Field(
        default=None,
        description="Object to first surface (m); None = object at infinity",
    )
    object_height: float = Field(
        default=0.0, description="Object height (m) for a finite object"
    )
    field_angle: float = Field(
        default=0.0,
        description="Field half-angle (rad, below 180 degrees) for an object at infinity",
    )
    entrance_pupil_diameter: Optional[float] = Field(
        default=None,
        description="Aperture as an entrance pupil diameter (m); otherwise the stop's semi-diameter",
    )
    image_f_number: Optional[float] = Field(
        default=None,
        description="Aperture as focal length / entrance pupil diameter, whatever the object distance",
    )
    working_f_number: Optional[float] = Field(
        default=None,
        description="Aperture as the paraxial working F-number, 1 / (2 n' tan U') at the actual conjugates",
    )
    image_na: Optional[float] = Field(
        default=None,
        description="Aperture as the image-space numerical aperture n' sin U' (U' paraxial)",
    )
    object_na: Optional[float] = Field(
        default=None,
        description="Aperture as the object-space numerical aperture n sin U (U paraxial; finite object only)",
    )
    wavelengths: list[float] = Field(default_factory=lambda: [550e-9])
    wavelength_weights: Optional[list[float]] = Field(
        default=None, description="Weight of each wavelength (None = equal)"
    )
    fields: Optional[list[FieldPoint]] = Field(
        default=None, description="Field table (None = 0, 0.7, 1 of the full field)"
    )
    field_type: Optional[FieldType] = Field(
        default=None,
        description="object_height, angle (x and y as direction tangents), polar_angle "
        "(hypot(x, y) off axis, towards (x, y)) or paraxial_image_height (None = by "
        "object distance)",
    )
    first_surface_position: float = 0.0
    analysis_settings: AnalysisSettings = Field(default_factory=AnalysisSettings)
    constraints: list[Constraint] = Field(
        default_factory=list, description="Held exactly during optimization"
    )
    configuration_names: list[str] = Field(
        default_factory=list,
        description="Names of the configurations (empty = one configuration)",
    )
    zoom: list[ZoomRow] = Field(
        default_factory=list,
        description="Parameters that differ between configurations",
    )
    configuration_weights: Optional[list[float]] = Field(
        default=None,
        description="Weight of each configuration in the merit (None = equal)",
    )
    merit: MeritSpec = Field(
        default_factory=MeritSpec, description="What the optimizer minimises"
    )
    python_targets: list[PythonTarget] = Field(
        default_factory=list,
        description="Targets in Python, run only once approved on this computer",
    )

    @model_validator(mode="after")
    def _check(self):
        if not self.surfaces:
            raise ValueError("A lens needs at least one surface")
        self._check_zoom()
        for c in self.constraints:
            if c.surface is not None and c.surface >= len(self.surfaces) - (
                1 if c.kind == "edge_thickness" else 0
            ):
                raise ValueError(
                    f"Constraint {c.kind}: surface {c.surface} has no next surface"
                )
        stops = [i for i, s in enumerate(self.surfaces) if s.is_stop]
        if len(stops) != 1:
            raise ValueError("Exactly one surface must be the aperture stop")
        n = len(self.surfaces)
        for i, s in enumerate(self.surfaces):
            for name, p in s.pickups.items():
                if p.source >= n:
                    raise ValueError(
                        f"Surface {i}: pickup source {p.source} does not exist"
                    )
                src = self.surfaces[p.source]
                if (p.parameter or name) not in PARAMETERS[src.surface_type]:
                    raise ValueError(
                        f"Surface {i}: surface {p.source} has no '{p.parameter or name}'"
                    )
                if p.source == i and (p.parameter or name) == name:
                    raise ValueError(f"Surface {i}: '{name}' picks itself up")
        aperture = aperture_of(self)
        if aperture is not None and not 0 < aperture[1] < math.inf:
            raise ValueError(f"The {APERTURE_NAMES[aperture[0]]} must be positive")
        return self

    @property
    def stop_index(self) -> int:
        return next(i for i, s in enumerate(self.surfaces) if s.is_stop)

    @property
    def num_configurations(self) -> int:
        return max(1, len(self.configuration_names))

    def _check_zoom(self) -> None:
        n = self.num_configurations
        if self.zoom and n < 2:
            raise ValueError("A zoom table needs at least two configurations")
        if self.configuration_weights is not None:
            if len(self.configuration_weights) != n:
                raise ValueError("Give one weight per configuration")
            if any(w < 0 for w in self.configuration_weights) or not any(
                self.configuration_weights
            ):
                raise ValueError("Configuration weights must be >= 0, not all 0")
        names = [t.name for t in self.python_targets]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f'Two Python targets are named "{name}"')
        held: list[Constraint | Operand] = [*self.constraints, *self.merit.operands]
        for c in held:
            if c.configuration is not None and c.configuration >= n:
                raise ValueError(
                    f"{c.kind}: configuration {c.configuration} does not exist"
                )
            check_surface(c, self.surfaces)
            if c.kind == "python" and c.function not in names:
                raise ValueError(f'The lens has no Python target "{c.function}"')
        seen = set()
        for row in self.zoom:
            key = (row.surface, row.parameter)
            if key in seen:
                raise ValueError(f"Zoom row {key} appears twice")
            seen.add(key)
            if len(row.values) != n:
                raise ValueError(
                    f"Zoom row {row.parameter}: give one value per configuration ({n})"
                )
            if row.surface is None:
                if row.parameter not in SYSTEM_ZOOM_PARAMS:
                    raise ValueError(
                        f"'{row.parameter}' is not a system parameter that can "
                        f"zoom ({', '.join(SYSTEM_ZOOM_PARAMS)})"
                    )
                if row.variable:
                    raise ValueError("System parameters cannot be zoom variables")
                if row.parameter != "object_distance" and any(
                    v is None for v in row.values
                ):
                    raise ValueError(f"Zoom row {row.parameter}: a value is missing")
                continue
            if row.surface >= len(self.surfaces):
                raise ValueError(f"Zoom row: surface {row.surface} does not exist")
            surf = self.surfaces[row.surface]
            if row.parameter not in PARAMETERS[surf.surface_type]:
                raise ValueError(
                    f"Zoom row: '{row.parameter}' is not a parameter of surface "
                    f"{row.surface}"
                )
            if any(v is None for v in row.values):
                raise ValueError(f"Zoom row {row.parameter}: a value is missing")
            if (
                row.parameter in surf.variables
                or row.parameter in surf.solves
                or row.parameter in surf.pickups
            ):
                raise ValueError(
                    f"Surface {row.surface}: '{row.parameter}' is zoomed, so it "
                    "cannot also be a variable, solve or pickup (flag the zoom "
                    "row as variable instead)"
                )
        if self.merit.desensitize is not None and self.merit.desensitize.tolerances:
            from .tolerancing import Tolerance

            for t in self.merit.desensitize.tolerances:
                tol = Tolerance.model_validate(t)
                last = tol.last_surface if tol.last_surface is not None else tol.surface
                if last >= len(self.surfaces):
                    raise ValueError(f"Tolerance {tol.label}: no such surface")
        # the surface table always shows configuration 1
        for row in self.zoom:
            _apply_zoom_value(self, row, 0)


# =============================================================================
# Parameters
# =============================================================================


APERTURE_NAMES = {
    "entrance_pupil_diameter": "entrance pupil diameter",
    "image_f_number": "image F-number",
    "working_f_number": "working F-number",
    "image_na": "image-space NA",
    "object_na": "object-space NA",
}


def aperture_of(lens: "LensData") -> Optional[tuple[str, float]]:
    """(kind, value) of the lens's aperture, the kind one of
    ``APERTURE_KINDS``; None when the stop's semi-diameter sets it."""
    given = [
        (kind, float(value))
        for kind in APERTURE_KINDS
        if (value := getattr(lens, kind)) is not None
    ]
    if len(given) > 1:
        raise ValueError(
            "Give the aperture one way only, not as "
            + " and ".join(APERTURE_NAMES[kind] for kind, _ in given)
        )
    return given[0] if given else None


def set_aperture(lens: "LensData", kind: Optional[str], value: Optional[float]) -> None:
    """Give the lens (in place) this aperture in place of any other; a kind
    of None leaves the stop's semi-diameter to set it."""
    if kind is not None and kind not in APERTURE_KINDS:
        raise ValueError(
            f"'{kind}' is not an aperture kind ({', '.join(APERTURE_KINDS)})"
        )
    for name in APERTURE_KINDS:
        setattr(lens, name, value if name == kind else None)


def _apply_zoom_value(lens: "LensData", row: ZoomRow, k: int) -> None:
    """Set a zoom row's configuration-k value on the lens (in place)."""
    v = row.values[k]
    if row.surface is not None:
        assert v is not None
        _set(lens.surfaces[row.surface], row.parameter, v)
        return
    name = row.parameter
    if name == "object_distance":
        lens.object_distance = v
    elif name in APERTURE_KINDS:
        setattr(lens, name, v)
    elif name in ("field_angle", "object_height"):
        assert v is not None
        old = getattr(lens, name)
        setattr(lens, name, v)
        # an explicit field table keeps its shape, scaled to the new field
        kinds = ANGLE_TYPES if name == "field_angle" else ("object_height",)
        if lens.fields and lens.field_type and lens.field_type in kinds and old:
            if name == "field_angle":
                lens.fields, lens.field_type = scaled(
                    lens.fields, lens.field_type, old, v
                )
            else:
                r = v / old
                lens.fields = [
                    f.model_copy(update={"x": f.x * r, "y": f.y * r})
                    for f in lens.fields
                ]


def configured(lens: "LensData", k: int) -> "LensData":
    """The single-configuration lens of configuration ``k`` (zoom values
    applied, the zoom table removed)."""
    n = lens.num_configurations
    if not 0 <= k < n:
        raise ValueError(f"Configuration {k} does not exist (the lens has {n})")
    out = lens.model_copy(deep=True)
    for row in lens.zoom:
        _apply_zoom_value(out, row, k)
    out.zoom = []
    out.configuration_names = []
    out.configuration_weights = None
    out.constraints = [
        c.model_copy(update={"configuration": None})
        for c in lens.constraints
        if c.configuration is None or c.configuration == k
    ]
    out.merit = lens.merit.model_copy(
        update={
            "operands": [
                o.model_copy(update={"configuration": None})
                for o in lens.merit.operands
                if o.configuration is None or o.configuration == k
            ]
        }
    )
    if lens.configuration_names:
        out.name = f"{lens.name} [{lens.configuration_names[k]}]".strip()
    return out


def configuration_system(lens: "LensData", k: int) -> OpticalSystem:
    """The engine model of configuration ``k``, with the clear apertures of
    the whole multi-configuration lens (resolved first)."""
    resolved = resolve(lens)
    one = configured(resolved, k)
    for s in one.surfaces:
        s.semi_diameter_auto = (
            False  # keep the apertures that cover every configuration
        )
    return to_system(one)


def get_parameter(surface: LensSurface, name: str) -> float:
    """Value of a numeric surface parameter (unset aspheric terms are 0)."""
    if name not in PARAMETERS[surface.surface_type]:
        raise ValueError(
            f"'{name}' is not a parameter of a {surface.surface_type} surface"
        )
    if name.startswith("asphere_"):
        coeffs, k = _coefficient_slot(surface, name)
        return coeffs[k] if k < len(coeffs) else 0.0
    slot = _term_slot(name)
    if slot is not None:
        field_name, k = slot
        if field_name == "xy_coefficients":
            return float(surface.xy_coefficients.get(name, 0.0))
        coeffs = getattr(surface, field_name)
        return coeffs[k] if k < len(coeffs) else 0.0
    if name in GLASS_PARAMS:
        from .materials import parse_model_glass

        model = parse_model_glass(surface.material or "")
        if model is None:
            raise ValueError(f"Surface '{surface.label}' does not have a model glass")
        return model[0] if name == "glass_nd" else model[1]
    value = getattr(surface, name)
    if value is None:
        raise ValueError(f"'{name}' is not set on surface '{surface.label}'")
    return float(value)


def _term_slot(name: str) -> Optional[tuple[str, int]]:
    """(field, index) holding a Q, Zernike, XY or phase term parameter, or
    None for any other parameter."""
    if name in _Q_PARAMS:
        return "q_coefficients", int(name[2:])
    if name in _ZERNIKE_PARAMS:
        return "zernike_coefficients", int(name[2:]) - 1
    if name in _PHASE_PARAMS:
        return "phase_coefficients", _PHASE_ORDERS.index(int(name[6:]))
    if name in _XY_PARAMS:
        return "xy_coefficients", 0
    return None


def _coefficient_slot(surface: LensSurface, name: str) -> tuple[list[float], int]:
    """The coefficient list an ``asphere_<order>`` parameter lives in and its
    index there (even orders in aspheric_coefficients, odd in odd_coefficients)."""
    order = int(name.split("_")[1])
    if order % 2:
        return surface.odd_coefficients, _ODD_ORDERS.index(order)
    return surface.aspheric_coefficients, _ASPHERE_ORDERS.index(order)


def _set(surface: LensSurface, name: str, value: float) -> None:
    if name.startswith("asphere_"):
        current, k = _coefficient_slot(surface, name)
        coeffs = list(current)
        coeffs += [0.0] * (k + 1 - len(coeffs))
        coeffs[k] = float(value)
        if int(name.split("_")[1]) % 2:
            surface.odd_coefficients = coeffs
        else:
            surface.aspheric_coefficients = coeffs
    elif _term_slot(name) is not None:
        field_name, k = _term_slot(name)  # type: ignore[misc]
        if field_name == "xy_coefficients":
            terms = dict(surface.xy_coefficients)
            terms[name] = float(value)
            surface.xy_coefficients = terms
        else:
            coeffs = list(getattr(surface, field_name))
            coeffs += [0.0] * (k + 1 - len(coeffs))
            coeffs[k] = float(value)
            setattr(surface, field_name, coeffs)
    elif name in GLASS_PARAMS:
        from .materials import model_glass_name, parse_model_glass

        model = parse_model_glass(surface.material or "")
        if model is None:
            raise ValueError(f"Surface '{surface.label}' does not have a model glass")
        nd, vd = model
        if name == "glass_nd":
            nd = float(value)
        else:
            vd = float(value)
        surface.material = model_glass_name(nd, vd)
    else:
        setattr(surface, name, float(value))
    if name == "semi_diameter":
        surface.semi_diameter_auto = False


def set_parameter(lens: LensData, index: int, name: str, value: float) -> LensData:
    """Copy of the lens with one surface parameter changed."""
    out = lens.model_copy(deep=True)
    surface = out.surfaces[index]
    if name not in PARAMETERS[surface.surface_type]:
        raise ValueError(
            f"'{name}' is not a parameter of a {surface.surface_type} surface"
        )
    _set(surface, name, value)
    return out


def variables(lens: LensData) -> list[tuple[int, str]]:
    """(surface index, parameter) of every variable, in surface order."""
    return [(i, name) for i, s in enumerate(lens.surfaces) for name in s.variables]


# =============================================================================
# Conversion to the engine's component model
# =============================================================================


def _unique(base: str, used: set) -> str:
    base = base or "S"
    name, k = base, 2
    while name in used:
        name, k = f"{base}_{k}", k + 1
    used.add(name)
    return name


def _object(lens: LensData) -> Object:
    """The object of the engine model."""
    if lens.object_distance is not None:
        distance, height, full = lens.object_distance, lens.object_height, None
    else:
        distance, angle = FAR_OBJECT, check_full_field(lens.field_angle)
        full = angle if abs(angle) >= WIDE_FIELD else None
        height = FAR_OBJECT * (angle if full else math.tan(angle))
    return Object(
        position=lens.first_surface_position - distance, height=height, field_angle=full
    )


def placement_of(s: LensSurface) -> Optional[SurfacePlacement]:
    """The tilts and decenters a surface has by itself (None without any,
    and for a coordinate break, whose are those of the axis)."""
    given = {name: getattr(s, name) for name in _CB_PARAMS}
    if s.surface_type == "coordinate_break" or not any(given.values()):
        return None
    return SurfacePlacement(**given, order=s.break_order, bend=s.axis_after == "bend")


def axial_shift(s: LensSurface) -> float:
    """How far a surface moves everything after it along the axis, beside its
    thickness: a mirror that bends the axis takes its z decenter along."""
    p = placement_of(s)
    return p.decenter_z if p is not None and p.bend else 0.0


def vertex_positions(lens: LensData) -> list[float]:
    """Where the axis reaches each surface, before the surface's own decenter,
    and the image: the running sum of the thicknesses."""
    zs = [lens.first_surface_position]
    for s in lens.surfaces:
        zs.append(zs[-1] + axial_shift(s) + s.thickness)
    return zs


_NEW_SHAPES = ("q_asphere", "toroid", "zernike", "xy_polynomial", "diffractive")


def _has_aperture_extras(s: LensSurface) -> bool:
    """Whether the surface carries properties a component holds per surface
    (obscuration, shaped aperture, coating, figure error)."""
    return (
        bool(s.obscuration_semi)
        or s.aperture_shape != "circular"
        or s.coating is not None
        or s._figure is not None
    )


def _aperture_fields(s: LensSurface) -> dict:
    return {
        "obscuration_diameter": 2 * s.obscuration_semi if s.obscuration_semi else None,
        "aperture_shape": s.aperture_shape,
        "aperture_half_x": s.aperture_half_x,
        "aperture_half_y": s.aperture_half_y,
        "coating": s.coating.model_dump() if s.coating is not None else None,
    }


def xy_terms(s: LensSurface) -> list[tuple[int, int, float]]:
    """The XY polynomial terms of a surface as (i, j, C_ij)."""
    out = []
    for key, a in s.xy_coefficients.items():
        i, j = key[1:].split("y")
        out.append((int(i), int(j), float(a)))
    return out


def _shaped_component(s: LensSurface, cid: str, z: float, aperture: float):
    """The engine component of a Q, toroid, Zernike, XY or diffractive row."""
    material = s.material or "air"
    common: dict[str, Any] = dict(
        id=cid, position=z, aperture_diameter=aperture, material=material
    )
    if s.surface_type == "q_asphere":
        assert s.norm_radius is not None
        return QAsphericSurface(
            **common,
            radius=s.radius,
            conic=s.conic,
            q_type="Qcon" if s.q_type == "qcon" else "Qbfs",
            coefficients=list(s.q_coefficients),
            norm_radius=s.norm_radius,
        )
    if s.surface_type == "toroid":
        return ToricSurface(
            **common,
            radius_tangential=s.radius,
            radius_sagittal=s.radius_x,
            conic=s.conic,
        )
    if s.surface_type == "zernike":
        assert s.norm_radius is not None
        return ZernikeSurface(
            **common,
            radius=s.radius,
            conic=s.conic,
            zernike_coeffs=list(s.zernike_coefficients),
            norm_radius=s.norm_radius,
        )
    if s.surface_type == "xy_polynomial":
        assert s.norm_radius is not None
        return XYPolynomialSurface(
            **common,
            radius=s.radius,
            conic=s.conic,
            terms=xy_terms(s),
            norm_radius=s.norm_radius,
        )
    return DiffractiveOpticalElement(
        **common,
        radius=s.radius,
        conic=s.conic,
        phase_coeffs=list(s.phase_coefficients),
        diffraction_order=s.diffraction_order,
    )


_SHAPE_FIELDS = (
    "type",
    "radius",
    "conic",
    "aspheric_coeffs",
    "odd_coeffs",
    "q_type",
    "coefficients",
    "norm_radius",
    "radius_tangential",
    "radius_sagittal",
    "zernike_coeffs",
    "terms",
)


def _shaped_mirror(s: LensSurface, cid: str, z: float, semi: float, shape) -> Mirror:
    """A mirror, with the sag of ``shape`` (a surface component) if given."""
    return Mirror(
        id=cid,
        position=z,
        width=2 * semi,
        radius=s.radius,
        conic=s.conic,
        aperture_diameter=2 * semi,
        surface_shape=(
            None if shape is None else shape.model_dump(include=set(_SHAPE_FIELDS))
        ),
    )


def surface_shape(s: LensSurface) -> rt.Shape:
    """The traced shape (local sag) of a surface row with a shape."""
    shape = _designed_shape(s)
    return shape if s._figure is None else rt.FiguredShape(shape, s._figure)


def _designed_shape(s: LensSurface) -> rt.Shape:
    """:func:`surface_shape` without a figure error."""
    if s.surface_type not in SHAPED_TYPES:
        raise ValueError(f"A {s.surface_type} surface has no sag")
    if s.surface_type in _NEW_SHAPES:
        comp = _shaped_component(s, "s", 0.0, 1.0)
    elif s.surface_type == "odd_asphere":
        comp = OddAsphericSurface(
            id="s",
            position=0.0,
            radius=s.radius,
            conic=s.conic,
            aspheric_coeffs=list(s.aspheric_coefficients),
            odd_coeffs=[0.0] + list(s.odd_coefficients),
        )
    else:
        comp = AsphericSurface(
            id="s",
            position=0.0,
            radius=s.radius,
            conic=s.conic,
            aspheric_coeffs=(
                list(s.aspheric_coefficients)
                if s.surface_type == "even_asphere"
                else []
            ),
        )
    return rt._shape_for(comp)


def _stop_plane_offset(s: LensSurface, semi: float, back: bool) -> float:
    """
    Axial offset from the vertex of the flat aperture that stands in for a
    stop on a curved surface: the sag of the surface's rim, where the edge
    of the stop is, for a surface that curves away from its element. The
    marginal rays are then those the stop on the surface passes, and the
    plane lies wholly in front of a front surface (behind a back one).
    """
    if s.surface_type not in SHAPED_TYPES or semi <= 0:
        return 0.0
    try:
        shape = _designed_shape(s)  # the stop does not follow a figure error
        sags = [
            float(shape.sag(np.array(0.0), np.array(semi))),
            float(shape.sag(np.array(semi), np.array(0.0))),
        ]
    except (ValueError, ZeroDivisionError):
        return 0.0
    sags = [z for z in sags if math.isfinite(z)]
    if not sags:
        return 0.0
    return max(0.0, *sags) if back else min(0.0, *sags)


def _build(
    lens: LensData, stop_semi: float, placeholder: bool
) -> tuple[OpticalSystem, dict[int, str]]:
    """
    The component model of a lens, and for each lens surface the label of
    the engine sequence surface it becomes (absent for surfaces that are not
    sequence surfaces: dummies and coordinate breaks). A stop on a powered
    surface that needs an aperture of its own is labelled by that aperture.

    ``placeholder`` gives surfaces without a semi-diameter an aperture that
    never limits the beam (used while solving and while measuring apertures).
    """
    system, labels, _ = _build_rows(lens, stop_semi, placeholder)
    return system, labels


def _build_rows(
    lens: LensData, stop_semi: float, placeholder: bool, keep_dummies: bool = False
) -> tuple[OpticalSystem, dict[int, str], dict[int, str]]:
    """
    As :func:`_build`, with a second set of labels in which a stop on a
    powered surface is that surface and not its aperture. ``keep_dummies``
    makes dummy surfaces sequence surfaces too (they bend no ray), so that
    every row but a coordinate break has a label.
    """
    surfaces = lens.surfaces
    n = len(surfaces)
    *zs, image_z = vertex_positions(lens)
    stop = lens.stop_index

    def semi_of(i: int) -> Optional[float]:
        if i == stop:
            return stop_semi
        s = surfaces[i].semi_diameter
        if s is None and placeholder:
            return _PLACEHOLDER_SEMI
        return s

    def required_semi(i: int) -> float:
        s = semi_of(i)
        if s is None:
            raise ValueError(
                f"Surface {i} ('{surfaces[i].label}') has no semi-diameter; resolve the lens first"
            )
        return s

    comps: list = []
    labels: dict[int, str] = {}
    owner: dict[int, int] = {}  # lens surface -> index in comps of its component
    used: set = set()
    medium: Optional[str] = None
    direction = 1
    i = 0
    while i < n:
        s = surfaces[i]
        cid_base = s.label.split(".")[0] if s.label else f"S{i + 1}"
        if s.surface_type == "coordinate_break":
            comps.append(
                CoordinateBreak(
                    id=_unique(cid_base, used),
                    position=zs[i],
                    decenter_x=s.decenter_x,
                    decenter_y=s.decenter_y,
                    decenter_z=s.decenter_z,
                    tilt_x=s.tilt_x,
                    tilt_y=s.tilt_y,
                    tilt_z=s.tilt_z,
                    order=s.break_order,
                )
            )
            i += 1
            continue
        if s.surface_type == "component":
            data = dict(s.component or {})
            data["position"] = zs[i]
            data["id"] = _unique(str(data.get("id") or cid_base), used)
            comp = TypeAdapter(OpticalComponent).validate_python(data)
            if isinstance(comp, (ThickLens, Mirror, ThinLens, ApertureStop)):
                raise ValueError(
                    f"Surface {i}: use a native surface row for a {comp.type}"
                )
            owner[i] = len(comps)
            comps.append(comp)
            labels[i] = comp.id
            material = getattr(comp, "material", None)
            if material is not None:
                medium = None if str(material).lower() == "air" else material
            i += 1
            continue
        if s.surface_type == "paraxial":
            assert s.focal_length is not None
            cid = _unique(s.element or cid_base, used)
            owner[i] = len(comps)
            comps.append(
                ThinLens(
                    id=cid,
                    position=zs[i],
                    focal_length=s.focal_length,
                    aperture_diameter=2 * required_semi(i),
                    material=s.ideal_lens_glass,
                )
            )
            labels[i] = cid
            i += 1
            continue
        if s.surface_type in _NEW_SHAPES:
            if s.material == "MIRROR":
                if s.surface_type == "diffractive":
                    raise ValueError(
                        f"Surface {i}: diffractive mirrors are not supported yet"
                    )
                cid = _unique(cid_base, used)
                owner[i] = len(comps)
                semi = required_semi(i)
                comps.append(
                    _shaped_mirror(
                        s, cid, zs[i], semi, _shaped_component(s, cid, zs[i], 2 * semi)
                    )
                )
                labels[i] = f"{cid}.mirror"
                direction = -direction
                i += 1
                continue
            cid = _unique(cid_base, used)
            owner[i] = len(comps)
            comps.append(_shaped_component(s, cid, zs[i], 2 * required_semi(i)))
            labels[i] = cid
            medium = s.material
            i += 1
            continue
        # standard / even_asphere / odd_asphere
        odd = s.surface_type == "odd_asphere" and any(s.odd_coefficients)
        aspheric = odd or (
            s.surface_type in ("even_asphere", "odd_asphere")
            and any(s.aspheric_coefficients)
        )
        if s.material == "MIRROR":
            cid = _unique(cid_base, used)
            semi = required_semi(i)
            owner[i] = len(comps)
            shape = None
            if aspheric:
                shape = (
                    OddAsphericSurface(
                        id=cid,
                        position=zs[i],
                        radius=s.radius,
                        conic=s.conic,
                        aspheric_coeffs=list(s.aspheric_coefficients),
                        odd_coeffs=[0.0] + list(s.odd_coefficients),
                    )
                    if odd
                    else AsphericSurface(
                        id=cid,
                        position=zs[i],
                        radius=s.radius,
                        conic=s.conic,
                        aspheric_coeffs=list(s.aspheric_coefficients),
                    )
                )
            comps.append(_shaped_mirror(s, cid, zs[i], semi, shape))
            labels[i] = f"{cid}.mirror"
            direction = -direction
            i += 1
            continue
        nxt = surfaces[i + 1] if i + 1 < n else None
        pair = (
            nxt is not None
            and s.element is not None
            and nxt.element == s.element
            and s.surface_type == "standard"
            and nxt.surface_type == "standard"
            and s.conic == 0
            and nxt.conic == 0
            and s.material is not None
            and s.material != "MIRROR"
            and nxt.material == medium
            and s.thickness * direction > 0
            and not _has_aperture_extras(s)
            and not _has_aperture_extras(nxt)
            and placement_of(s) is None
            and placement_of(nxt) is None
        )
        if pair:
            assert nxt is not None
            sa, sb = semi_of(i), semi_of(i + 1)
            user_a = (
                surfaces[i].semi_diameter is not None
                and not surfaces[i].semi_diameter_auto
            )
            user_b = nxt.semi_diameter is not None and not nxt.semi_diameter_auto
            if (
                sa is not None
                and sb is not None
                and user_a
                and user_b
                and i != stop
                and i + 1 != stop
                and abs(sa - sb) > 1e-15
            ):
                pair = False  # two different clear apertures: keep separate surfaces
        if pair:
            assert nxt is not None
            cid = _unique(s.element or cid_base, used)
            # one aperture for both surfaces: the stop's, if either is the stop
            semi = (
                stop_semi
                if stop in (i, i + 1)
                else max(required_semi(i), required_semi(i + 1))
            )
            owner[i] = owner[i + 1] = len(comps)
            comps.append(
                ThickLens(
                    id=cid,
                    position=zs[i],
                    radius1=s.radius,
                    radius2=nxt.radius,
                    thickness=abs(s.thickness),
                    aperture_diameter=2 * semi,
                    material=str(s.material),  # a pair always has glass
                )
            )
            labels[i], labels[i + 1] = f"{cid}.front", f"{cid}.back"
            i += 2
            continue
        dummy = s.radius == 0 and s.conic == 0 and not aspheric and s.material == medium
        if dummy and i != stop and (keep_dummies or _has_aperture_extras(s)):
            # a flat baffle: keep a surface to carry the aperture
            dummy = False
        if dummy:
            if i == stop:
                cid = _unique(cid_base, used)
                owner[i] = len(comps)
                comps.append(
                    ApertureStop(id=cid, position=zs[i], diameter=2 * stop_semi)
                )
                labels[i] = cid
            i += 1
            continue
        cid = _unique(cid_base, used)
        semi_s = semi_of(i)
        owner[i] = len(comps)
        if odd:
            comps.append(
                OddAsphericSurface(
                    id=cid,
                    position=zs[i],
                    radius=s.radius,
                    conic=s.conic,
                    aspheric_coeffs=list(s.aspheric_coefficients),
                    odd_coeffs=[0.0] + list(s.odd_coefficients),  # no r^1 term
                    aperture_diameter=2 * required_semi(i),
                    material=s.material or "air",
                )
            )
        elif s.conic != 0 or aspheric:
            comps.append(
                AsphericSurface(
                    id=cid,
                    position=zs[i],
                    radius=s.radius,
                    conic=s.conic,
                    aspheric_coeffs=list(s.aspheric_coefficients),
                    aperture_diameter=2 * required_semi(i),
                    material=s.material or "air",
                )
            )
        else:
            comps.append(
                SphericalSurface(
                    id=cid,
                    position=zs[i],
                    radius=s.radius,
                    thickness=abs(s.thickness),
                    material=s.material or "air",
                    aperture_diameter=2 * semi_s if semi_s is not None else None,
                )
            )
        labels[i] = cid
        medium = s.material
        i += 1

    for i, k in owner.items():
        if _has_aperture_extras(surfaces[i]):
            comps[k] = comps[k].model_copy(update=_aperture_fields(surfaces[i]))
            comps[k]._figure = surfaces[i]._figure
        placed = placement_of(surfaces[i])
        if placed is not None:
            figure = comps[k]._figure
            comps[k] = comps[k].model_copy(update={"placement": placed})
            comps[k]._figure = figure

    obj = _object(lens)

    def assemble(components):
        return OpticalSystem(
            components=components,
            wavelengths=list(lens.wavelengths),
            object=obj,
            fields=lens.fields,
            field_type=lens.field_type,
            wavelength_weights=lens.wavelength_weights,
            image_plane=ImagePlane(position=image_z),
            analysis_settings=lens.analysis_settings,
        )

    system = assemble(comps)
    rows = dict(labels)
    if stop in labels and not isinstance(comps[owner[stop]], ApertureStop):
        # A stop on a powered surface: add an aperture at the surface only if
        # the engine would otherwise pick a different limiting aperture.
        seq = rt.build_sequence(system)
        if seq.surfaces[seq.stop_index].label != labels[stop]:
            k = owner[stop]
            back_of_pair = labels[stop].endswith(".back")
            offset = _stop_plane_offset(surfaces[stop], stop_semi, back_of_pair)
            placed = placement_of(surfaces[stop])
            if placed is not None:  # the aperture moves with its surface
                placed = placed.model_copy(update={"bend": False, "pivot": offset})
            ap = ApertureStop(
                id=_unique(f"{labels[stop].split('.')[0]}_stop", used),
                position=zs[stop] + offset,
                diameter=2 * stop_semi,
                placement=placed,
            )
            comps.insert(k + 1 if back_of_pair else k, ap)
            labels[stop] = ap.id
            system = assemble(comps)
    elif stop not in labels:
        raise ValueError("The stop surface does not form an aperture in the system")
    return system, labels, rows


# =============================================================================
# Resolution: pickups, solves, automatic apertures
# =============================================================================


def _stop_semi(lens: LensData) -> float:
    aperture = aperture_of(lens)
    if aperture is None:
        stop = lens.surfaces[lens.stop_index]
        if stop.semi_diameter is None or stop.semi_diameter <= 0:
            raise ValueError(
                "Give the stop a semi-diameter or the lens an entrance pupil "
                "diameter, F-number or NA"
            )
        return stop.semi_diameter
    kind, value = aperture
    # Every aperture scales linearly with the stop (paraxial optics): trace
    # the lens with a stop of 1 and scale it.
    system, _ = _build(lens, 1.0, placeholder=True)
    fo = rt.first_order(system)
    if kind in ("entrance_pupil_diameter", "image_f_number"):
        ep = fo.entrance_pupil_semi_diameter
        if not (math.isfinite(ep) and ep > 0):
            raise ValueError(
                "The entrance pupil is not finite; specify the stop semi-diameter instead"
            )
        if kind == "entrance_pupil_diameter":
            return 0.5 * value / ep
        if not math.isfinite(fo.efl):
            raise ValueError("An afocal lens has no F-number; give another aperture")
        return 0.5 * (abs(fo.efl) / value) / ep
    if kind == "object_na":
        if fo.object_infinite:
            raise ValueError(
                "An object at infinity has no object-space NA; give another aperture"
            )
        n, nu = abs(fo.marginal.nu_before[0] / fo.marginal.u_before[0]), fo.na_object
    else:
        if not math.isfinite(fo.image_z):
            raise ValueError(
                f"The image is at infinity, so it has no {APERTURE_NAMES[kind]}; "
                "give another aperture"
            )
        n, nu = fo.n_image, fo.na_image
    if kind == "working_f_number":
        return 1.0 / (2.0 * value) / nu
    if value >= n:
        raise ValueError(
            f"The {APERTURE_NAMES[kind]} {value:g} must be below the index "
            f"there ({n:.6g})"
        )
    # the paraxial slope of a ray at the angle U is tan U
    return n * math.tan(math.asin(value / n)) / nu


def with_pupil_diameter(lens: LensData) -> LensData:
    """The lens with an aperture given as an F-number or NA written as the
    entrance pupil diameter it amounts to now, in every configuration. Its
    stop size where the entrance pupil is at infinity. Used where the lens
    then changes but its stop does not follow (tolerances, temperature), and
    for files that cannot hold the aperture as given."""
    aperture = aperture_of(lens)
    if aperture is None or aperture[0] == "entrance_pupil_diameter":
        return lens
    n = lens.num_configurations
    stops, pupils = [], []
    for k in range(n):
        one = resolve(configured(lens, k) if n > 1 else lens, fill_apertures=False)
        semi = _stop_semi(one)
        system, _ = _build(one, 1.0, placeholder=True)
        stops.append(semi)
        pupils.append(2 * semi * rt.first_order(system).entrance_pupil_semi_diameter)
    out = lens.model_copy(deep=True)
    set_aperture(out, None, None)
    out.zoom = [
        r
        for r in out.zoom
        if r.surface is not None or r.parameter not in APERTURE_KINDS
    ]
    surface: Optional[int] = None
    if all(math.isfinite(d) for d in pupils):
        parameter, values = "entrance_pupil_diameter", pupils
        out.entrance_pupil_diameter = pupils[0]
    else:
        surface, parameter, values = out.stop_index, "semi_diameter", stops
        out.surfaces[surface].semi_diameter = stops[0]
        out.surfaces[surface].semi_diameter_auto = False
    if any(abs(v - values[0]) > 1e-12 * abs(values[0]) for v in values):
        out.zoom.append(
            ZoomRow(surface=surface, parameter=parameter, values=list(values))
        )
    return out


def _seq_index(seq, labels: dict, i: int) -> Optional[int]:
    lab = labels.get(i)
    if lab is None:
        return None
    for k, s in enumerate(seq.surfaces):
        if s.label == lab:
            return k
    return None


def _solve(lens: LensData, i: int, param: str, solve: Solve) -> float:
    aperture = aperture_of(lens)
    if (
        aperture is not None
        and aperture[0] != "entrance_pupil_diameter"
        and (
            solve.kind.startswith("chief")
            or (solve.kind == "marginal_height" and solve.target == 0)
        )
    ):
        # The solve does not depend on the aperture, which may not exist
        # until it is applied (a lens with no power yet has no F-number).
        stop_semi = 1.0
    else:
        stop_semi = _stop_semi(lens)
    system, labels = _build(lens, stop_semi, placeholder=True)
    seq = rt.build_sequence(system)
    fo = rt.first_order(system, seq=seq)
    ray = fo.chief if solve.kind.startswith("chief") else fo.marginal
    if param == "thickness":
        start = vertex_positions(lens)[i] + axial_shift(lens.surfaces[i])
        k = None
        for j in range(i, -1, -1):
            k = _seq_index(seq, labels, j)
            if k is not None:
                break
        if k is None:  # before the first sequence surface: object-space ray
            u = ray.u_before[0]
            y = ray.y[0] + (start - seq.surfaces[0].z) * u
        else:
            u = ray.u_after[k]
            y = ray.y[k] + (start - seq.surfaces[k].z) * u
        if abs(u) < 1e-15:
            raise ValueError(
                f"Surface {i}: the {solve.kind.split('_')[0]} ray is parallel to the axis, "
                "so no thickness reaches the target height"
            )
        return float((solve.target - y) / u)
    # radius: set the slope after the surface
    k = _seq_index(seq, labels, i)
    if k is None or seq.surfaces[k].kind not in ("refract", "reflect"):
        raise ValueError(
            f"Surface {i}: a radius solve needs a refracting or reflecting surface"
        )
    nb, na = rt.signed_indices(seq)[k]
    slope = -1.0 / (2.0 * solve.target) if solve.kind == "f_number" else solve.target
    y = ray.y[k]
    if abs(y) < 1e-15:
        raise ValueError(
            f"Surface {i}: the {solve.kind.split('_')[0]} ray height is zero there"
        )
    if na == nb:
        raise ValueError(f"Surface {i}: no index change, so the radius has no power")
    c = (ray.nu_before[k] - abs(na) * slope) / (y * (na - nb))
    return 0.0 if c == 0 else float(1.0 / c)


def _apply_pickups(lens: LensData) -> None:
    for s in lens.surfaces:
        for name, p in s.pickups.items():
            src = lens.surfaces[p.source]
            _set(s, name, p.scale * get_parameter(src, p.parameter or name) + p.offset)


def _snapshot(lens: LensData) -> list:
    out: list = []
    for s in lens.surfaces:
        for name in PARAMETERS[s.surface_type]:
            try:
                out.append(get_parameter(s, name))
            except ValueError:
                out.append(None)
    return out


def _fill_semi_diameters(lens: LensData, stop_semi: float) -> None:
    """Automatic semi-diameters from real rays (paraxial heights as fallback)."""
    stop = lens.stop_index
    lens.surfaces[stop].semi_diameter = stop_semi
    lens.surfaces[stop].semi_diameter_auto = aperture_of(lens) is not None
    todo = [
        i
        for i, s in enumerate(lens.surfaces)
        if s.semi_diameter is None and s.surface_type != "coordinate_break"
    ]
    if not todo:
        return
    system, labels = _build(lens, stop_semi, placeholder=True)
    heights: dict[int, float] = {}
    incomplete = False  # some edge ray failed: real heights may be too small
    th = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
    ring_x = np.concatenate([[0.0], np.cos(th)])
    ring_y = np.concatenate([[0.0], np.sin(th)])
    from .fields import resolve_fields
    from .pupil import vignetted_pupil

    tracing, field_list = resolve_fields(system)
    points: list[tuple[float, float, Optional[tuple]]]
    if system.fields is None:  # also cover the -y full field
        points = [
            (0.0, ff, None)
            for ff in ([0.0, 1.0, -1.0] if system.object.height else [0.0])
        ]
    else:
        points = [(f.hx, f.hy, f.vignetting) for f in field_list]
    try:
        for wl in lens.wavelengths:
            seq = rt.build_sequence(tracing, wl)
            fo = rt.first_order(tracing, seq=seq)
            for hx, hy, vig in points:
                cx, cy, ax, ay = vignetted_pupil(vig)
                px, py = cx + ax * ring_x, cy + ay * ring_y
                b, _, _ = rt.trace_field_rays(
                    tracing, hx, hy, px, py, wavelength=wl, seq=seq, fo=fo, clip=False
                )
                incomplete |= not bool(b.valid.all())
                for i in todo:
                    k = _seq_index(seq, labels, i)
                    if k is None:
                        continue
                    pts = b.points[b.valid, k + 1]
                    if len(pts) == 0:
                        continue
                    local, _ = rt._to_local(
                        seq.surfaces[k].origin,
                        seq.surfaces[k].rotation,
                        pts,
                        np.zeros_like(pts),
                    )
                    h = float(np.max(np.hypot(local[:, 0], local[:, 1])))
                    heights[i] = max(heights.get(i, 0.0), h)
    except ValueError:
        heights, incomplete = {}, True
    seq = rt.build_sequence(system)
    fo = rt.first_order(system, seq=seq)
    for i in todo:
        k = _seq_index(seq, labels, i)
        if k is None:
            continue  # dummy surface: no aperture needed
        h = heights.get(i, 0.0)
        if incomplete:
            # paraxial estimate (marginal + chief height) as a floor
            h = max(h, abs(fo.marginal.y[k]) + abs(fo.chief.y[k]))
        # never less than the paraxial beam on axis, by which the engine finds
        # the stop: an aperture that passes every ray must not take its place
        h = max(h, abs(fo.marginal.y[k]))
        lens.surfaces[i].semi_diameter = h * (1 + 1e-9) + 1e-12
        lens.surfaces[i].semi_diameter_auto = True


def resolve(
    lens: LensData, max_passes: int = 50, fill_apertures: bool = True
) -> LensData:
    """
    A copy of the lens with pickups and solves applied (repeated, in surface
    order, until nothing changes, since a solve can depend on surfaces after
    it through the stop) and, with ``fill_apertures``, every automatic
    semi-diameter filled in.
    """
    out = lens.model_copy(deep=True)
    for s in out.surfaces:
        if s.semi_diameter_auto:
            s.semi_diameter = None  # recompute automatic apertures
    for _ in range(max_passes):
        before = _snapshot(out)
        _apply_pickups(out)
        for i, s in enumerate(out.surfaces):
            for name, solve in s.solves.items():
                _set(s, name, _solve(out, i, name, solve))
        after = _snapshot(out)
        if all(
            (a is None and b is None)
            or (
                a is not None
                and b is not None
                and abs(a - b) <= 1e-12 * max(1.0, abs(a))
            )
            for a, b in zip(before, after)
        ):
            break
    else:
        aperture = aperture_of(out)
        raise ValueError(
            "Pickups and solves did not converge"
            + (
                f". The {APERTURE_NAMES[aperture[0]]} already fixes the marginal "
                "ray's angle at the image, so no solve can set it as well"
                if aperture is not None
                and aperture[0] in ("image_f_number", "working_f_number", "image_na")
                else ""
            )
        )
    if fill_apertures:
        _fill_semi_diameters(out, _stop_semi(out))
        if out.zoom:
            # automatic apertures pass the beam of every configuration
            for k in range(1, out.num_configurations):
                other = resolve(configured(lens, k))
                for s, o in zip(out.surfaces, other.surfaces):
                    if (
                        s.semi_diameter_auto
                        and o.semi_diameter is not None
                        and (
                            s.semi_diameter is None or o.semi_diameter > s.semi_diameter
                        )
                    ):
                        s.semi_diameter = o.semi_diameter
    return out


def _unclipped(lens: LensData) -> tuple[LensData, float]:
    """The lens the optimizer traces, solves and pickups applied, and its
    stop's semi-diameter. Only the stop limits the beam: clear apertures do
    not vignette while optimizing, as in Code V."""
    resolved = resolve(lens, fill_apertures=False)
    stop_semi = _stop_semi(resolved)
    for i, s in enumerate(resolved.surfaces):
        if i != resolved.stop_index:
            s.semi_diameter = None
    return resolved, stop_semi


def _merit_system(lens: LensData) -> OpticalSystem:
    """The system traced by the optimizer (see :func:`_unclipped`)."""
    return _build(*_unclipped(lens), placeholder=True)[0]


def to_system(lens: LensData) -> OpticalSystem:
    """The engine model of a lens (resolved first)."""
    resolved = resolve(lens)
    system, _ = _build(
        resolved,
        resolved.surfaces[resolved.stop_index].semi_diameter or 0.0,
        placeholder=False,
    )
    return system


# =============================================================================
# Conversion from the component model
# =============================================================================


def _component_label(c) -> list[str]:
    if isinstance(c, ThickLens):
        return [f"{c.id}.front", f"{c.id}.back"]
    if isinstance(c, Mirror):
        return [f"{c.id}.mirror"]
    if isinstance(c, CoordinateBreak):
        return []
    return [c.id]


def _row_from_shaped(c, medium: Optional[str]) -> LensSurface:
    common: dict = dict(
        label=c.id, material=medium, semi_diameter=c.aperture_diameter / 2
    )
    if isinstance(c, QAsphericSurface):
        return LensSurface(
            **common,
            surface_type="q_asphere",
            radius=c.radius,
            conic=c.conic,
            q_type="qcon" if (c.q_type or "").lower() == "qcon" else "qbfs",
            q_coefficients=list(c.coefficients),
            norm_radius=c.norm_radius,
        )
    if isinstance(c, ToricSurface):
        return LensSurface(
            **common,
            surface_type="toroid",
            radius=c.radius_tangential,
            radius_x=c.radius_sagittal,
            conic=c.conic,
        )
    if isinstance(c, ZernikeSurface):
        return LensSurface(
            **common,
            surface_type="zernike",
            radius=c.radius,
            conic=c.conic,
            zernike_coefficients=list(c.zernike_coeffs),
            norm_radius=c.norm_radius,
        )
    if isinstance(c, XYPolynomialSurface):
        return LensSurface(
            **common,
            surface_type="xy_polynomial",
            radius=c.radius,
            conic=c.conic,
            xy_coefficients={f"x{i}y{j}": a for i, j, a in c.terms},
            norm_radius=c.norm_radius,
        )
    return LensSurface(
        **common,
        surface_type="diffractive",
        radius=c.radius,
        conic=c.conic,
        phase_coefficients=list(c.phase_coeffs),
        diffraction_order=c.diffraction_order,
    )


def _place_row(row: LensSurface, p: SurfacePlacement) -> None:
    """Give a row a component's tilts and decenters."""
    for name in _CB_PARAMS:
        setattr(row, name, getattr(p, name))
    row.break_order = p.order
    row.axis_after = "bend" if p.bend else "return"
    if p.pivot:
        # turned about a point before it: the row turns about its own vertex
        moved, turn = surface_frame(p)
        along = np.array([0.0, 0.0, p.pivot])
        shift = moved + turn @ along - along
        row.decenter_x, row.decenter_y, row.decenter_z = (float(v) for v in shift)
        row.break_order = "decenter_then_tilt"


def from_system(system: OpticalSystem) -> LensData:
    """The surface-by-surface prescription of an existing system."""
    comps = rt.ordered_components(system)
    if not comps:
        raise ValueError("System has no components")
    seq = rt.build_sequence(system)
    fo = rt.first_order(system, seq=seq)
    stop_label = seq.surfaces[fo.stop_index].label
    rows: list[LensSurface] = []
    zs: list[float] = []
    medium: Optional[str] = None
    direction = 1
    for c in comps:
        if isinstance(c, ThinLens):
            rows.append(
                LensSurface(
                    label=c.id,
                    element=c.id,
                    surface_type="paraxial",
                    focal_length=c.focal_length,
                    ideal_lens_glass=c.material,
                    material=medium,
                    semi_diameter=c.aperture_diameter / 2,
                )
            )
            zs.append(c.position)
        elif isinstance(c, ThickLens):
            semi = c.aperture_diameter / 2
            rows.append(
                LensSurface(
                    label=f"{c.id}.front",
                    element=c.id,
                    radius=c.radius1,
                    material=c.material,
                    semi_diameter=semi,
                )
            )
            rows.append(
                LensSurface(
                    label=f"{c.id}.back",
                    element=c.id,
                    radius=c.radius2,
                    material=medium,
                    semi_diameter=semi,
                )
            )
            zs += [c.position, c.position + direction * c.thickness]
        elif isinstance(
            c,
            (
                QAsphericSurface,
                ToricSurface,
                ZernikeSurface,
                XYPolynomialSurface,
                DiffractiveOpticalElement,
            ),
        ):
            medium = (
                None if (not c.material or c.material.lower() == "air") else c.material
            )
            rows.append(_row_from_shaped(c, medium))
            zs.append(c.position)
        elif isinstance(c, OddAsphericSurface):
            medium = (
                None if (not c.material or c.material.lower() == "air") else c.material
            )
            if c.odd_coeffs and c.odd_coeffs[0] != 0.0:
                raise ValueError(f"{c.id}: an r^1 odd-asphere term is not supported")
            rows.append(
                LensSurface(
                    label=c.id,
                    surface_type="odd_asphere",
                    radius=c.radius,
                    conic=c.conic,
                    aspheric_coefficients=list(c.aspheric_coeffs),
                    odd_coefficients=list(c.odd_coeffs[1:]),
                    material=medium,
                    semi_diameter=c.aperture_diameter / 2,
                )
            )
            zs.append(c.position)
        elif isinstance(c, AsphericSurface):
            medium = (
                None if (not c.material or c.material.lower() == "air") else c.material
            )
            rows.append(
                LensSurface(
                    label=c.id,
                    surface_type="even_asphere",
                    radius=c.radius,
                    conic=c.conic,
                    aspheric_coefficients=list(c.aspheric_coeffs),
                    material=medium,
                    semi_diameter=c.aperture_diameter / 2,
                )
            )
            zs.append(c.position)
        elif isinstance(c, SphericalSurface):
            medium = None if c.material.lower() == "air" else c.material
            rows.append(
                LensSurface(
                    label=c.id,
                    radius=c.radius,
                    material=medium,
                    semi_diameter=(
                        c.aperture_diameter / 2 if c.aperture_diameter else None
                    ),
                )
            )
            zs.append(c.position)
        elif isinstance(c, ApertureStop):
            rows.append(
                LensSurface(label=c.id, material=medium, semi_diameter=c.diameter / 2)
            )
            zs.append(c.position)
        elif isinstance(c, Mirror):
            semi = (c.aperture_diameter or c.width) / 2
            if c.surface_shape:
                shape = rt.mirror_shape_component(c)
                shape = shape.model_copy(update={"aperture_diameter": 2 * semi})
                if isinstance(shape, (AsphericSurface, OddAsphericSurface)):
                    odd = list(getattr(shape, "odd_coeffs", []))
                    if odd and odd[0] != 0.0:
                        raise ValueError(
                            f"{c.id}: an r^1 odd-asphere term is not supported"
                        )
                    row = LensSurface(
                        label=c.id,
                        surface_type="odd_asphere" if any(odd) else "even_asphere",
                        radius=shape.radius,
                        conic=shape.conic,
                        aspheric_coefficients=list(shape.aspheric_coeffs),
                        odd_coefficients=odd[1:],
                        semi_diameter=semi,
                    )
                else:
                    row = _row_from_shaped(shape, None)
                row.material = "MIRROR"
                rows.append(row)
            else:
                rows.append(
                    LensSurface(
                        label=c.id,
                        radius=c.radius,
                        conic=c.conic,
                        material="MIRROR",
                        semi_diameter=semi,
                    )
                )
            zs.append(c.position)
            direction = -direction
        elif isinstance(c, CoordinateBreak):
            rows.append(
                LensSurface(
                    label=c.id,
                    surface_type="coordinate_break",
                    decenter_x=c.decenter_x,
                    decenter_y=c.decenter_y,
                    decenter_z=c.decenter_z,
                    tilt_x=c.tilt_x,
                    tilt_y=c.tilt_y,
                    tilt_z=c.tilt_z,
                    break_order=c.order,
                )
            )
            zs.append(c.position)
        else:
            data = c.model_dump(exclude={"position"})
            rows.append(
                LensSurface(label=c.id, surface_type="component", component=data)
            )
            zs.append(c.position)
            material = getattr(c, "material", None)
            if material is not None:
                medium = None if str(material).lower() == "air" else material
    at = 0
    for c in comps:
        if c.placement is not None:
            if isinstance(c, ThickLens):
                raise ValueError(
                    f"{c.id}: an element tilted by itself has no rows; use "
                    "surfaces or coordinate breaks"
                )
            _place_row(rows[at], c.placement)
        at += 2 if isinstance(c, ThickLens) else 1
    for k, r in enumerate(rows):
        after = zs[k + 1] if k + 1 < len(zs) else system.image_plane.position
        r.thickness = after - zs[k] - axial_shift(r)
    # mark the stop the engine uses
    k = 0
    stop_row = None
    for c in comps:
        for lab in _component_label(c):
            if lab == stop_label:
                stop_row = k
            k += 1
        if isinstance(c, CoordinateBreak):
            k += 1
    if stop_row is None:
        raise ValueError(f"Stop surface '{stop_label}' not found")
    rows[stop_row].is_stop = True
    # a stop on a lens surface is limited by that element's own aperture
    obj_dist = zs[0] - system.object.position
    infinite = seq.object_infinite
    return LensData(
        surfaces=rows,
        object_distance=obj_dist,
        object_height=system.object.height,
        field_angle=(
            system.object.field_angle or math.atan2(system.object.height, obj_dist)
            if infinite
            else 0.0
        ),
        wavelengths=list(system.wavelengths),
        wavelength_weights=system.wavelength_weights,
        fields=system.fields,
        field_type=system.field_type,
        first_surface_position=zs[0],
        analysis_settings=system.analysis_settings,
    )


# =============================================================================
# Optimization over flagged variables
# =============================================================================


def optimize(
    lens: LensData,
    merit: Optional[Callable[[OpticalSystem], np.ndarray]] = None,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    max_evaluations: int = 300,
) -> dict:
    """
    Constrained damped least squares over the lens's variables, with
    solves, pickups and ``lens.constraints`` held (see
    :mod:`optics.lens_optimize`).
    """
    from .lens_optimize import optimize as _optimize

    return _optimize(lens, merit=merit, bounds=bounds, max_evaluations=max_evaluations)
