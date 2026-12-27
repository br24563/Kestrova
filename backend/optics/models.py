"""
Data models for the optical design engine.

All models use Pydantic v2 for type safety, validation, and JSON
serialization. The models are independent of any UI framework.

Sign convention (optics, used in optical design software):
    - Light travels from left to right (z-axis).
    - Heights above the optical axis are positive (y-axis).
    - Angles measured counterclockwise from the axis are positive.
    - Object distance (s): NEGATIVE if object is to the LEFT of the lens.
    - Object distance (s): POSITIVE if object is to the RIGHT of the lens.
    - Image distance (s'): NEGATIVE if image is to the LEFT of the lens.
    - Image distance (s'): POSITIVE if image is to the RIGHT of the lens.
    - Focal length: positive for converging, negative for diverging.

All length values are in meters (SI base unit).
All angle values are in radians (SI base unit).
All wavelength values are in meters.
"""

import math
from typing import Any, Union, Literal, Annotated, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from .base import OpticalComponentBase

# ---------------------------------------------------------------------------
# Optical Components
# ---------------------------------------------------------------------------


class ThinLens(OpticalComponentBase):
    """
    A thin lens optical component.

    A thin lens has no thickness; all refraction is assumed to occur at
    a single plane. This is an approximation valid when the lens
    thickness is small compared to the focal length.

    Sign convention:
        - focal_length > 0: converging lens
        - focal_length < 0: diverging lens
    """

    type: Literal["thin_lens"] = "thin_lens"
    focal_length: float = Field(
        ..., description="Focal length in meters (positive=converging)"
    )
    aperture_diameter: float = Field(..., description="Aperture diameter in meters")
    material: str = Field(default="N-BK7", description="Glass material name")

    @field_validator("focal_length")
    @classmethod
    def validate_focal_length(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Focal length must be a number")
        if math.isinf(v):
            return float(v)  # Infinity is valid (flat surface)
        if abs(v) < 1e-12:
            raise ValueError("Focal length cannot be zero (or nearly zero)")
        if abs(v) > 1e6:
            raise ValueError(
                "Focal length must be within reasonable bounds (|f| < 1000 km)"
            )
        return float(v)

    @field_validator("aperture_diameter")
    @classmethod
    def validate_aperture(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Aperture diameter must be a number")
        if v <= 0:
            raise ValueError("Aperture diameter must be positive")
        if v > 1e3 and not math.isinf(v):  # infinite: never limits the beam
            raise ValueError(
                "Aperture diameter must be within reasonable bounds (D <= 1000 m)"
            )
        return float(v)


class SphericalSurface(OpticalComponentBase):
    """
    A spherical refractive surface.

    This component represents a single spherical surface of a lens or
    window. It is included in the architecture for future use (Phase 2)
    but may not be fully implemented in the MVP.

    Sign convention:
        - radius > 0: center of curvature is to the right of the surface
        - radius < 0: center of curvature is to the left of the surface
    """

    type: Literal["spherical_surface"] = "spherical_surface"
    radius: float = Field(..., description="Radius of curvature in meters (0 = flat)")
    thickness: float = Field(..., description="Thickness of the element in meters")
    material: str = Field(default="N-BK7", description="Medium after the surface")
    aperture_diameter: Optional[float] = Field(
        default=None, description="Clear aperture in meters (None = unlimited)"
    )


class ThickLens(OpticalComponentBase):
    """
    A thick lens modeled as two spherical surfaces with a thickness.

    The lens is defined by the radii of curvature of its two surfaces
    and its center thickness. The focal length is calculated using the
    lensmaker's equation.

    Sign convention:
        - radius1 > 0: first surface is convex (center of curvature to the right)
        - radius2 < 0: second surface is convex (center of curvature to the left)
    """

    type: Literal["thick_lens"] = "thick_lens"
    radius1: float = Field(
        ..., description="Radius of curvature of first surface (meters)"
    )
    radius2: float = Field(
        ..., description="Radius of curvature of second surface (meters)"
    )
    thickness: float = Field(..., description="Center thickness of the lens (meters)")
    aperture_diameter: float = Field(..., description="Aperture diameter in meters")
    material: str = Field(default="N-BK7", description="Glass material name")


class ApertureStop(OpticalComponentBase):
    """
    An aperture stop (iris diaphragm).

    Limits the cone of light passing through the system.
    """

    type: Literal["aperture"] = "aperture"
    diameter: float = Field(..., description="Aperture diameter in meters")


class Mirror(OpticalComponentBase):
    """
    A reflecting surface (flat, spherical or conic).

    Light reverses its direction of travel along the axis at a mirror, so
    a system containing mirrors is traced in the order the components are
    listed, not sorted by position (see ``optics.raytrace``).

    Sign convention: radius > 0 when the centre of curvature lies at larger
    z than the vertex. A mirror met by light travelling in +z is concave
    (converging) for radius < 0. radius = 0 means flat. conic = -1 is a
    paraboloid.
    """

    type: Literal["mirror"] = "mirror"
    width: float = Field(..., description="Mirror width in meters")
    radius: float = Field(
        default=0.0, description="Radius of curvature in meters (0 = flat)"
    )
    conic: float = Field(
        default=0.0, description="Conic constant (0 sphere, -1 paraboloid)"
    )
    aperture_diameter: Optional[float] = Field(
        default=None, description="Clear aperture in meters (defaults to width)"
    )
    surface_shape: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "A mirror that is not a plain conic: the data of the aspheric, odd "
            "aspheric, Q, toroidal, Zernike or XY polynomial surface it has the "
            "shape of (its own radius and conic replace the mirror's)"
        ),
    )


# Discriminated union: allows the system to hold any component type
# and automatically deserialize the correct type based on the "type" field.
from .advanced_surfaces import (
    AsphericSurface,
    OddAsphericSurface,
    QAsphericSurface,
    ZernikeSurface,
    DiffractiveOpticalElement,
    ToricSurface,
    XYPolynomialSurface,
    CoordinateBreak,
)

OpticalComponent = Annotated[
    Union[
        ThinLens,
        SphericalSurface,
        ThickLens,
        ApertureStop,
        Mirror,
        AsphericSurface,
        OddAsphericSurface,
        QAsphericSurface,
        ZernikeSurface,
        DiffractiveOpticalElement,
        ToricSurface,
        XYPolynomialSurface,
        CoordinateBreak,
    ],
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Object and Image Plane
# ---------------------------------------------------------------------------


#: Full field angles (radians) from here on, 90 degrees but for round-off, are
#: angles to the engine; smaller ones are object heights, that is tangents.
WIDE_FIELD = math.pi / 2 - 1e-9


class Object(BaseModel):
    """
    The object being imaged.

    The object is a point or extended source placed at a position along
    the optical axis. Its height determines the size of the object.
    """

    position: float = Field(..., description="Object position along axis (meters)")
    height: float = Field(..., description="Object height (meters)")
    orientation: float = Field(default=0.0, description="Object orientation (radians)")
    field_angle: Optional[float] = Field(
        default=None,
        description="Full field angle (radians) of an object at infinity, given "
        "only where it is 90 degrees or more, which no height reaches; the "
        "height is then the distance times the angle",
    )

    @model_validator(mode="after")
    def _check_field_angle(self):
        a = self.field_angle
        if a is not None and not WIDE_FIELD <= abs(a) < math.pi:
            raise ValueError(
                "An object's field angle is given only from 90 degrees to below 180"
            )
        return self


FieldType = Literal["object_height", "angle", "polar_angle", "paraxial_image_height"]


class FieldPoint(BaseModel):
    """
    One field point, as in Code V's field table.

    ``x`` and ``y`` are in the units of the system's ``field_type``: object
    height (m), angle (rad, the direction tangents being tan x and tan y),
    polar angle (rad, hypot(x, y) off axis towards (x, y); see
    :mod:`optics.field_angles`) or paraxial image height (m). ``weight`` weights the field in
    optimization and in field-averaged results. The vignetting factors
    shrink the pupil for this field the way Code V's VUX, VLX, VUY and VLY
    do: the pupil spans -(1 - vlx) .. (1 - vux) in x and -(1 - vly) ..
    (1 - vuy) in y.
    """

    x: float = 0.0
    y: float = 0.0
    weight: float = Field(default=1.0, ge=0.0)
    vux: float = Field(default=0.0, ge=0.0, lt=1.0)
    vlx: float = Field(default=0.0, ge=0.0, lt=1.0)
    vuy: float = Field(default=0.0, ge=0.0, lt=1.0)
    vly: float = Field(default=0.0, ge=0.0, lt=1.0)


class ImagePlane(BaseModel):
    """
    The image plane where the image is formed.

    In the MVP, the image plane position is calculated by the engine.
    The user can also set it manually.
    """

    position: float = Field(..., description="Image plane position along axis (meters)")


# ---------------------------------------------------------------------------
# Analysis Settings
# ---------------------------------------------------------------------------


class AnalysisSettings(BaseModel):
    """
    Settings that control ray tracing and analysis.

    These settings determine how many rays are traced, what types of
    rays are included, and how the aperture is sampled.
    """

    num_rays: int = Field(default=11, ge=1, description="Number of rays to trace")
    ray_types: list[str] = Field(
        default=["chief", "marginal", "fill"],
        description="Types of rays to trace: chief, marginal, fill",
    )
    aperture_fraction: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Fraction of aperture diameter to use (0.0 to 1.0)",
    )
    wavelength: float = Field(
        default=550e-9,
        description="Wavelength for ray tracing (meters, default 550nm green)",
    )


# ---------------------------------------------------------------------------
# Optical System
# ---------------------------------------------------------------------------


class Environment(BaseModel):
    """Ambient temperature (C) and pressure (Pa) the system is traced at;
    glass indices are taken relative to this air (see optics.environment)."""

    temperature: float = 20.0
    pressure: float = Field(default=101325.0, ge=0.0)


class OpticalSystem(BaseModel):
    """
    A complete optical system.

    The system consists of:
        - A list of optical components (lenses, surfaces, apertures, etc.)
        - An object to be imaged
        - An image plane where the image forms
        - Wavelength(s) of light
    """

    components: list[OpticalComponent] = Field(
        default_factory=list,
        description="Ordered list of optical components (left to right)",
    )
    wavelengths: list[float] = Field(
        default_factory=lambda: [550e-9],
        description="Wavelengths of light in meters (default: 550nm green)",
    )
    object: Object = Field(..., description="The object being imaged")
    image_plane: ImagePlane = Field(..., description="The image plane")
    analysis_settings: AnalysisSettings = Field(
        default_factory=AnalysisSettings,
        description="Settings for ray tracing and analysis",
    )
    environment: Optional[Environment] = Field(
        default=None, description="Temperature and pressure (None = 20 C, 1 atm)"
    )
    fields: Optional[list[FieldPoint]] = Field(
        default=None,
        description="Field points (None = on axis, 0.7 and full field along y)",
    )
    field_type: Optional[FieldType] = Field(
        default=None,
        description="Units of the field points (None = angle for an object at "
        "infinity, else object height)",
    )
    wavelength_weights: Optional[list[float]] = Field(
        default=None, description="Weight of each wavelength (None = equal)"
    )

    @field_validator("wavelengths")
    @classmethod
    def validate_wavelengths(cls, v):
        if not v:
            raise ValueError("At least one wavelength must be specified")
        for w in v:
            if not isinstance(w, (int, float)):
                raise ValueError("Wavelengths must be numbers")
            if w <= 0:
                raise ValueError("Wavelengths must be positive")
            if w < 1e-10 or w > 1e-3:
                raise ValueError(
                    "Wavelengths must be in reasonable range (1 nm to 1 mm)"
                )
        return v

    @model_validator(mode="after")
    def validate_unique_ids(self):
        ids = [c.id for c in self.components]
        if len(ids) != len(set(ids)):
            raise ValueError("Component IDs must be unique")
        return self

    @model_validator(mode="after")
    def validate_fields_and_weights(self):
        if self.fields is not None:
            if not self.fields:
                raise ValueError(
                    "Give at least one field point (or leave fields unset)"
                )
            if sum(f.weight for f in self.fields) <= 0:
                raise ValueError("At least one field needs a positive weight")
        if self.wavelength_weights is not None:
            if len(self.wavelength_weights) != len(self.wavelengths):
                raise ValueError("Give one weight per wavelength")
            if (
                any(w < 0 for w in self.wavelength_weights)
                or sum(self.wavelength_weights) <= 0
            ):
                raise ValueError(
                    "Wavelength weights must be non-negative and not all zero"
                )
        return self


# ---------------------------------------------------------------------------
# Ray Tracing Models
# ---------------------------------------------------------------------------


class Ray(BaseModel):
    """
    A single ray in the optical system.

    A ray is defined by its height (y) above the optical axis and its
    angle (theta) from the optical axis. The position (z) along the
    axis is tracked as the ray propagates.

    All values are in SI base units (meters, radians).
    """

    y: float = Field(..., description="Ray height above axis (meters)")
    theta: float = Field(..., description="Ray angle from axis (radians)")
    z: float = Field(..., description="Position along axis (meters)")
    wavelength: float = Field(..., description="Wavelength (meters)")
    ray_type: str = Field(
        default="fill", description="Ray type: 'chief', 'marginal', or 'fill'"
    )


class RayPath(BaseModel):
    """
    The path of a single ray through the optical system.

    The path is a series of (z, y) points where the ray intersects
    optical elements or changes direction.
    """

    points: list[list[float]] = Field(
        ..., description="List of [z, y] points along the ray path (meters)"
    )
    ray_type: str = Field(..., description="Ray type: 'chief', 'marginal', or 'fill'")
    wavelength: float = Field(..., description="Wavelength (meters)")
    initial_y: float = Field(..., description="Initial ray height (meters)")
    initial_theta: float = Field(..., description="Initial ray angle (radians)")
    final_y: float = Field(..., description="Final ray height at image plane (meters)")
    final_theta: float = Field(..., description="Final ray angle (radians)")


class RayTraceResult(BaseModel):
    """
    Results of tracing rays through an optical system.

    Contains the ray paths, the calculated image position, and the
    image height.
    """

    ray_paths: list[RayPath] = Field(
        default_factory=list, description="Paths of all traced rays"
    )
    image_position: float = Field(
        ..., description="Calculated image position along axis (meters)"
    )
    image_height: float = Field(..., description="Calculated image height (meters)")
    paraxial_image_height: float = Field(
        ..., description="Paraxial image height (meters)"
    )


# ---------------------------------------------------------------------------
# Analysis Result Models
# ---------------------------------------------------------------------------


class AnalysisResult(BaseModel):
    """
    Results of optical analysis for a system.

    All values are in SI base units (meters, radians).
    """

    effective_focal_length: float = Field(
        ..., description="Effective focal length of the system (meters)"
    )
    magnification: float = Field(
        ..., description="Transverse magnification (dimensionless, negative=inverted)"
    )
    image_distance: float = Field(
        ..., description="Distance from last lens to image (meters)"
    )
    object_distance: float = Field(
        ..., description="Distance from first lens to object (meters)"
    )
    f_number: float = Field(..., description="F-number (f/D, dimensionless)")
    numerical_aperture: float = Field(
        ..., description="Numerical aperture (dimensionless)"
    )
    aperture_diameter: float = Field(
        ..., description="Effective aperture diameter (meters)"
    )
    working_distance: float = Field(
        ..., description="Distance from last lens to image plane (meters)"
    )
    rms_spot_radius: float = Field(
        ..., description="RMS spot radius at image plane (meters)"
    )
    spot_points: list[list[float]] = Field(
        default_factory=list,
        description="Real-ray spot [x, y] positions in the image plane relative to the centroid (meters)",
    )
    is_image_real: bool = Field(
        ..., description="True if the image is real (can be projected on a screen)"
    )
    is_image_inverted: bool = Field(
        ..., description="True if the image is inverted relative to the object"
    )
