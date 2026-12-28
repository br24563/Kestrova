"""
Structured commands that edit and analyse a lens prescription.

The AI assistant emits these commands; :mod:`ai.lens_engine` validates
them and applies them to a :class:`optics.lens_data.LensData`, the lens
in the Lens Data Editor. The AI never computes optics itself.

Conventions, as in the editor and the scripting API:

- surfaces are numbered from 0, in the editor's order;
- lengths are in metres and angles in radians;
- parameter names are the editor's: radius, thickness, conic,
  semi_diameter, focal_length, asphere_4, decenter_x, tilt_x, ...
"""

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field

from optics.lens_data import Constraint, Operand

# ---------------------------------------------------------------------------
# Editing the prescription
# ---------------------------------------------------------------------------


class SetParameterCommand(BaseModel):
    """Set a surface parameter. Example: thickness of surface 2 to 5 mm."""

    action: Literal["set_parameter"] = "set_parameter"
    surface: int = Field(..., ge=0, description="Surface number (from 0)")
    parameter: str = Field(..., description="radius, thickness, conic, ...")
    value: float = Field(..., description="New value (metres for lengths)")


class SetMaterialCommand(BaseModel):
    """Set the medium after a surface: a catalog glass, air or a mirror."""

    action: Literal["set_material"] = "set_material"
    surface: int = Field(..., ge=0)
    material: Optional[str] = Field(
        None, description='Catalog glass, None for air, "MIRROR" to reflect'
    )


class SetAxisCommand(BaseModel):
    """Where the axis goes after a mirror that is tilted by itself."""

    action: Literal["set_axis"] = "set_axis"
    surface: int = Field(..., ge=0)
    axis: Literal["return", "bend"] = Field(
        ..., description='"bend" follows the reflection, "return" stays'
    )


class InsertSurfaceCommand(BaseModel):
    """Insert a standard surface so that it becomes surface ``index``."""

    action: Literal["insert_surface"] = "insert_surface"
    index: int = Field(..., ge=0, description="Number the new surface takes")
    radius: float = Field(0.0, description="Radius (m); 0 is flat")
    thickness: float = Field(0.0, description="Thickness to the next surface (m)")
    material: Optional[str] = Field(None, description="Medium after (None = air)")


class DeleteSurfaceCommand(BaseModel):
    """Delete a surface."""

    action: Literal["delete_surface"] = "delete_surface"
    surface: int = Field(..., ge=0)


class VaryCommand(BaseModel):
    """Make a surface parameter an optimization variable, or freeze it."""

    action: Literal["vary"] = "vary"
    surface: int = Field(..., ge=0)
    parameter: str
    on: bool = Field(True, description="False freezes the parameter")


class SetSystemCommand(BaseModel):
    """
    Set system data. Fields left out are unchanged. ``object_at_infinity``
    puts the object at infinity (``object_distance`` is then ignored).
    """

    action: Literal["set_system"] = "set_system"
    object_distance: Optional[float] = Field(
        None, description="Object to first surface (m)"
    )
    object_at_infinity: bool = False
    object_height: Optional[float] = Field(None, description="Object height (m)")
    field_angle: Optional[float] = Field(
        None, description="Field half-angle (rad, below 180 degrees)"
    )
    entrance_pupil_diameter: Optional[float] = Field(None, description="EPD (m)")
    image_f_number: Optional[float] = Field(
        None, description="Aperture as focal length / EPD"
    )
    working_f_number: Optional[float] = Field(
        None, description="Aperture as the working F-number of the image cone"
    )
    image_na: Optional[float] = Field(None, description="Aperture as image-space NA")
    object_na: Optional[float] = Field(None, description="Aperture as object-space NA")
    wavelengths: Optional[list[float]] = Field(None, description="Wavelengths (m)")


# ---------------------------------------------------------------------------
# Analysis and optimization
# ---------------------------------------------------------------------------


class AnalyzeCommand(BaseModel):
    """First-order data and image quality of the lens."""

    action: Literal["analyze"] = "analyze"


class FootprintCommand(BaseModel):
    """Where the fields' beams meet a surface, against its clear aperture."""

    action: Literal["footprint"] = "footprint"
    surface: int = Field(
        ..., ge=0, description="Surface number; the number of surfaces is the image"
    )


class HuygensCommand(BaseModel):
    """
    The Huygens PSF and MTF: the rays' wavelets added up on the image surface.
    For tilted image surfaces and fast lenses, where the methods that work from
    the pupil are approximate.
    """

    action: Literal["huygens"] = "huygens"
    field: Optional[int] = Field(
        None, ge=0, description="Field number, from 0 (None: every field)"
    )
    frequency: Optional[float] = Field(
        None, gt=0, description="cycles/mm of the MTF (None: half the cutoff)"
    )


class VariableRef(BaseModel):
    surface: int = Field(..., ge=0)
    parameter: str


class OptimizeCommand(BaseModel):
    """
    Optimize the lens's merit function by damped least squares, as the
    editor's Optimize button does. ``variables`` are flagged first, and
    ``constraints`` (held exactly: a target or limits) and ``targets``
    (weighted, minimised with the image term) are added to the lens's own.
    """

    action: Literal["optimize"] = "optimize"
    variables: list[VariableRef] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    targets: list[Operand] = Field(default_factory=list)
    max_iterations: int = Field(100, ge=1, le=1000)


class ExplainCommand(BaseModel):
    """Explain the current lens in words, from the engine's numbers."""

    action: Literal["explain"] = "explain"


class DiagnoseCommand(BaseModel):
    """Look for common problems in the current lens."""

    action: Literal["diagnose"] = "diagnose"


class DesignCommand(BaseModel):
    """
    A first-order layout of ideal lenses for a target magnification (see
    ai/design.py). The design replaces the lens in the editor.
    """

    action: Literal["design"] = "design"
    magnification: Optional[float] = Field(
        None, description="Signed magnification (default -1)"
    )
    wavelength: Optional[float] = Field(None, description="Wavelength (m)")
    aperture_diameter: Optional[float] = Field(
        None, description="Entrance pupil diameter (m)"
    )


#: Commands that change the lens.
EDITING_ACTIONS = frozenset(
    {
        "set_parameter",
        "set_material",
        "set_axis",
        "insert_surface",
        "delete_surface",
        "vary",
        "set_system",
        "optimize",
        "design",
    }
)

LensCommand = Annotated[
    Union[
        SetParameterCommand,
        SetMaterialCommand,
        SetAxisCommand,
        InsertSurfaceCommand,
        DeleteSurfaceCommand,
        VaryCommand,
        SetSystemCommand,
        AnalyzeCommand,
        FootprintCommand,
        HuygensCommand,
        OptimizeCommand,
        ExplainCommand,
        DiagnoseCommand,
        DesignCommand,
    ],
    Field(discriminator="action"),
]
