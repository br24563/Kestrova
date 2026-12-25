"""
What replaces each name that left the public API with the component model
(ROADMAP.md, Decision 18), by the package that exported it.

Imports nothing: ``optics`` reads it whenever it is asked for a name it does
not export, which includes the first import of each of its own modules.
"""

_ROW = "a row of LensData.surfaces: "
_EDIT = "edit the rows of LensData.surfaces"

_ENVIRONMENT = (
    "optics.environment.environment_table(lens, temperatures), or "
    "lens.environment(temperatures) of a kestrova.Lens"
)
_DRAWINGS = "optics.io.element_drawing.element_drawings(lens)"

_REMOVED = {
    "optics": {
        "OpticalSystem": "optics.LensData, one optics.LensSurface per surface",
        "OpticalComponent": "optics.LensSurface",
        "ThinLens": _ROW + "LensSurface(surface_type='paraxial', focal_length=...)",
        "ThickLens": "two rows of LensData.surfaces, its front with the glass as "
        "material and its back",
        "SphericalSurface": _ROW + "LensSurface(radius=..., material=...)",
        "ApertureStop": _ROW + "LensSurface(is_stop=True, semi_diameter=...)",
        "Mirror": _ROW + "LensSurface(material='MIRROR', radius=...)",
        "Object": "object_distance with object_height or field_angle, or fields, "
        "of LensData",
        "ImagePlane": "the thickness of the last row of LensData.surfaces",
        "AsphericSurface": _ROW + "LensSurface(surface_type='even_asphere')",
        "OddAsphericSurface": _ROW + "LensSurface(surface_type='odd_asphere')",
        "QAsphericSurface": _ROW + "LensSurface(surface_type='q_asphere')",
        "ZernikeSurface": _ROW + "LensSurface(surface_type='zernike')",
        "DiffractiveOpticalElement": _ROW + "LensSurface(surface_type='diffractive')",
        "ToricSurface": _ROW + "LensSurface(surface_type='toroid')",
        "CoordinateBreak": _ROW + "LensSurface(surface_type='coordinate_break')",
        "create_default_system": "kestrova.sample('geiser-triplet').data, or any "
        "lens of kestrova.samples()",
        "get_lenses": "LensData.surfaces",
        "get_first_lens": "LensData.surfaces[0]",
        "get_last_lens": "LensData.surfaces[-1]",
        "get_component_by_id": "LensData.surfaces, whose rows have a label",
        "add_component": _EDIT,
        "remove_component": _EDIT,
        "update_component": "optics.set_parameter(lens, surface, name, value)",
        "move_component": "optics.set_parameter(lens, surface, 'thickness', value)",
        "sort_components": "LensData.surfaces, which is always in order",
        "RayTraceCache": "optics.trace_rays_batched, which traces many rays "
        "through one lens",
        "validate_system": "optics.LensData, which checks its values when it is "
        "built, and optics.resolve(lens), which says what cannot be solved",
    },
    "optics.thermal": {
        "ThermalAnalyzer": _ENVIRONMENT,
        "thermal_defocus": _ENVIRONMENT,
        "athermalization_check": _ENVIRONMENT,
        "temperature_sweep": _ENVIRONMENT,
    },
    "optics.io": {
        "generate_lens_drawing": _DRAWINGS,
        "generate_iso10110_drawing": _DRAWINGS,
        "generate_bom": _DRAWINGS + ", whose entries list each element's glass "
        "and sizes",
    },
}


def missing(package: str, name: str) -> Exception:
    """The error for a name ``package`` does not have. For a removed one an
    ImportError that says what replaces it: ``from package import name`` puts
    its own message in place of an AttributeError's."""
    replacement = _REMOVED[package].get(name)
    if replacement is None:
        return AttributeError(f"module {package!r} has no attribute {name!r}")
    return ImportError(
        f"{package}.{name} is no longer public. Use {replacement}. "
        "See 'Removed (component model)' in CHANGELOG.md."
    )
