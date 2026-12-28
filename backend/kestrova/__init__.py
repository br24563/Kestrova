"""
Kestrova scripting API.

A small, documented layer over the optics engine for automating studies,
the equivalent of a macro language. It works the same in the in-app
console (where ``lens`` is the lens open in the editor) and in any Python
session run from the ``backend`` folder::

    import kestrova as ks

    lens = ks.sample("geiser-triplet")
    print(lens.efl * 1e3, "mm")
    for t in (0.002, 0.003, 0.004):
        trial = lens.copy().set(2, "thickness", t)
        print(t, trial.spot_rms() * 1e6, "um")
    lens.vary(0, "radius").vary(1, "radius")
    lens.optimize()
    lens.save("triplet.seq")

All values are SI (metres, radians); temperatures in degrees C. Surfaces
are 0-based, in the order of the lens data editor. Methods that change
the lens return the lens, so calls can be chained; analysis methods
return numbers or plain dicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from optics import lens_data as _ld

__all__ = [
    "Lens",
    "open_lens",
    "sample",
    "samples",
    "from_dict",
    "approve_python_target",
]


def samples() -> list[dict]:
    """The bundled reference lenses: id, name, citation."""
    from optics.reference_lenses import REFERENCE_LENSES

    return [
        {"id": r.id, "name": r.name, "citation": r.citation} for r in REFERENCE_LENSES
    ]


def sample(lens_id: str) -> "Lens":
    """A bundled reference lens by id (see samples())."""
    from optics.reference_lenses import get_reference

    ref = get_reference(lens_id)
    if ref is None:
        ids = ", ".join(s["id"] for s in samples())
        raise ValueError(f"Unknown sample {lens_id!r}; available: {ids}")
    return Lens(ref.build())


def open_lens(path: str | Path) -> "Lens":
    """Read a Code V .seq, Zemax .zmx or Kestrova .json lens file."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return from_dict(json.loads(path.read_text(encoding="utf-8")))
    from optics.io.lensfile import decode_lens_file, read_lens_file

    text = decode_lens_file(path.read_bytes())

    result = read_lens_file(text, path.name)
    lens = Lens(result.lens)
    lens.warnings = list(result.warnings)
    return lens


def from_dict(data: dict) -> "Lens":
    """A lens from its JSON form (the editor's lens data)."""
    return Lens(_ld.LensData.model_validate(data))


def approve_python_target(code: str) -> None:
    """Let exactly this code of a Python merit target run on this computer,
    with all your rights. Read it first."""
    from optics.python_targets import approve

    approve(code)


class Lens:
    """A prescription with analysis, optimisation and file methods.

    ``lens.data`` is the lens data itself (optics.LensData), which the
    functions of the ``optics`` package take."""

    def __init__(self, data: _ld.LensData):
        if not isinstance(data, _ld.LensData):
            data = _ld.LensData.model_validate(data)
        self.data = data
        #: Messages from reading the lens file (unsupported features).
        self.warnings: list[str] = []

    # -- prescription --------------------------------------------------------

    def __repr__(self) -> str:
        return f"<Lens {self.data.name!r}: {len(self.data.surfaces)} surfaces>"

    def __len__(self) -> int:
        return len(self.data.surfaces)

    def __getitem__(self, i: int) -> _ld.LensSurface:
        """Surface i (an editable model: lens[2].thickness = 0.003)."""
        return self.data.surfaces[i]

    @property
    def surfaces(self) -> list[_ld.LensSurface]:
        """The surface rows (editable models)."""
        return self.data.surfaces

    @property
    def name(self) -> str:
        """The lens name."""
        return self.data.name

    def copy(self) -> "Lens":
        """An independent copy."""
        return Lens(self.data.model_copy(deep=True))

    def get(self, surface: int, parameter: str) -> float:
        """A surface parameter: radius, curvature, thickness, conic, A4..,
        decenter_x, tilt_x, ... (the editor's variable names). Tilts and
        decenters are the surface's own, or a coordinate break's."""
        return _ld.get_parameter(self.data.surfaces[surface], parameter)

    def set(self, surface: int, parameter: str, value: float) -> "Lens":
        """Set a surface parameter (see get())."""
        self.data = _ld.set_parameter(self.data, surface, parameter, value)
        return self

    def set_material(self, surface: int, material: Optional[str]) -> "Lens":
        """The medium after a surface (a catalog glass, None for air)."""
        row = self.data.surfaces[surface]
        row.material = material
        if material != "MIRROR":
            row.axis_after = "return"  # only a mirror bends the axis
        self.data = _ld.LensData.model_validate(self.data.model_dump())
        return self

    def set_axis(self, surface: int, axis: str) -> "Lens":
        """Where the axis goes after a mirror tilted by itself: "bend" along
        its reflection, or "return" to where it was before the mirror."""
        data = self.data.model_dump()
        data["surfaces"][surface]["axis_after"] = axis
        self.data = _ld.LensData.model_validate(data)
        return self

    def vary(self, surface: int, parameter: str, on: bool = True) -> "Lens":
        """Make a parameter an optimisation variable (or stop varying it)."""
        names = self.data.surfaces[surface].variables
        if on and parameter not in names:
            names.append(parameter)
        elif not on and parameter in names:
            names.remove(parameter)
        return self

    def variables(self) -> dict[str, float]:
        """The current values of the variables, keyed "<surface>.<parameter>"."""
        from optics.lens_optimize import variable_values

        return variable_values(self.data)

    def configuration(self, k: int) -> "Lens":
        """Configuration k (0-based) of a multi-configuration (zoom) lens."""
        if self.data.num_configurations <= 1:
            return self.copy()
        return Lens(_ld.configured(self.data, k))

    def resolve(self) -> "Lens":
        """Apply solves and pickups and fill automatic semi-diameters."""
        self.data = _ld.resolve(self.data)
        return self

    def _component_model(self):
        """The internal component model the engine's analyses run on."""
        return _ld.to_system(self.data)

    def __getattr__(self, name: str):
        if name == "system":
            raise AttributeError(
                "lens.system() is no longer public. The functions of the optics "
                "package take lens data: pass lens.data, as in optics.coma(lens.data)"
            )
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    # -- first order and image quality ---------------------------------------

    def first_order(self) -> dict:
        """Paraxial properties at the reference wavelength."""
        from optics import raytrace as rt
        from optics.python_targets import first_order_summary

        return first_order_summary(rt.first_order(self._component_model()))

    def value(
        self,
        kind: str,
        field: Optional[int] = None,
        surface: Optional[int] = None,
        **where: Any,
    ) -> float:
        """Any merit/constraint property: efl, bfl, working_f_number,
        magnification, total_track, center_thickness and edge_thickness
        (with ``surface``), distortion, chief_ray_angle, image_height,
        spot_rms, wavefront_rms, lateral_color, axial_color, seidel_S1..S5
        (field: 0-based field index, None for the last field).

        ray_x, ray_y, ray_z, ray_dir_x, ray_dir_y, ray_dir_z, ray_incidence,
        ray_refraction: one real ray at ``surface`` (None: the image), with
        ``pupil_x``, ``pupil_y`` (fractions of the stop's radius) and
        ``wavelength`` (0-based index). mtf_tangential, mtf_sagittal,
        mtf_average: with ``frequency`` (cycles/mm). zernike: with ``term``
        (Noll index), in waves. python: with ``function``, the name of one of
        the lens's Python targets."""
        from optics.targets import LensState

        if kind in _ld.MTF_PROPERTIES + _ld.RAY_PROPERTIES + ("zernike",) or where:
            target = _ld.Target.model_validate(
                {"kind": kind, "field": field, "surface": surface, **where}
            )
        else:
            target = _ld.Target.model_construct(
                kind=kind, field=field, surface=surface  # type: ignore[arg-type]
            )
        return float(LensState(self.data, self._component_model()).value(target))

    @property
    def efl(self) -> float:
        """Effective focal length (m)."""
        return self.value("efl")

    @property
    def bfl(self) -> float:
        """Back focal length (m)."""
        return self.value("bfl")

    @property
    def f_number(self) -> float:
        """Paraxial F-number (EFL / entrance pupil diameter)."""
        return self.first_order()["f_number"]

    def spot_rms(self, field: Optional[int] = None) -> float:
        """Polychromatic RMS spot radius (m); None = field-weighted."""
        return self.value("spot_rms", field)

    def wavefront_rms(self, field: Optional[int] = None) -> float:
        """RMS wavefront error (waves); None = field-weighted."""
        return self.value("wavefront_rms", field)

    def fields(self) -> dict:
        """Per-field chief ray, distortion, spot and vignetting."""
        from optics.fields import field_summary

        return field_summary(self._component_model())

    def mtf(self, field: int = 0, frequencies: Optional[list[float]] = None) -> dict:
        """Polychromatic diffraction MTF of a field (frequencies in cycles/mm)."""
        from optics.fields import field_mtf

        return field_mtf(self._component_model(), field, frequencies)

    def huygens_mtf(
        self, field: int = 0, frequencies: Optional[list[float]] = None, **options: Any
    ) -> dict:
        """Huygens MTF of a field (frequencies in cycles/mm in the image
        surface; image_radius_mm, compare), for tilted or curved image surfaces
        and fast lenses."""
        from optics.huygens import huygens_mtf

        return huygens_mtf(self._component_model(), field, frequencies, **options)

    def huygens_psf(self, field: int = 0, **options: Any) -> dict:
        """Huygens PSF of a field with its encircled energy (image_size,
        half_width_mm, image_radius_mm)."""
        from optics.huygens import huygens_psf

        return huygens_psf(self._component_model(), field, **options)

    def line_spread(self, field: int = 0, **options: Any) -> dict:
        """Line and edge spread of a field (points, half_width_mm)."""
        from optics.line_spread import line_spread

        return line_spread(self._component_model(), field, **options)

    def distortion_grid(self, points: int = 11, reference: str = "paraxial") -> dict:
        """Image of a square grid against the ideal one ("paraxial" or "f_theta")."""
        from optics.image_quality import distortion_grid

        return distortion_grid(self._component_model(), points, reference)

    def footprint(self, surface: int, **options: Any) -> dict:
        """Where the beams meet a surface (fields, wavelengths, rings,
        configuration); the number of surfaces is the image."""
        from optics.footprint import footprint

        return footprint(self.data, surface, **options)

    def seidel(self) -> dict:
        """Third-order (Seidel) aberrations."""
        from optics.seidel import seidel_analysis

        return seidel_analysis(self._component_model())

    def merit(self) -> dict:
        """The merit function report (operands, constraints, total)."""
        from optics.lens_optimize import merit_report

        return merit_report(self.data)

    # -- design --------------------------------------------------------------

    def python_target(self, name: str, code: str) -> "Lens":
        """Add a merit target in Python (source that defines target(lens)),
        or replace the one of this name. Operands and constraints of kind
        "python" use it by its name; it runs once its code is approved."""
        kept = [t for t in self.data.python_targets if t.name != name]
        self.data.python_targets = [*kept, _ld.PythonTarget(name=name, code=code)]
        return self

    def optimize(self, max_iterations: int = 100, **kwargs: Any) -> dict:
        """Damped least squares over the variables and constraints. Updates
        the lens and returns the optimiser's report (without the lens)."""
        from optics.lens_optimize import optimize

        if "merit" in kwargs:  # a function of the internal component model
            raise TypeError(
                "optimize takes no merit function; set lens.data.merit "
                "(image quality and operands) instead"
            )
        result = optimize(self.data, max_iterations=max_iterations, **kwargs)
        self.data = result.pop("lens")
        result.pop("system", None)
        return result

    def global_search(self, starts: int = 16, **kwargs: Any) -> list["Lens"]:
        """Multi-start global search; the distinct solutions, best first.
        The lens itself is not changed."""
        from optics.global_lens import global_optimize

        out = global_optimize(self.data, starts=starts, **kwargs)
        return [Lens(s["lens"]) for s in out.get("solutions", [])]

    def tolerance(
        self,
        tolerances: Optional[list] = None,
        trials: int = 20000,
        metric: Optional[dict] = None,
        **kwargs: Any,
    ) -> dict:
        """Sensitivity and statistical tolerance analysis; default tolerances
        when none are given.

        ``metric`` is what is measured, by default the RMS wavefront error
        over the field (waves): a merit target such as ``{"kind":
        "mtf_tangential", "frequency": 50, "over_fields": "worst", "minimum":
        0.3}``, whose limits give the yield (optics.tolerance_metric).
        ``configurations="all"``, or a list of their numbers (from 0),
        tolerances the positions of a zoom lens together, each with the same
        errors; without it only what the surface table shows, the first.
        ``compensators`` is a list of what is adjusted in every build, by
        default ``[{"kind": "back_focus"}]``; ``{"kind": "decenter", "surface":
        2, "last_surface": 3, "limit": 5e-5}``, ``tilt`` and ``image_tilt``
        centre it (optics.tolerancing.Compensator)."""
        from optics import tolerancing as tol

        kwargs |= self._tolerancing(tolerances, metric, kwargs.get("compensators"))
        return tol.analyze(self.data, trials=trials, **kwargs).to_dict()

    def monte_carlo(
        self,
        tolerances: Optional[list] = None,
        trials: int = 100,
        metric: Optional[dict] = None,
        **kwargs: Any,
    ) -> dict:
        """The metric of random builds, each traced and refocused exactly
        (parameters as for ``tolerance``). Builds without a value are counted
        and do not pass. ``workers=None`` uses several processes; the script
        then needs an ``if __name__ == "__main__":`` guard."""
        from optics import tolerancing as tol

        kwargs |= self._tolerancing(tolerances, metric, kwargs.get("compensators"))
        return tol.monte_carlo(self.data, trials=trials, **kwargs)

    def _tolerancing(self, tolerances, metric, compensators) -> dict:
        """The arguments of optics.tolerancing from models or their dicts."""
        from optics import tolerancing as tol

        def made(kind, value):
            return value if isinstance(value, kind) else kind(**value)

        if tolerances is None:
            tolerances = tol.default_tolerances(self.data)
        return {
            "tolerances": [made(tol.Tolerance, t) for t in tolerances],
            "metric": None if metric is None else made(tol.ToleranceMetric, metric),
            "compensators": (
                None
                if compensators is None
                else [made(tol.Compensator, c) for c in compensators]
            ),
        }

    def default_tolerances(self, **kwargs: Any) -> list[dict]:
        """The starting tolerance set (editable dicts)."""
        from optics import tolerancing as tol

        return [t.model_dump() for t in tol.default_tolerances(self.data, **kwargs)]

    # -- physical optics and environment -------------------------------------

    def environment(
        self,
        temperatures: list[float],
        pressure: float = 101325.0,
        mount_cte: Optional[float] = None,
    ) -> list[dict]:
        """Focus, EFL and wavefront at each temperature (deg C)."""
        from optics.environment import environment_table

        return environment_table(self.data, temperatures, pressure, mount_cte)

    def ghosts(self, field: int = 0, top: Optional[int] = 10) -> list[dict]:
        """Double-reflection ghosts, brightest first."""
        from optics.ghost_trace import ghost_analysis

        return ghost_analysis(self._component_model(), field, top=top)["ghosts"]

    def polarization(self, field: int = 0) -> dict:
        """Transmittance, diattenuation and retardance over the pupil."""
        from optics.polarization_trace import transmittance

        return transmittance(self._component_model(), field)

    def beam(
        self, waist_radius: float, waist_distance: float = 0.0, m2: float = 1.0
    ) -> dict:
        """Paraxial Gaussian beam through the lens."""
        from optics.beam_lens import beam_through

        return beam_through(
            self._component_model(), waist_radius, waist_distance, m2=m2
        )

    # -- files and reports ---------------------------------------------------

    def to_dict(self) -> dict:
        """The JSON form (as the editor saves it)."""
        return self.data.model_dump(mode="json")

    def save(self, path: str | Path) -> list[str]:
        """Write .seq (Code V), .zmx (Zemax) or .json; returns warnings
        for anything the format cannot hold."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext == ".json":
            path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
            return []
        from optics.io.lensfile import write_codev, write_zemax

        writers = {".seq": write_codev, ".zmx": write_zemax}
        if ext not in writers:
            raise ValueError("Save as .seq, .zmx or .json")
        text, warnings = writers[ext](self.data)
        path.write_text(text, encoding="utf-8")
        return warnings

    def report(self, path: Optional[str | Path] = None, **options: Any) -> str:
        """A self-contained HTML design report (prescription, first order,
        fields, MTF, Seidel, tolerances, element drawings). Written to
        ``path`` when given; the HTML is returned either way."""
        from optics.lens_report import lens_report_html

        html = lens_report_html(self.data, **options)
        if path is not None:
            Path(path).write_text(html, encoding="utf-8")
        return html

    def drawings(self, **options: Any) -> list[dict]:
        """ISO 10110 element drawings: per element its SVG and data table."""
        from optics.io.element_drawing import element_drawings

        return element_drawings(self.data, **options)
