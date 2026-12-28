"""
Apply the AI assistant's commands to a lens prescription.

This is the only place where :mod:`ai.lens_commands` turn into engine
operations. Every edit returns the resolved lens (solves, pickups and
automatic apertures applied) and its component system, which is what the
editor's Resolve gives, so the assistant's edits land in the Lens Data
Editor and drive the analyses the same way.

All numbers in messages come from the engine.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

from optics import glass_library
from optics import lens_data as ld
from optics import materials as mat
from optics import raytrace as rt
from optics.field_angles import check_full_field
from optics.lens_data import (
    APERTURE_KINDS,
    APERTURE_NAMES,
    LensData,
    LensSurface,
    set_aperture,
)

from .lens_commands import (
    AnalyzeCommand,
    DeleteSurfaceCommand,
    DesignCommand,
    DiagnoseCommand,
    EDITING_ACTIONS,
    ExplainCommand,
    FootprintCommand,
    HuygensCommand,
    InsertSurfaceCommand,
    LensCommand,
    OptimizeCommand,
    SetAxisCommand,
    SetMaterialCommand,
    SetParameterCommand,
    SetSystemCommand,
    VaryCommand,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def canonical_material(name: Optional[str]) -> Optional[str]:
    """The catalog's spelling of a material ("n-bk7" -> "N-BK7"); None for
    air and "MIRROR" for a mirror. Raises ValueError for an unknown one."""
    if name is None:
        return None
    text = name.strip()
    if text.lower() in ("", "air", "none"):
        return None
    if text.lower() == "mirror":
        return "MIRROR"
    try:
        mat.get_material(text)  # exact names, model and perturbed glasses
        return text
    except ValueError:
        pass
    folded = text.replace(" ", "").lower()
    for known in mat.material_names():
        if known.replace(" ", "").lower() == folded:
            return known
    user = glass_library.find(text)
    if user is not None:
        return user
    mat.get_material(text)  # raises with the catalog's own message
    return text  # pragma: no cover


def _check_surface(lens: LensData, i: int) -> None:
    if not 0 <= i < len(lens.surfaces):
        raise ValueError(
            f"There is no surface {i}: the lens has surfaces 0 to "
            f"{len(lens.surfaces) - 1}"
        )


def _check_parameter(lens: LensData, i: int, name: str) -> None:
    allowed = ld.PARAMETERS[lens.surfaces[i].surface_type]
    if name not in allowed:
        shown = ", ".join(p for p in allowed if not p.startswith(("x", "z_", "q_")))
        raise ValueError(
            f"Surface {i} ({lens.surfaces[i].surface_type}) has no parameter "
            f"'{name}'. It has: {shown}"
        )


def _renumber(lens: LensData, remap: Callable[[int], Optional[int]]) -> LensData:
    """Keep pickups, constraints, merit operands and zoom rows pointing at the
    same surfaces after rows are inserted or deleted; references to a deleted surface are
    dropped (a picked-up value stays as a fixed value)."""
    for s in lens.surfaces:
        kept = {}
        for name, p in s.pickups.items():
            src = remap(p.source)
            if src is not None:
                kept[name] = p.model_copy(update={"source": src})
        s.pickups = kept

    def moved(targets: list) -> list:
        kept = []
        for t in targets:
            if t.surface is None:
                kept.append(t)
            elif (k := remap(t.surface)) is not None:
                kept.append(t.model_copy(update={"surface": k}))
        return kept

    lens.constraints = moved(lens.constraints)
    lens.merit.operands = moved(lens.merit.operands)
    zoom = []
    for row in lens.zoom:
        if row.surface is None:
            zoom.append(row)
        elif (k := remap(row.surface)) is not None:
            zoom.append(row.model_copy(update={"surface": k}))
    lens.zoom = zoom
    return lens


def _validated(lens: LensData) -> LensData:
    return LensData.model_validate(lens.model_dump())


def _mm(v: float) -> str:
    return f"{v * 1e3:.4g} mm"


def _length_like(name: str) -> bool:
    return name in (
        "radius",
        "radius_x",
        "thickness",
        "semi_diameter",
        "focal_length",
        "decenter_x",
        "decenter_y",
        "decenter_z",
    )


# ---------------------------------------------------------------------------
# Edits
# ---------------------------------------------------------------------------


def apply_edit(lens: LensData, command: LensCommand) -> tuple[LensData, str]:
    """Apply an editing command; returns the new lens and a message."""
    out = lens.model_copy(deep=True)

    if isinstance(command, SetParameterCommand):
        i, name = command.surface, command.parameter
        _check_surface(out, i)
        _check_parameter(out, i, name)
        if name in out.surfaces[i].solves:
            raise ValueError(
                f"Surface {i} {name} is set by a solve; remove the solve first"
            )
        out = ld.set_parameter(out, i, name, command.value)
        shown = _mm(command.value) if _length_like(name) else f"{command.value:.6g}"
        return out, f"Set surface {i} {name} to {shown}."

    if isinstance(command, SetMaterialCommand):
        i = command.surface
        _check_surface(out, i)
        material = canonical_material(command.material)
        out.surfaces[i].material = material
        done = f"Set the medium after surface {i} to {material or 'air'}."
        if material != "MIRROR" and out.surfaces[i].axis_after == "bend":
            out.surfaces[i].axis_after = "return"
            done += " The axis no longer bends there."
        return _validated(out), done

    if isinstance(command, SetAxisCommand):
        i = command.surface
        _check_surface(out, i)
        out.surfaces[i].axis_after = command.axis
        if command.axis == "bend" and out.surfaces[i].material != "MIRROR":
            raise ValueError(
                f"Surface {i} is not a mirror: the axis can only follow a reflection"
            )
        return _validated(out), (
            f"The axis follows the reflection at surface {i}."
            if command.axis == "bend"
            else f"The axis after surface {i} is the one before it."
        )

    if isinstance(command, InsertSurfaceCommand):
        i = min(command.index, len(out.surfaces))
        material = canonical_material(command.material)
        _renumber(out, lambda k: k + 1 if k >= i else k)
        out.surfaces.insert(
            i,
            LensSurface(
                radius=command.radius, thickness=command.thickness, material=material
            ),
        )
        return _validated(out), f"Inserted surface {i}."

    if isinstance(command, DeleteSurfaceCommand):
        i = command.surface
        _check_surface(out, i)
        if out.surfaces[i].is_stop:
            raise ValueError(
                "The aperture stop cannot be deleted; move the stop to "
                "another surface first"
            )
        if len(out.surfaces) <= 1:
            raise ValueError("A lens needs at least one surface")
        del out.surfaces[i]
        _renumber(out, lambda k: None if k == i else (k - 1 if k > i else k))
        return _validated(out), f"Deleted surface {i}."

    if isinstance(command, VaryCommand):
        i, name = command.surface, command.parameter
        _check_surface(out, i)
        _check_parameter(out, i, name)
        names = out.surfaces[i].variables
        if command.on:
            if name in out.surfaces[i].solves or name in out.surfaces[i].pickups:
                raise ValueError(
                    f"Surface {i} {name} has a solve or pickup; remove it first"
                )
            if name not in names:
                names.append(name)
            return _validated(out), f"Surface {i} {name} is now a variable."
        if name in names:
            names.remove(name)
        return _validated(out), f"Surface {i} {name} is now fixed."

    if isinstance(command, SetSystemCommand):
        parts = []
        if command.object_at_infinity:
            out.object_distance = None
            parts.append("object at infinity")
        elif command.object_distance is not None:
            out.object_distance = command.object_distance
            parts.append(f"object distance {_mm(command.object_distance)}")
        if command.object_height is not None:
            out.object_height = command.object_height
            parts.append(f"object height {_mm(command.object_height)}")
        if command.field_angle is not None:
            out.field_angle = check_full_field(command.field_angle)
            parts.append(f"field angle {math.degrees(command.field_angle):.4g}°")
        apertures = [
            (kind, value)
            for kind in APERTURE_KINDS
            if (value := getattr(command, kind)) is not None
        ]
        if len(apertures) > 1:
            raise ValueError("Give the aperture one way only")
        for kind, value in apertures:
            set_aperture(out, kind, value)
            shown = _mm(value) if kind == "entrance_pupil_diameter" else f"{value:.4g}"
            parts.append(f"{APERTURE_NAMES[kind]} {shown}")
        if command.wavelengths is not None:
            if not command.wavelengths:
                raise ValueError("Give at least one wavelength")
            out.wavelengths = list(command.wavelengths)
            out.wavelength_weights = None
            shown = ", ".join(f"{w * 1e9:.4g}" for w in command.wavelengths)
            parts.append(f"wavelengths {shown} nm")
        if not parts:
            raise ValueError("set_system needs at least one value to set")
        return _validated(out), "Set " + ", ".join(parts) + "."

    raise ValueError(f"Not an editing command: {type(command).__name__}")


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _resolved(lens: LensData):
    resolved = ld.resolve(lens)
    return resolved, ld.to_system(resolved)


def _analysis(lens: LensData, system) -> tuple[dict, str]:
    """First-order data and image quality, with a one-line summary."""
    from types import SimpleNamespace

    from optics.lens_optimize import constraint_value

    fo = rt.first_order(system)
    result: dict = {
        "efl": fo.efl,
        "bfl": fo.bfl,
        "f_number": fo.f_number,
        "working_f_number": fo.working_f_number,
        "magnification": fo.magnification,
    }
    for kind in ("spot_rms", "wavefront_rms"):
        try:
            q = SimpleNamespace(kind=kind, field=None, surface=None)
            result[kind] = float(constraint_value(q, lens, system, fo))
        except Exception:  # afocal image space, no rays through, ...
            result[kind] = None
    if not math.isfinite(fo.efl):
        text = "Afocal lens (no focal length)."
    else:
        text = (
            f"EFL {_mm(fo.efl)}, BFL {_mm(fo.bfl)}, F/{fo.f_number:.3g} "
            f"(working F/{fo.working_f_number:.3g})."
        )
    if result["spot_rms"] is not None:
        text += f" RMS spot {result['spot_rms'] * 1e6:.3g} um"
        if result["wavefront_rms"] is not None:
            text += f", RMS wavefront {result['wavefront_rms']:.3g} waves"
        text += " (field-weighted)."
    return result, text


def _footprint(lens: LensData, surface: int) -> tuple[dict, str, list[str]]:
    """Beam sizes on a surface, a summary and warnings of lost light."""
    from optics.footprint import footprint

    out = footprint(lens, surface)
    name = out["surface_name"]
    result: dict = {
        "surface": surface,
        "clear_aperture": out["clear_aperture"],
        "max_radius": out["max_radius"],
        "fields": [
            {
                k: b[k]
                for k in (
                    "field",
                    "chief",
                    "max_radius",
                    "arrived_fraction",
                    "passed_fraction",
                    "lost",
                )
            }
            for b in out["beams"]
        ],
    }
    if out["max_radius"] is None:
        return result, f"{name}: no ray gets there.", []
    text = f"{name}: the beams reach {_mm(out['max_radius'])} from its vertex"
    clear = out["clear_aperture"]
    if clear and clear["semi_diameter"]:
        text += f", in a clear semi-diameter of {_mm(clear['semi_diameter'])}"
    warnings = []
    for b in out["beams"]:
        if b["lost"]:
            where = ", ".join(
                (
                    "at the start"
                    if row["surface"] is None
                    else (
                        "at the image"
                        if row["surface"] == len(lens.surfaces)
                        else f"at surface {row['surface']}"
                    )
                )
                + (
                    " (blocked)"
                    if row["reason"] == "aperture"
                    else " (cannot be traced)"
                )
                for row in b["lost"]
            )
            warnings.append(
                f"Field {b['field'] + 1}: {b['passed_fraction']:.0%} of the pupil "
                f"reaches the image; rays are lost {where}"
            )
    if not warnings:
        text += ". Every ray reaches the image"
    return result, text + ".", warnings


def _huygens(system, command: HuygensCommand) -> tuple[dict, str, list[str]]:
    """Strehl ratio and MTF of the fields by the Huygens sum."""
    from optics.fields import resolve_fields
    from optics.huygens import huygens_mtf, huygens_psf

    count = len(resolve_fields(system)[1])
    if command.field is not None and command.field >= count:
        raise ValueError(
            f"The lens has {count} fields, so no field {command.field + 1}"
        )
    chosen = range(count) if command.field is None else [command.field]
    rows, parts, warnings, last = [], [], [], None
    frequency = command.frequency
    for k in chosen:
        try:
            if frequency is None:
                cutoff = huygens_mtf(system, k, [0.0], compare=False)
                frequency = float(f"{cutoff['cutoff_cyc_per_mm'] / 2:.2g}")
            mtf = huygens_mtf(system, k, [frequency])
            psf = huygens_psf(system, k)
        except ValueError as e:
            last = e
            warnings.append(f"Field {k + 1}: {e}.")
            continue
        other = mtf["pupil_method"]
        row = {
            "field": k,
            "frequency_cyc_per_mm": frequency,
            "mtf_tangential": mtf["tangential"][0],
            "mtf_sagittal": mtf["sagittal"][0],
            "mtf_error": mtf["error"],
            "difference_from_pupil_method": other and other["largest_difference"],
            "strehl": psf["strehl"],
            "peak_strehl": psf["peak_strehl"],
            "radius_80_mm": psf["radius_80_mm"],
        }
        rows.append(row)
        parts.append(
            f"field {k + 1}: MTF {row['mtf_tangential']:.3f} tangential and "
            f"{row['mtf_sagittal']:.3f} sagittal at {frequency:g} cycles/mm, "
            f"peak {row['peak_strehl']:.3f} of a perfect image's"
        )
        notes = dict.fromkeys([*mtf["warnings"], *psf["warnings"]])
        warnings += [f"Field {k + 1}: {w}." for w in notes]
    if not rows and last is not None:
        raise last
    return {"fields": rows}, "Huygens sum, " + "; ".join(parts) + ".", warnings


def execute_lens_command(lens: LensData, command: LensCommand) -> dict:
    """
    Execute a command on a lens.

    Returns a dict with:
        lens: the resolved lens (unchanged for read-only commands);
        system: its component system, for the analysis panels;
        changed: whether the command changed the lens;
        warnings: plain-text warnings;
        result: a JSON-friendly result, or None;
        message: what was done, with the engine's numbers.

    Raises ValueError for a command that cannot be applied.
    """
    if isinstance(command, AnalyzeCommand):
        resolved, system = _resolved(lens)
        result, text = _analysis(resolved, system)
        return _out(lens, resolved, system, False, result, "Analysis: " + text)

    if isinstance(command, FootprintCommand):
        resolved, system = _resolved(lens)
        result, text, warnings = _footprint(lens, command.surface)
        return _out(lens, resolved, system, False, result, text, warnings)

    if isinstance(command, HuygensCommand):
        resolved, system = _resolved(lens)
        result, text, warnings = _huygens(system, command)
        return _out(lens, resolved, system, False, result, text, warnings)

    if isinstance(command, (ExplainCommand, DiagnoseCommand)):
        from .explanations import diagnose_system, explain_system

        resolved, system = _resolved(lens)
        if isinstance(command, ExplainCommand):
            explanation = explain_system(system)
            return _out(
                lens,
                resolved,
                system,
                False,
                explanation,
                " ".join(explanation["parts"]),
            )
        diagnosis = diagnose_system(system)
        findings = diagnosis["findings"]
        message = " ".join(
            f"[{f['level']}] {f['message']} -> {f['suggestion']}" for f in findings
        )
        warnings = [
            f"[{f['level']}] {f['message']}"
            for f in findings
            if f["level"] in ("warning", "error")
        ]
        return _out(
            lens,
            resolved,
            system,
            False,
            diagnosis,
            message or diagnosis["summary"],
            warnings,
        )

    if isinstance(command, OptimizeCommand):
        from optics.lens_optimize import optimize

        work = lens.model_copy(deep=True)
        for v in command.variables:
            work, _ = apply_edit(
                work, VaryCommand(surface=v.surface, parameter=v.parameter)
            )
        work.constraints.extend(command.constraints)
        work.merit.operands.extend(command.targets)
        work = _validated(work)
        if not any(s.variables for s in work.surfaces):
            raise ValueError(
                "No variables to optimize. Mark some first, for example "
                "'vary radius of surface 1'."
            )
        before, _ = _analysis(*_resolved(work))
        report = optimize(work, max_iterations=command.max_iterations)
        optimized = report.pop("lens")
        system = report.pop("system")
        report.pop("history", None)
        after, text = _analysis(optimized, system)
        change = ""
        if before["spot_rms"] is not None and after["spot_rms"] is not None:
            change = (
                f": RMS spot {before['spot_rms'] * 1e6:.3g} -> "
                f"{after['spot_rms'] * 1e6:.3g} um"
            )
        message = (
            f"Optimized {len(report['variables'])} variable(s) in "
            f"{report['iterations']} iterations{change}. Now: {text}"
        )
        warnings = [
            f"Constraint {c['kind']} not met"
            for c in report["constraints"]
            if not c.get("satisfied", True)
        ]
        return _out(lens, optimized, system, True, report, message, warnings)

    if isinstance(command, DesignCommand):
        from .design import design_from_requirements

        designed = design_from_requirements(
            magnification=command.magnification,
            wavelength=command.wavelength,
            aperture_diameter=command.aperture_diameter,
        )
        resolved, system = _resolved(designed)
        fo = rt.first_order(system)
        n = len(designed.surfaces)
        message = (
            f"Designed a layout of {n} ideal lens{'es' if n > 1 else ''} with "
            f"magnification {fo.magnification:.4g}, entrance pupil "
            f"{_mm(designed.entrance_pupil_diameter or 0.0)} and image "
            f"{_mm(designed.surfaces[-1].thickness)} after the last lens. Ideal "
            "lenses have no aberrations: replace them with real elements. "
            "It replaces the lens in the editor."
        )
        result = {"magnification": fo.magnification, "num_lenses": n}
        return _out(lens, resolved, system, True, result, message)

    if command.action in EDITING_ACTIONS:
        edited, message = apply_edit(lens, command)
        resolved, system = _resolved(edited)
        return _out(lens, resolved, system, True, None, message)

    raise ValueError(f"Unknown command: {type(command).__name__}")


def _out(lens, resolved, system, changed, result, message, warnings=None) -> dict:
    return {
        "lens": resolved if changed else lens,
        "system": system,
        "changed": changed,
        "warnings": list(warnings or []),
        "result": result,
        "message": message,
    }


def lens_context(lens: LensData) -> dict:
    """What the interpreter needs to know about the lens: the number of
    surfaces and their labels."""
    return {
        "num_surfaces": len(lens.surfaces),
        "labels": [s.label for s in lens.surfaces],
        "stop": next((i for i, s in enumerate(lens.surfaces) if s.is_stop), None),
    }
