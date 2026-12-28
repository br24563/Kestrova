"""
FastAPI backend for Kestrova.

This API provides endpoints for:
    - Getting and setting the optical system
    - Tracing rays through the system
    - Analyzing the system (focal length, magnification, etc.)

The API is stateless: the frontend sends the optical system with each
request, and the backend returns the results.

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import math
import sys
import os
from pathlib import Path
from typing import Literal, Optional, Union

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from pydantic import BaseModel, Field

# Add the backend directory to the Python path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from optics.models import (
    OpticalSystem,
    RayTraceResult,
    AnalysisResult,
)
from optics.systems import create_default_system, validate_system
from optics.rays import trace_system
from optics import _fasttrace
from optics.analysis import analyze_system
from optics.aberration import chromatic_aberration_analysis
from optics.diffraction import diffraction_analysis as run_diffraction
from optics.seidel import seidel_analysis as run_seidel
from optics.high_order import (
    ray_fan as run_ray_fan,
    opd_fan as run_opd_fan,
    field_curves as run_field_curves,
    field_extent,
    require_finite_image,
)
from persistence import (
    save_system as db_save_system,
    list_systems as db_list_systems,
    get_system as db_get_system,
    delete_system as db_delete_system,
)
from ai.lens_commands import LensCommand
from ai.lens_engine import execute_lens_command, lens_context
from ai.lens_parser import LensLLMProvider
from optics.lens_data import LensData

# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------


class TraceRequest(BaseModel):
    """Request body for ray tracing."""

    system: OpticalSystem
    num_rays: Optional[int] = None
    aperture_fraction: Optional[float] = None


class AnalyzeRequest(BaseModel):
    """Request body for analysis."""

    system: OpticalSystem
    num_rays: Optional[int] = None
    aperture_fraction: Optional[float] = None


class AberrationRequest(BaseModel):
    """Request body for chromatic aberration analysis."""

    system: OpticalSystem
    wavelengths: Optional[list[float]] = None


class FieldAnalysisRequest(BaseModel):
    """Request body for ray-fan and OPD-fan analysis at one field point."""

    system: OpticalSystem
    field_fraction: float = Field(default=1.0, ge=0.0, le=1.0)
    num_rays: int = Field(default=21, ge=3, le=201)


class FieldCurvesRequest(BaseModel):
    """Request body for field curvature / distortion curves."""

    system: OpticalSystem
    num_fields: int = Field(default=11, ge=2, le=51)


class SystemResponse(BaseModel):
    """Response containing the optical system and validation warnings."""

    system: OpticalSystem
    warnings: list[str] = Field(default_factory=list)


class SaveSystemRequest(BaseModel):
    """
    Request body for saving a project: the system the analyses run on and,
    from the Lens Data Editor, the lens (variables, solves, pickups,
    constraints and merit function included).
    """

    name: str
    system: OpticalSystem
    lens: Optional[LensData] = None


class SystemMetadata(BaseModel):
    """Metadata for a saved system (without the full system JSON)."""

    id: int
    name: str
    created_at: str
    updated_at: str


class SavedSystemResponse(BaseModel):
    """A saved project with its metadata, system JSON and lens JSON (None
    for a project saved without a lens)."""

    id: int
    name: str
    system_json: str
    lens_json: Optional[str] = None
    created_at: str
    updated_at: str


class AICommandRequest(BaseModel):
    """Request body for executing an AI assistant command on a lens."""

    lens: LensData
    command: LensCommand


class AICommandResponse(BaseModel):
    """
    The lens after the command (resolved, as the editor's Resolve gives it)
    and its component system; ``changed`` is false for read-only commands.
    """

    lens: LensData
    system: OpticalSystem
    changed: bool
    warnings: list[str] = Field(default_factory=list)
    result: Optional[dict] = None
    message: str


class AIInterpretRequest(BaseModel):
    """Request body for interpreting a natural-language prompt."""

    lens: LensData
    prompt: str


class AIInterpretResponse(BaseModel):
    """Response from interpreting a natural-language prompt."""

    commands: list[LensCommand]
    message: str


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

from fastapi.responses import JSONResponse as _BaseJSONResponse


def _json_safe(obj):
    """Convert NumPy values, dataclasses and models to JSON types; inf and
    NaN (e.g. the EFL of an afocal system) become null, since JSON has no
    representation for them."""
    import dataclasses
    import math
    import numpy as np
    from pydantic import BaseModel as _BM

    if isinstance(obj, _BM):
        return _json_safe(obj.model_dump())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(
            {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        )
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": _json_safe(obj.real), "imag": _json_safe(obj.imag)}
    return obj


def _register_numpy_encoders():
    """Let FastAPI's jsonable_encoder (used on endpoint return values before
    the response class renders them) accept NumPy scalars and arrays."""
    import numpy as np
    import fastapi.encoders as fe

    fe.ENCODERS_BY_TYPE[np.ndarray] = lambda a: a.tolist()
    fe.ENCODERS_BY_TYPE[np.generic] = lambda v: v.item()
    fe.encoders_by_class_tuples = fe.generate_encoders_by_class_tuples(
        fe.ENCODERS_BY_TYPE
    )


_register_numpy_encoders()


class SafeJSONResponse(_BaseJSONResponse):
    def render(self, content) -> bytes:
        return super().render(_json_safe(content))


from optics import __version__ as _optics_version  # noqa: E402

app = FastAPI(
    title="Kestrova API",
    description="A local-first optical design and ray-tracing engine.",
    version=_optics_version,
    default_response_class=SafeJSONResponse,
)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from optics.python_targets import TargetNotRun

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _hostname(value: str) -> str:
    """Host name of a Host header or Origin ("[::1]:8000" -> "::1")."""
    from urllib.parse import urlsplit

    if "://" not in value:
        value = "//" + value
    try:
        return (urlsplit(value).hostname or "").lower()
    except ValueError:
        return ""


def _is_address(host: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _from_other_site(headers: Headers, client: str) -> Optional[str]:
    """
    Why a request comes from a page of another web site open in the user's
    browser, or None. The page can be of any site, of another server on this
    computer, or of a name its owner has pointed at this computer (DNS
    rebinding). Programs that are not browsers send none of these headers but
    Host, and are let in.
    """
    host = _hostname(headers.get("host", ""))
    testing = (host, client) == ("testserver", "testclient")
    if not (host in _LOOPBACK or _is_address(host) or testing):
        return f"This engine does not answer to the name '{host}'"
    origin = headers.get("origin")
    if origin is not None and _hostname(origin) not in _LOOPBACK | {host}:
        return "This engine answers only Kestrova's own pages"
    if headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return "This engine answers only Kestrova's own pages"
    return None


class RefuseOtherSites:
    """Answers /api requests from pages of other web sites with 403, before
    anything is run. Browsers do not enforce this for requests they
    consider simple, nor for a page they take for this server's own."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/api"):
            client = scope["client"][0] if scope.get("client") else ""
            reason = _from_other_site(Headers(scope=scope), client)
            if reason is not None:
                refusal = JSONResponse({"detail": reason}, status_code=403)
                return await refusal(scope, receive, send)
        await self.app(scope, receive, send)


app.add_middleware(RefuseOtherSites)


@app.exception_handler(TargetNotRun)
async def target_not_run_handler(request, exc):
    """A Python target that the user has not approved, or that did not end."""
    return JSONResponse(status_code=403, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    """Handle validation errors with clear error messages."""
    errors = []
    for error in exc.errors():
        field = " -> ".join(str(loc) for loc in error["loc"])
        errors.append(f"{field}: {error['msg']}")
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Validation error",
            "errors": errors,
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """The engine reports invalid input as a ValueError, so endpoints need no
    handling of their own: it becomes a 400 with the message."""
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )


@app.exception_handler(ZeroDivisionError)
async def zero_division_handler(request, exc):
    """Handle division by zero (e.g., object at focal point)."""
    return JSONResponse(
        status_code=400,
        content={
            "detail": "Optical calculation error: object may be at focal point or system configuration is invalid"
        },
    )


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": _optics_version,
        "features": {
            "ray_tracing": True,
            "analysis": True,
            "diffraction": True,
            "seidel": True,
            "optimization": True,
            "tolerance": True,
            # False without Numba (Intel Macs): the desktop app warns
            "compiled_trace": _fasttrace.AVAILABLE,
        },
    }


def _frontend_dir() -> Optional[Path]:
    """The built web interface (index.html), if present: KESTROVA_FRONTEND_DIR,
    the bundle of a frozen desktop build, or frontend/dist in the repo."""
    candidates = []
    if os.environ.get("KESTROVA_FRONTEND_DIR"):
        candidates.append(Path(os.environ["KESTROVA_FRONTEND_DIR"]))
    if getattr(sys, "frozen", False):
        candidates.append(Path(getattr(sys, "_MEIPASS", "")) / "frontend")
    candidates.append(Path(__file__).resolve().parents[2] / "frontend" / "dist")
    return next((c for c in candidates if (c / "index.html").is_file()), None)


FRONTEND_DIR = _frontend_dir()


@app.get("/", include_in_schema=False)
async def root():
    """The web interface when it is built, otherwise the API information."""
    if FRONTEND_DIR is not None:
        return FileResponse(FRONTEND_DIR / "index.html")
    return await api_info()


@app.get("/api")
async def api_info():
    """API information."""
    return {
        "name": "Kestrova API",
        "version": _optics_version,
        "description": "A local-first optical design and ray-tracing engine.",
        "endpoints": {
            "GET /api/system/default": "Get the default optical system",
            "POST /api/trace": "Trace rays through an optical system",
            "POST /api/analyze": "Analyze an optical system",
            "POST /api/lens/resolve": "Apply solves and pickups to a lens",
            "POST /api/lens/optimize": "Optimize a lens (damped least squares)",
            "POST /api/lens/tolerance": "Tolerance a lens",
            "POST /api/lens/report": "The lens design report",
            "POST /api/analyze/aberration": "Analyze chromatic aberration",
            "POST /api/validate": "Validate an optical system",
            "GET /api/systems": "List saved projects",
            "POST /api/systems": "Save a project",
            "GET /api/systems/{id}": "Load a saved project",
            "DELETE /api/systems/{id}": "Delete a saved project",
            "POST /api/ai/interpret": "Interpret a natural-language prompt",
            "POST /api/ai/command": "Execute a structured AI command",
        },
    }


@app.get("/api/system/default", response_model=SystemResponse)
async def get_default_system():
    """
    Get the default two-lens optical system.

    Returns a simple two-lens relay system that can be used as a
    starting point for optical design.
    """
    system = create_default_system()
    warnings = validate_system(system)
    return SystemResponse(system=system, warnings=warnings)


@app.get("/api/presets")
async def get_presets_list():
    """
    Get a list of preset optical systems.

    Returns metadata for all available preset systems without the full
    system data. Use GET /api/presets/{id} to get a specific preset.
    """
    from optics.presets import get_presets

    presets = get_presets()
    # Return metadata only (without full system JSON)
    return [
        {
            "id": p["id"],
            "name": p["name"],
            "description": p["description"],
            "category": p["category"],
        }
        for p in presets
    ]


@app.get("/api/presets/{preset_id}")
async def get_preset(preset_id: str):
    """
    Get a specific preset optical system by ID.

    Returns the full optical system for the requested preset.
    """
    from optics.presets import get_preset_by_id

    preset = get_preset_by_id(preset_id)
    if preset is None:
        raise HTTPException(status_code=404, detail=f"Preset '{preset_id}' not found")
    warnings = validate_system(preset["system"])
    return {
        "id": preset["id"],
        "name": preset["name"],
        "description": preset["description"],
        "category": preset["category"],
        "system": preset["system"],
        "warnings": warnings,
    }


@app.post("/api/trace", response_model=RayTraceResult)
def trace_rays(request: TraceRequest):
    """
    Trace rays through an optical system.

    Accepts an optical system and returns the ray paths, image position,
    and image height.

    Args:
        request: Contains the optical system and optional ray tracing settings.

    Returns:
        RayTraceResult with ray paths and image information.
    """
    result = trace_system(
        request.system,
        num_rays=request.num_rays,
        aperture_fraction=request.aperture_fraction,
    )
    return result


@app.post("/api/analyze", response_model=AnalysisResult)
def analyze(request: AnalyzeRequest):
    """
    Analyze an optical system.

    Accepts an optical system and returns the effective focal length,
    magnification, F-number, numerical aperture, RMS spot radius,
    and other optical properties.

    Args:
        request: Contains the optical system and optional analysis settings.

    Returns:
        AnalysisResult with all calculated optical properties.
    """
    result = analyze_system(
        request.system,
        num_rays=request.num_rays,
        aperture_fraction=request.aperture_fraction,
    )
    return result


@app.post("/api/analyze/aberration")
def analyze_aberration(request: AberrationRequest):
    """
    Analyze chromatic aberration of an optical system.

    Computes image position and height at multiple wavelengths and
    returns the longitudinal and lateral chromatic aberration.

    Args:
        request: Contains the optical system and optional wavelengths.

    Returns:
        Dict with wavelengths, image_positions, image_heights, lca, tca.
    """
    result = chromatic_aberration_analysis(
        request.system,
        wavelengths=request.wavelengths,
    )
    return result


def _make_serializable(obj):
    """JSON-safe copy of an analysis result (see _json_safe)."""
    return _json_safe(obj)


@app.post("/api/analyze/diffraction")
def analyze_diffraction(request: AnalyzeRequest):
    """
    Run diffraction analysis (PSF, MTF, OTF, Airy disk) on a system.

    Computes diffraction-based performance metrics including the Airy disk
    radius, point spread function, encircled energy, modulation transfer
    function, optical transfer function, and diffraction-limited assessment.

    Args:
        request: Contains the optical system.

    Returns:
        Dict with psf, encircled_energy, mtf, otf, airy_disk_radius,
        and diffraction_limited assessment.
    """
    result = run_diffraction(
        request.system,
        wavelength=request.system.analysis_settings.wavelength,
    )
    # Convert complex OTF to magnitude/phase for JSON serialization
    if "otf" in result and "otf" in result["otf"]:
        otf_complex = result["otf"]["otf"]
        result["otf"]["otf_mag"] = (
            [abs(v) for v in otf_complex]
            if not isinstance(otf_complex[0], complex)
            else [abs(v) for v in otf_complex]
        )
        result["otf"]["otf_phase"] = [0.0] * len(
            otf_complex
        )  # aberration-free => zero phase
        del result["otf"]["otf"]  # remove complex array
    return _make_serializable(result)


@app.post("/api/analyze/seidel")
def analyze_seidel(request: AnalyzeRequest):
    """
    Run Seidel (third-order) monochromatic aberration analysis.

    Measures the five Seidel aberrations using real (exact Snell's law)
    ray tracing: spherical aberration, coma, astigmatism, field curvature,
    and distortion.

    Args:
        request: Contains the optical system.

    Returns:
        Dict with spherical_aberration, coma, astigmatism, field_curvature,
        distortion, paraxial_image_position, and paraxial_image_height.
    """
    result = run_seidel(request.system)
    return result


@app.post("/api/analyze/ray-fan")
def analyze_ray_fan(request: FieldAnalysisRequest):
    """
    Real-ray tangential and sagittal ray fans at the system image plane.

    Returns transverse ray errors relative to the chief ray (meters, null
    for vignetted rays) against normalised pupil coordinate, plus the full
    field extent the ``field_fraction`` refers to.
    """
    require_finite_image(request.system)
    result = run_ray_fan(request.system, request.num_rays, request.field_fraction)
    result.update(field_extent(request.system))
    return _make_serializable(result)


@app.post("/api/analyze/opd-fan")
def analyze_opd_fan(request: FieldAnalysisRequest):
    """
    Optical path difference along the tangential and sagittal pupil axes at
    the system image plane (meters), with the 2D-pupil RMS, peak-to-valley
    and Strehl ratio.
    """
    require_finite_image(request.system)
    result = run_opd_fan(request.system, request.num_rays, request.field_fraction)
    result.update(field_extent(request.system))
    return _make_serializable(result)


@app.post("/api/analyze/field-curves")
def analyze_field_curves(request: FieldCurvesRequest):
    """
    Real-ray field curvature and distortion versus field.

    Tangential, sagittal and medial foci are relative to the paraxial image
    (meters, positive in the direction of travel); distortion is a fraction
    of the paraxial image height, or of the f-theta one for a full field of 90
    degrees or more (``distortion_reference``).
    """
    require_finite_image(request.system)
    result = run_field_curves(request.system, request.num_fields)
    result.update(field_extent(request.system))
    return _make_serializable(result)


# ---------------------------------------------------------------------------
# Surface-by-surface prescription (lens data editor model)
# ---------------------------------------------------------------------------
# These work alongside the component-based endpoints: a LensData converts to
# the OpticalSystem every analysis endpoint accepts, and back.

from optics import lens_data as _ld  # noqa: E402
from optics import tolerancing as _tol  # noqa: E402


class LensFromSystemRequest(BaseModel):
    system: OpticalSystem


_CONFIGURATION = Field(
    0, ge=0, description="Configuration (0-based) of a multi-configuration lens"
)


class LensRequest(BaseModel):
    lens: _ld.LensData
    configuration: int = _CONFIGURATION


class LensOptimizeRequest(BaseModel):
    lens: _ld.LensData
    bounds: dict[str, list[float]] = Field(
        default_factory=dict, description='{"<surface>.<parameter>": [low, high]}'
    )
    max_evaluations: int = Field(300, ge=1, le=10000)
    configuration: int = _CONFIGURATION


def _configured(lens: _ld.LensData, k: int) -> _ld.LensData:
    """Configuration k of a lens (the lens itself when it has one)."""
    return _ld.configured(lens, k) if lens.num_configurations > 1 else lens


def _numerical_aperture(nu: float, n: float) -> float:
    """n sin U of a paraxial ray with slope tan U, from nu = n tan U."""
    return n * math.sin(math.atan(nu / n))


def _first_order_summary(system: OpticalSystem) -> dict:
    from optics import raytrace as rt

    fo = rt.first_order(system)
    return {
        "efl": fo.efl,
        "bfl": fo.bfl,
        "f_number": fo.f_number,
        "working_f_number": fo.working_f_number,
        "image_z": fo.image_z,
        "image_height": fo.image_height,
        "ideal_image": fo.ideal_image,
        "magnification": fo.magnification,
        "entrance_pupil_diameter": 2 * fo.entrance_pupil_semi_diameter,
        "image_na": _numerical_aperture(fo.na_image, fo.n_image),
        "object_na": (
            None if fo.object_infinite else _numerical_aperture(fo.na_object, 1.0)
        ),
        "exit_pupil_z": fo.exit_pupil_z,
    }


@app.post("/api/lens/from-system")
def lens_from_system(request: LensFromSystemRequest):
    """Surface-by-surface prescription of a component-based system."""
    return {"lens": _ld.from_system(request.system)}


@app.post("/api/lens/resolve")
def lens_resolve(request: LensRequest):
    """
    Apply pickups and solves, fill automatic semi-diameters, and return the
    resolved prescription with its component-based system (for every other
    analysis endpoint) and its first-order properties.
    """
    resolved = _ld.resolve(request.lens)
    system = _ld.configuration_system(request.lens, request.configuration)
    return {
        "lens": resolved,
        "system": system,
        "first_order": _first_order_summary(system),
        "configuration": request.configuration,
    }


class LensGlobalRequest(BaseModel):
    lens: _ld.LensData
    starts: int = Field(16, ge=1, le=256)
    max_evaluations: int = Field(200, ge=10, le=5000)
    bounds: dict[str, list[float]] = Field(default_factory=dict)
    ranges: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Where starts are drawn: radii as curvatures (1/m)",
    )
    seed: Optional[int] = 0
    keep: int = Field(5, ge=1, le=50)
    workers: int = Field(1, ge=1, le=64, description="Processes running the starts")


@app.post("/api/lens/global-optimize")
def lens_global_optimize(request: LensGlobalRequest):
    """
    Global search: local optimizations from many starting points spread
    over the variables' ranges; the distinct designs that meet every
    constraint, best merit first, each with its first-order data.
    """
    from optics.global_lens import global_optimize

    def pairs(d):
        out = {}
        for key, pair in d.items():
            if len(pair) != 2:
                raise ValueError(f"'{key}' needs [low, high]")
            out[key] = (pair[0], pair[1])
        return out

    result = global_optimize(
        request.lens,
        starts=request.starts,
        max_evaluations=request.max_evaluations,
        bounds=pairs(request.bounds),
        ranges=pairs(request.ranges),
        seed=request.seed,
        keep=request.keep,
        workers=request.workers,
    )
    for s in result["solutions"]:
        s["first_order"] = _first_order_summary(_ld.to_system(s["lens"]))
    return result


class GlassSubstitutionRequest(BaseModel):
    lens: _ld.LensData
    surfaces: Optional[list[int]] = None
    candidates: int = Field(8, ge=1, le=60)
    vendors: Optional[list[str]] = None
    include_inquiry: bool = False
    max_evaluations: int = Field(150, ge=10, le=5000)
    passes: int = Field(2, ge=1, le=10)


@app.post("/api/lens/substitute-glasses")
def lens_substitute_glasses(request: GlassSubstitutionRequest):
    """
    Glass expert: try the nearest catalogue glasses on each glass of the
    lens, re-optimizing with its variables, and keep each substitution that
    lowers the merit (model glasses are always replaced).
    """
    from optics.glass_expert import substitute_glasses

    count = len(request.lens.surfaces)
    for i in request.surfaces or []:
        if not 0 <= i < count:
            raise ValueError(f"Surface {i} does not exist: the lens has {count}")

    result = substitute_glasses(
        request.lens,
        surfaces=request.surfaces,
        candidates=request.candidates,
        vendors=request.vendors,
        include_inquiry=request.include_inquiry,
        max_evaluations=request.max_evaluations,
        passes=request.passes,
    )
    result["system"] = _ld.to_system(result["lens"])
    result["first_order"] = _first_order_summary(result["system"])
    return result


@app.post("/api/lens/merit")
def lens_merit(request: LensRequest):
    """
    The lens's merit function term by term in every configuration: the
    image term (RMS spot in m or RMS wavefront in waves) and each operand's
    value, target, weight and contribution.
    """
    from optics.lens_optimize import merit_report

    return merit_report(request.lens, skip_not_run=True)


@app.post("/api/lens/configurations")
def lens_configurations(request: LensRequest):
    """First-order properties of every configuration of the lens."""
    out = []
    for k in range(request.lens.num_configurations):
        system = _ld.configuration_system(request.lens, k)
        names = request.lens.configuration_names
        out.append(
            {
                "configuration": k,
                "name": names[k] if names else "1",
                "first_order": _first_order_summary(system),
            }
        )
    return {"configurations": out}


@app.post("/api/lens/optimize")
def lens_optimize(request: LensOptimizeRequest):
    """
    Damped least squares over the prescription's variables, minimising the
    transverse ray errors (mean-square spot over fields 0, 0.7, 1 and all
    wavelengths) with solves and pickups held.
    """
    bounds = {}
    for key, pair in request.bounds.items():
        if len(pair) != 2:
            raise ValueError(f"Bound '{key}' needs [low, high]")
        bounds[key] = (pair[0], pair[1])
    result = _ld.optimize(
        request.lens, bounds=bounds, max_evaluations=request.max_evaluations
    )
    from optics.lens_optimize import merit_report

    k = request.configuration
    before = merit_report(request.lens)
    after = merit_report(result["lens"])
    result["merit_report_before"] = before
    result["merit_report"] = after
    # the image term of the shown configuration: RMS spot (m) or wavefront (waves)
    result["rms_spot_before"] = before["configurations"][k]["image_rms"]
    result["rms_spot_after"] = after["configurations"][k]["image_rms"]
    result["image_kind"] = request.lens.merit.kind
    if request.lens.num_configurations > 1:
        result["system"] = _ld.configuration_system(
            result["lens"], request.configuration
        )
    result["first_order"] = _first_order_summary(result["system"])
    return result


_METRIC = Field(
    None,
    description=(
        "What is measured: a merit target, the average or the worst of the "
        "fields, and the limits a build must keep. Default: the RMS wavefront "
        "error over the whole field"
    ),
)


_CONFIGURATIONS = Field(
    None,
    description=(
        'Configurations toleranced together, each with the same errors: "all", or '
        "their numbers (0-based). Default: `configuration` alone"
    ),
)


_WHOLE_FIELD = Field(
    None,
    description=(
        "Also take the field points that the listed ones stand for on the other "
        "sides of the axis. Default: when a compensator tilts or decenters"
    ),
)


class LensToleranceRequest(BaseModel):
    lens: _ld.LensData
    tolerances: Optional[list[_tol.Tolerance]] = Field(
        None, description="Default: optics.tolerancing.default_tolerances"
    )
    compensators: Optional[list[_tol.Compensator]] = Field(
        None, description="Default: back focus, unlimited"
    )
    trials: int = Field(20000, ge=100, le=200000)
    rings: int = Field(6, ge=2, le=16)
    seed: Optional[int] = 0
    rss_budget: Optional[float] = Field(
        None,
        gt=0,
        description="In the metric's units: also return inverse-sensitivity limits",
    )
    configuration: int = _CONFIGURATION
    configurations: Union[Literal["all"], list[int], None] = _CONFIGURATIONS
    metric: Optional[_tol.ToleranceMetric] = _METRIC
    whole_field: Optional[bool] = _WHOLE_FIELD
    check: Optional[int] = Field(
        None,
        ge=0,
        le=200,
        description=(
            "Builds traced exactly to compare the estimate with. Default: 20, and "
            "none for the RMS wavefront without limits"
        ),
    )


class LensMonteCarloRequest(BaseModel):
    lens: _ld.LensData
    tolerances: Optional[list[_tol.Tolerance]] = None
    compensators: Optional[list[_tol.Compensator]] = None
    trials: int = Field(50, ge=1, le=500)
    rings: int = Field(6, ge=2, le=16)
    seed: Optional[int] = 0
    configuration: int = _CONFIGURATION
    configurations: Union[Literal["all"], list[int], None] = _CONFIGURATIONS
    metric: Optional[_tol.ToleranceMetric] = _METRIC
    whole_field: Optional[bool] = _WHOLE_FIELD


def _toleranced(request: LensToleranceRequest | LensMonteCarloRequest) -> dict:
    """The tolerances and configurations of a request."""
    positions = request.configurations
    if positions is None:
        positions = [request.configuration]
    tolerances = request.tolerances
    if not tolerances:
        # the elements are the same in every configuration
        first = positions[0] if positions and positions != "all" else 0
        tolerances = _tol.default_tolerances(_configured(request.lens, first))
    return {
        "tolerances": tolerances,
        "compensators": request.compensators,
        "configurations": positions,
        "whole_field": request.whole_field,
    }


class LensToleranceDefaultsRequest(LensRequest):
    irregularity: Optional[float] = Field(
        None,
        gt=0,
        description="Also an astigmatic irregularity (DFA) of this many fringes "
        "on every surface of glass and every mirror",
    )
    symmetric_irregularity: Optional[float] = Field(
        None, gt=0, description="The same, rotationally symmetric (DFS)"
    )


@app.post("/api/lens/tolerance/defaults")
def lens_tolerance_defaults(request: LensToleranceDefaultsRequest):
    """A starting tolerance set for every element (edit before use). Surface
    irregularity is in it only when asked for."""
    lens = _configured(request.lens, request.configuration)
    return {
        "tolerances": _tol.default_tolerances(
            lens,
            irregularity=request.irregularity,
            symmetric_irregularity=request.symmetric_irregularity,
        )
    }


@app.post("/api/lens/tolerance")
def lens_tolerance(request: LensToleranceRequest):
    """
    Fast tolerancing (Code V TOR style): sensitivity of a metric (the RMS
    wavefront error in waves, or any merit target) to each tolerance at its
    limits with compensators, and the predicted distribution over random
    builds, with the share of them within the metric's limits.

    With several `configurations` one build has the same errors in each; the
    result has the analysis of each (`positions`) and of the lens as a whole,
    which is as good as its worst configuration and passes only if all do.
    """
    a = _tol.analyze(
        request.lens,
        **_toleranced(request),
        trials=request.trials,
        rings=request.rings,
        seed=request.seed,
        metric=request.metric,
        check=request.check,
        workers=None,
    )
    out = a.to_dict()
    if request.rss_budget is not None:
        out["inverse_limits"] = _tol.inverse_limits(a, request.rss_budget)
    return out


@app.post("/api/lens/tolerance/monte-carlo")
def lens_tolerance_monte_carlo(request: LensMonteCarloRequest):
    """Exact Monte Carlo: every trial traced and its compensators re-optimized.
    Builds that cannot be measured are counted, and do not pass."""
    return _tol.monte_carlo(
        request.lens,
        **_toleranced(request),
        trials=request.trials,
        rings=request.rings,
        seed=request.seed,
        metric=request.metric,
        workers=None,
    )


class SnapGlassesRequest(BaseModel):
    lens: _ld.LensData
    vendors: Optional[list[str]] = Field(
        None, description="Default: SCHOTT, OHARA, HOYA, CDGM"
    )
    include_inquiry: bool = False


@app.post("/api/lens/constraints")
def lens_constraints(request: LensRequest):
    """Each constraint of the lens with its current value and whether it is met."""
    from optics.lens_optimize import evaluate_constraints

    report = evaluate_constraints(request.lens, skip_not_run=True)
    return {"constraints": report}


@app.post("/api/lens/snap-glasses")
def lens_snap_glasses(request: SnapGlassesRequest):
    """
    Replace every model glass (MODEL:<nd>:<vd>) by the nearest catalog glass
    (0.01 in nd counts as 1 in Vd; SCHOTT inquiry glasses skipped unless
    asked). Re-optimize afterwards.
    """
    from optics.lens_optimize import snap_glasses

    lens, subs = snap_glasses(request.lens, request.vendors, request.include_inquiry)
    return {"lens": lens, "substitutions": subs}


# ---------------------------------------------------------------------------
# Field table analyses
# ---------------------------------------------------------------------------


class FieldsRequest(BaseModel):
    system: OpticalSystem
    rings: int = Field(6, ge=1, le=20)


class FieldMtfRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0)
    frequencies: Optional[list[float]] = Field(None, description="cycles/mm")
    grid: int = Field(64, ge=16, le=256)


@app.post("/api/analyze/fields")
def analyze_fields(request: FieldsRequest):
    """
    Per-field results for the system's field table (or the default 0, 0.7
    and 1 of the object height): real chief ray and paraxial image position,
    distortion, wavelength-weighted RMS spot and centroid, vignetting, and
    the field-weighted RMS spot.
    """
    from optics.fields import field_summary

    return field_summary(request.system, rings=request.rings)


@app.post("/api/analyze/field-mtf")
def analyze_field_mtf(request: FieldMtfRequest):
    """Wavelength-weighted diffraction MTF of one field point, tangential
    along its image direction and sagittal across it."""
    from optics.fields import field_mtf

    return field_mtf(request.system, request.field, request.frequencies, request.grid)


class MtfRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0, description="Field-table entry")
    frequencies_mm: Optional[list[float]] = Field(
        None, description="cycles/mm (default: 41 up to the cutoff)"
    )
    method: Literal["auto", "fft", "hopkins"] = "auto"
    grid: int = Field(64, ge=16, le=256, description="FFT pupil grid")
    quadrature: Optional[int] = Field(
        None,
        ge=8,
        le=256,
        description="Hopkins nodes per axis (default: from the wavefront)",
    )


class ThroughFocusRequest(BaseModel):
    system: OpticalSystem
    frequency_mm: float = Field(..., gt=0)
    field: int = Field(0, ge=0)
    defocus_min_mm: Optional[float] = None
    defocus_max_mm: Optional[float] = None
    points: int = Field(21, ge=3, le=101)
    method: Literal["auto", "fft", "hopkins"] = "auto"


class MtfVsFieldRequest(BaseModel):
    system: OpticalSystem
    frequencies_mm: list[float] = Field(default_factory=lambda: [10.0, 30.0, 50.0])
    points: int = Field(11, ge=2, le=41)
    method: Literal["auto", "fft", "hopkins"] = "auto"


@app.post("/api/analyze/mtf")
def analyze_mtf(request: MtfRequest):
    """
    Wavelength-weighted diffraction MTF of one field-table entry,
    tangential and sagittal, with the diffraction limit. ``method`` "fft"
    autocorrelates the sampled pupil; "hopkins" integrates the pupil overlap
    directly; "auto" is Hopkins, or the FFT where surfaces block rays. The
    result's ``method`` is the one used, and ``resolved`` is false when the
    wavefront is too steep for it.
    """
    from optics.mtf_analysis import mtf_curves

    return mtf_curves(
        request.system,
        request.field,
        request.frequencies_mm,
        request.method,
        request.grid,
        request.quadrature,
    )


@app.post("/api/analyze/through-focus-mtf")
def analyze_through_focus_mtf(request: ThroughFocusRequest):
    """Wavelength-weighted MTF at one frequency against image-plane position
    (default +-4 lambda N'^2), with the best focus."""
    from optics.mtf_analysis import through_focus_mtf as tf_mtf

    rng = None
    if request.defocus_min_mm is not None and request.defocus_max_mm is not None:
        rng = (request.defocus_min_mm * 1e-3, request.defocus_max_mm * 1e-3)
    return tf_mtf(
        request.system,
        request.frequency_mm,
        request.field,
        rng,
        request.points,
        request.method,
    )


@app.post("/api/analyze/mtf-vs-field")
def analyze_mtf_vs_field(request: MtfVsFieldRequest):
    """Wavelength-weighted tangential and sagittal MTF at each frequency
    from the axis to the largest field (vignetting from the field table)."""
    from optics.mtf_analysis import mtf_vs_field

    return mtf_vs_field(
        request.system, request.frequencies_mm, request.points, request.method
    )


class FieldPsfRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0)
    grid: int = Field(64, ge=16, le=256, description="Pupil grid")
    image_size: int = Field(65, ge=17, le=257)
    extent_airy: Optional[float] = Field(
        None, gt=0, le=100, description="View half-width in Airy radii (default: fits)"
    )


class FieldPlotsRequest(BaseModel):
    system: OpticalSystem
    points: int = Field(11, ge=2, le=41)


@app.post("/api/analyze/psf")
def analyze_psf(request: FieldPsfRequest):
    """Wavelength-weighted diffraction PSF of one field-table entry with
    encircled and ensquared energy and the diffraction-limited encircled
    energy."""
    from optics.image_quality import field_psf

    return field_psf(
        request.system,
        request.field,
        request.grid,
        image_size=request.image_size,
        extent_airy=request.extent_airy,
    )


class HuygensMtfRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0, description="Field-table entry")
    frequencies_mm: Optional[list[float]] = Field(
        None,
        max_length=1001,
        description="cycles/mm in the image surface (default: 41 up to the cutoff)",
    )
    image_radius_mm: Optional[float] = Field(
        None, description="Radius of a curved image surface (default: flat)"
    )


class HuygensPsfRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0)
    image_size: int = Field(65, ge=17, le=257)
    half_width_mm: Optional[float] = Field(
        None, gt=0, description="View to each side of the chief ray (default: fits)"
    )
    image_radius_mm: Optional[float] = Field(
        None, description="Radius of a curved image surface (default: flat)"
    )


@app.post("/api/analyze/huygens-mtf")
def analyze_huygens_mtf(request: HuygensMtfRequest):
    """
    Wavelength-weighted Huygens MTF of one field-table entry: the transform of
    the PSF that the rays' wavelets make on the image surface itself, tilted or
    curved as it may be, at any aperture. ``error`` estimates its largest error,
    ``warnings`` says in words what limits it, and ``pupil_method`` how far the
    MTF of ``/api/analyze/mtf`` lies from it.
    """
    from optics.huygens import huygens_mtf

    return huygens_mtf(
        request.system, request.field, request.frequencies_mm, request.image_radius_mm
    )


@app.post("/api/analyze/huygens-psf")
def analyze_huygens_psf(request: HuygensPsfRequest):
    """Wavelength-weighted Huygens PSF of one field-table entry on the image
    surface, with encircled and ensquared energy, Strehl ratios, an estimate
    of its error and warnings."""
    from optics.huygens import huygens_psf

    return huygens_psf(
        request.system,
        request.field,
        request.image_size,
        request.half_width_mm,
        request.image_radius_mm,
    )


class LineSpreadRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0)
    points: Optional[int] = Field(
        None, ge=11, le=2001, description="Positions (default: enough for the fringes)"
    )
    half_width_mm: Optional[float] = Field(
        None, gt=0, description="View to each side of the chief ray (default: fits)"
    )
    method: Literal["auto", "fft", "hopkins"] = "auto"


@app.post("/api/analyze/line-spread")
def analyze_line_spread(request: LineSpreadRequest):
    """
    Wavelength-weighted tangential and sagittal line spread of one
    field-table entry (1/mm, unit area) with that of the diffraction limit,
    the edge spreads and the full widths at half maximum. The Fourier
    transform of the line spread is the OTF, its modulus the MTF of
    ``/api/analyze/mtf``. ``resolved`` is false when the aberrations are too
    large for a diffraction calculation: the spreads are then those of rays
    (``method`` "geometric").
    """
    from optics.line_spread import line_spread

    return line_spread(
        request.system,
        request.field,
        request.points,
        request.half_width_mm,
        request.method,
    )


class PolarizationRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0)
    wavelength: Optional[float] = None
    grid: int = Field(21, ge=3, le=101)


@app.post("/api/analyze/polarization")
def analyze_polarization(request: PolarizationRequest):
    """
    Polarization ray trace at one field: pupil maps of the
    polarization-averaged transmittance, diattenuation and retardance (rad;
    NaN outside the pupil, as null), and the pupil-averaged transmittance at
    each wavelength.
    """
    import math as _math

    from optics.polarization_trace import pupil_map, transmittance

    m = pupil_map(request.system, request.field, request.wavelength, request.grid)
    summary = transmittance(request.system, request.field)

    def grid(a):
        return [[None if _math.isnan(v) else float(v) for v in row] for row in a]

    return {
        "pupil": m["pupil"].tolist(),
        "field": m["field"],
        "wavelength": m["wavelength"],
        "transmittance": grid(m["transmittance"]),
        "diattenuation": grid(m["diattenuation"]),
        "retardance": grid(m["retardance"]),
        "summary": summary,
    }


class EnvironmentRequest(BaseModel):
    lens: _ld.LensData
    temperatures: list[float] = Field(default_factory=lambda: [-20.0, 20.0, 60.0])
    pressure: float = Field(101325.0, ge=0.0)
    mount_cte: Optional[float] = Field(
        None, description="Housing CTE (1e-6/K) for the air spaces; None = rigid"
    )
    configuration: int = Field(0, ge=0)
    system_at: Optional[float] = Field(
        None, description="Also return the traced system at this temperature"
    )


@app.post("/api/lens/environment")
def lens_environment(request: EnvironmentRequest):
    """
    Temperature and pressure analysis of the prescription: at each
    temperature, the EFL, BFL, focus shift from the image plane, RMS
    wavefront and quarter-wave depth of focus (glass dn/dT and CTE, air
    index, optional housing expansion).
    """
    from optics.environment import environment_system, environment_table

    out: dict = {
        "rows": environment_table(
            request.lens,
            request.temperatures,
            request.pressure,
            request.mount_cte,
            request.configuration,
        )
    }
    if request.system_at is not None:
        out["system"] = environment_system(
            request.lens,
            request.system_at,
            request.pressure,
            request.mount_cte,
            request.configuration,
        )
    return out


class GhostTraceRequest(BaseModel):
    system: OpticalSystem
    field: int = Field(0, ge=0)
    wavelength: Optional[float] = None
    rings: int = Field(6, ge=2, le=16)
    top: Optional[int] = Field(None, ge=1)


@app.post("/api/analyze/ghost-trace")
def analyze_ghost_trace(request: GhostTraceRequest):
    """Every double-reflection ghost of the prescription at one field,
    traced exactly, with coating or Fresnel reflectances; brightest first."""
    from optics.ghost_trace import ghost_analysis

    return ghost_analysis(
        request.system,
        request.field,
        request.wavelength,
        request.rings,
        request.top,
    )


class BeamRequest(BaseModel):
    system: OpticalSystem
    waist_radius: float = Field(..., gt=0, description="Input 1/e^2 waist radius (m)")
    waist_distance: float = Field(
        0.0, description="Input waist in front of the first surface (m)"
    )
    wavelength: Optional[float] = None
    m2: float = Field(1.0, ge=1.0)


@app.post("/api/analyze/gaussian-beam")
def analyze_gaussian_beam(request: BeamRequest):
    """Paraxial Gaussian beam through the system (ABCD of the prescription):
    output waist size and position, beam radius at the image plane."""
    from optics.beam_lens import beam_through

    return beam_through(
        request.system,
        request.waist_radius,
        request.waist_distance,
        request.wavelength,
        request.m2,
    )


class LensReportRequest(BaseModel):
    lens: _ld.LensData
    configuration: int = _CONFIGURATION
    title: Optional[str] = None
    author: str = ""
    mtf: bool = True
    tolerances: bool = True
    trials: int = Field(2000, ge=100, le=100000)
    drawings: bool = True
    plots: bool = Field(
        True, description="Line spreads, distortion grid and beam footprints"
    )


@app.post("/api/lens/report")
def lens_report(request: LensReportRequest):
    """
    Design report of the prescription as one self-contained HTML page
    (system data, first order, prescription, field performance, MTF, line
    spreads, distortion grid, beam footprints, Seidel sums, tolerance budget, ISO 10110 element drawings), laid out
    for printing to PDF.
    """
    from optics.lens_report import lens_report_html

    html = lens_report_html(
        request.lens,
        title=request.title,
        configuration=request.configuration,
        mtf=request.mtf,
        tolerances=request.tolerances,
        trials=request.trials,
        drawings=request.drawings,
        author=request.author,
        plots=request.plots,
    )
    return {"html": html}


class LensDrawingsRequest(BaseModel):
    lens: _ld.LensData
    configuration: int = _CONFIGURATION
    tolerances: Optional[list[_tol.Tolerance]] = Field(
        None, description="Default: optics.tolerancing.default_tolerances"
    )
    edge_margin: float = Field(1e-3, ge=0, description="Outer minus clear diameter (m)")
    notes: dict[str, str] = Field(
        default_factory=dict,
        description='Codes the design does not set: "0/", "1/", "2/", "5/", "irregularity"',
    )


@app.post("/api/lens/drawings")
def lens_drawings(request: LensDrawingsRequest):
    """ISO 10110 element drawings: per glass element an SVG cross-section
    and the surface and material data table."""
    from optics.io.element_drawing import element_drawings

    return {
        "drawings": element_drawings(
            _configured(request.lens, request.configuration),
            request.tolerances,
            request.edge_margin,
            request.notes,
        )
    }


def _check_local(request: Request) -> None:
    """
    What runs code, or lets code run, answers only this computer: the client
    must be on the loopback interface, and the Host header and any Origin
    loopback names. (:class:`RefuseOtherSites` has refused the pages of other
    web sites, on this computer too.)
    """
    if os.environ.get("KESTROVA_DISABLE_SCRIPTING"):
        raise HTTPException(status_code=403, detail="Scripting is disabled")
    client = request.client.host if request.client else ""
    if client not in _LOOPBACK and client != "testclient":
        raise HTTPException(status_code=403, detail="Code runs only from this computer")
    host = _hostname(request.headers.get("host", ""))
    if host not in _LOOPBACK and host != "testserver":
        raise HTTPException(status_code=403, detail="Code runs only from this computer")
    origin = request.headers.get("origin")
    if origin is not None and _hostname(origin) not in _LOOPBACK:
        raise HTTPException(
            status_code=403, detail="Code runs only from Kestrova itself"
        )


class PythonTargetsRequest(BaseModel):
    targets: list[_ld.PythonTarget] = Field(..., max_length=200)


def _python_target_status(target: _ld.PythonTarget) -> dict:
    from optics import python_targets as pt

    return {
        "name": target.name,
        "approved": pt.is_approved(target.code),
        "problem": pt.problem(target.code),
    }


@app.post("/api/python-targets/status")
def python_targets_status(request: PythonTargetsRequest):
    """Whether the user has approved each Python target's code on this
    computer, and why code cannot be approved ("problem"). Runs nothing."""
    return {"targets": [_python_target_status(t) for t in request.targets]}


@app.post("/api/python-targets/approve")
def python_target_approve(target: _ld.PythonTarget, http: Request):
    """
    Let exactly this code run on this computer. For the user's own click on
    a button beside the code, and nothing else. Accepted only from this
    computer's own pages. Checks the syntax; runs nothing.
    """
    from optics import python_targets as pt

    _check_local(http)
    pt.approve(target.code)
    return _python_target_status(target)


@app.post("/api/python-targets/withdraw")
def python_target_withdraw(target: _ld.PythonTarget, http: Request):
    """Take back the approval of this code."""
    from optics import python_targets as pt

    _check_local(http)
    pt.withdraw(target.code)
    return _python_target_status(target)


class ScriptRequest(BaseModel):
    code: str = Field(..., max_length=200_000)
    lens: Optional[_ld.LensData] = Field(
        None, description="Available to the script as `lens` (a kestrova.Lens)"
    )
    timeout: float = Field(120.0, gt=0, le=3600)


@app.post("/api/script/run")
def script_run(request: ScriptRequest, http: Request):
    """
    Run a Python script with the kestrova scripting API (``ks``, ``np``
    and ``lens``) in its own process. Returns the printed output, the
    traceback on error and the resulting lens when ``lens`` is a Lens.
    Accepted only from this computer's own pages.
    """
    from kestrova.runner import run_script

    _check_local(http)
    lens = request.lens.model_dump(mode="json") if request.lens is not None else None
    return run_script(request.code, lens, request.timeout)


@app.get("/api/script/reference")
async def script_reference():
    """The scripting API: name, signature and summary of each call."""
    from kestrova.runner import api_reference

    return {"reference": api_reference()}


class LensLayoutRequest(BaseModel):
    lens: _ld.LensData
    configuration: int = _CONFIGURATION
    rays: int = Field(7, ge=2, le=41, description="Rays per field across the pupil")
    pupil: Literal["fan", "ring"] = Field(
        "fan", description="fan: the meridional fan (2D); ring: the marginal ring (3D)"
    )
    wavelength: Optional[float] = None


@app.post("/api/lens/layout")
def lens_layout_view(request: LensLayoutRequest):
    """Element outlines (meridional section, m) and exact rays per field
    (3D points through every surface) for the 2D and 3D layout views."""
    from optics.lens_layout import lens_layout

    return lens_layout(
        request.lens,
        request.configuration,
        request.rays,
        request.pupil,
        request.wavelength,
    )


@app.post("/api/analyze/field-plots")
def analyze_field_plots(request: FieldPlotsRequest):
    """Distortion, F-theta distortion (object at infinity), lateral colour
    per wavelength and relative illumination against field."""
    from optics.image_quality import field_plots

    return field_plots(request.system, request.points)


class DistortionGridRequest(BaseModel):
    system: OpticalSystem
    points: int = Field(11, ge=2, le=41, description="Grid lines each way")
    reference: Literal["paraxial", "f_theta"] = Field(
        "paraxial",
        description="The ideal image: f tan(theta) or f theta. For a full field of "
        "90 degrees or more, which has no paraxial image, always f theta",
    )
    wavelength: Optional[float] = Field(None, gt=0)


@app.post("/api/analyze/distortion-grid")
def analyze_distortion_grid(request: DistortionGridRequest):
    """Chief-ray image points of a square grid of field points against the
    ideal grid, with the largest distortion, measured as in
    ``/api/analyze/field-plots``."""
    from optics.image_quality import distortion_grid

    return distortion_grid(
        request.system, request.points, request.reference, request.wavelength
    )


class FootprintRequest(BaseModel):
    lens: _ld.LensData
    surface: int = Field(
        ..., ge=0, description="Surface number; the number of surfaces is the image"
    )
    configuration: int = _CONFIGURATION
    fields: Optional[list[int]] = Field(
        None, description="Entries of the field table (default: all)"
    )
    wavelengths: Optional[list[float]] = Field(
        None, max_length=32, description="m (default: the reference wavelength)"
    )
    rings: int = Field(6, ge=2, le=20, description="Rings of rays across the pupil")


@app.post("/api/lens/footprint")
def lens_footprint(request: FootprintRequest):
    """Where the beams of the chosen fields and wavelengths land on a surface
    (m, in its own coordinates), its clear aperture, and what stops the rays
    that do not reach the image."""
    from optics.footprint import footprint

    return footprint(
        request.lens,
        request.surface,
        request.configuration,
        request.fields,
        request.wavelengths,
        request.rings,
    )


class LensExportRequest(BaseModel):
    lens: _ld.LensData
    format: Literal["seq", "zmx", "step", "igs"] = Field(
        ...,
        description="seq: Code V sequence file; zmx: Zemax text lens file; "
        "step / igs: the elements as CAD solids (STEP AP214) or surfaces (IGES)",
    )
    edge_margin: float = Field(
        1e-3, ge=0, description="CAD: outer minus clear diameter of an element (m)"
    )
    mirror_thickness: Optional[float] = Field(
        None, gt=0, description="CAD: mirror substrate thickness (default D/8)"
    )


@app.post("/api/lens/import")
def lens_import(file: UploadFile = File(...)):
    """
    Read a Code V (.seq) or Zemax (.zmx, text) lens file into a lens
    prescription. ``warnings`` lists what the file contains that was not
    interpreted.
    """
    from optics.io.lensfile import read_lens_file

    from optics.io.lensfile import decode_lens_file

    raw = file.file.read()
    text = decode_lens_file(raw)  # OpticStudio saves UTF-16
    try:
        result = read_lens_file(text, file.filename or "")
        return {"lens": result.lens, "warnings": result.warnings}
    except (ValueError, KeyError, IndexError) as e:
        raise HTTPException(status_code=400, detail=f"Could not read the file: {e}")


def _glass_catalog(name: str, glasses: dict[str, str]) -> dict:
    from optics.materials import MATERIALS, get_material

    rows = []
    for glass, material in glasses.items():
        m = get_material(material)
        limits = m.dispersion.range_um if m.dispersion is not None else None
        rows.append(
            {
                "name": glass,
                "material": material,
                "nd": m.nd,
                "vd": m.vd,
                "range_um": limits,
                # typing just the name gives Kestrova's own glass
                "built_in": glass in MATERIALS,
            }
        )
    return {"name": name, "glasses": rows}


@app.get("/api/glass-catalogs")
def glass_catalogs():
    """The user's imported glass catalogs. A surface's material may be a
    glass's ``name``, ``name_CATALOG``, or its self-contained ``material``."""
    from optics import glass_library

    return {
        "catalogs": [
            _glass_catalog(name, glasses)
            for name, glasses in glass_library.catalogs().items()
        ]
    }


@app.post("/api/glass-catalogs")
def glass_catalog_import(file: UploadFile = File(...)):
    """Import an AGF glass catalog, replacing one of the same name.
    ``warnings`` lists the glasses that could not be read."""
    from optics import glass_library

    try:
        name, warnings = glass_library.import_catalog(
            file.filename or "", file.file.read()
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Could not read the file: {e}")
    catalog = _glass_catalog(name, glass_library.catalogs()[name])
    return {**catalog, "warnings": warnings}


@app.delete("/api/glass-catalogs/{name}")
def glass_catalog_remove(name: str):
    """Remove an imported catalog. Designs that use its glasses keep them."""
    from optics import glass_library

    if not glass_library.remove_catalog(name):
        raise HTTPException(status_code=404, detail=f"No glass catalog '{name}'")
    return {"removed": name}


def _sample_info(ref) -> dict:
    return {
        "id": ref.id,
        "name": ref.name,
        "description": ref.description,
        "citation": ref.citation,
        "url": ref.url,
        "notes": ref.notes,
    }


@app.get("/api/lens/samples")
async def lens_samples():
    """The reference lenses (published designs the engine is validated
    against), without their prescriptions."""
    from optics.reference_lenses import REFERENCE_LENSES

    return [_sample_info(r) for r in REFERENCE_LENSES]


@app.get("/api/lens/samples/{sample_id}")
async def lens_sample(sample_id: str):
    """One reference lens with its prescription (``lens``)."""
    from optics.reference_lenses import get_reference

    ref = get_reference(sample_id)
    if ref is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found")
    return {**_sample_info(ref), "lens": ref.build()}


@app.post("/api/lens/export")
def lens_export(request: LensExportRequest):
    """A Code V or Zemax lens file of the prescription, or its elements as
    STEP solids / IGES surfaces: ``content`` (text), a suggested
    ``filename`` and ``warnings`` (solves and pickups written as plain
    values; elements CAD export cannot represent)."""
    from optics.io.cad_export import write_iges, write_step
    from optics.io.lensfile import write_codev, write_zemax

    if request.format in ("step", "igs"):
        cad = write_step if request.format == "step" else write_iges
        content, warnings = cad(
            request.lens, request.edge_margin, request.mirror_thickness
        )
    else:
        write = write_codev if request.format == "seq" else write_zemax
        content, warnings = write(request.lens)
    stem = (
        "".join(
            ch if ch.isalnum() or ch in "-_" else "_"
            for ch in (request.lens.name or "lens")
        ).strip("_")
        or "lens"
    )
    return {
        "filename": f"{stem}.{request.format}",
        "content": content,
        "warnings": warnings,
    }


@app.post("/api/validate", response_model=SystemResponse)
def validate(system: OpticalSystem):
    """
    Validate an optical system.

    Checks for common issues such as overlapping components,
    objects after the first lens, and zero focal lengths.

    Args:
        system: The optical system to validate.

    Returns:
        SystemResponse with the system and a list of warnings.
    """
    warnings = validate_system(system)
    return SystemResponse(system=system, warnings=warnings)


# ---------------------------------------------------------------------------
# Persistence Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/systems", response_model=list[SystemMetadata])
async def list_saved_systems():
    """
    List all saved optical system projects.

    Returns metadata (id, name, timestamps) for each saved system,
    ordered by most recently updated first.
    """
    return db_list_systems()


@app.post("/api/systems", response_model=SystemMetadata)
async def save_system(request: SaveSystemRequest):
    """
    Save a project to the database: the system and, if sent, the lens.

    If a project with the same name already exists, it is updated.

    Args:
        request: The project name, the optical system and optionally the lens.

    Returns:
        Metadata for the saved system.
    """
    from optics.io import project

    system_json = request.system.model_dump_json()
    # the lens is stored as a versioned project document (PROJECT_FORMAT.md)
    lens_json = project.dumps(request.lens) if request.lens else None
    system_id = db_save_system(request.name, system_json, lens_json=lens_json)
    saved = db_get_system(system_id)
    return SystemMetadata(
        id=saved["id"],
        name=saved["name"],
        created_at=saved["created_at"],
        updated_at=saved["updated_at"],
    )


@app.get("/api/systems/{system_id}", response_model=SavedSystemResponse)
async def load_system(system_id: int):
    """
    Load a saved optical system project by id.

    Args:
        system_id: The id of the saved system.

    Returns:
        The saved system including its JSON representation.

    Raises:
        HTTPException: If the system id does not exist.
    """
    from optics.io import project

    saved = db_get_system(system_id)
    if saved is None:
        raise HTTPException(status_code=404, detail=f"System {system_id} not found.")
    if saved["lens_json"] is not None:
        # stored as a project document of any version up to the current
        # one; returned as the lens itself, upgraded
        lens = project.loads(saved["lens_json"])
        saved = {**saved, "lens_json": lens.model_dump_json()}
    return SavedSystemResponse(**saved)


@app.get("/api/ai/provider")
async def ai_provider():
    """
    Report the current AI interpreter provider configuration.

    Returns whether Ollama is enabled and the model/URL in use.
    """
    return {
        "use_ollama": os.environ.get("OLLAMA_ENABLED", "").lower()
        in ("1", "true", "yes"),
        "model": os.environ.get("OLLAMA_MODEL", "llama3.2"),
        "ollama_url": os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    }


@app.post("/api/ai/interpret", response_model=AIInterpretResponse)
def ai_interpret(request: AIInterpretRequest):
    """
    Interpret a prompt into commands on the lens (see ai/lens_commands.py).

    Uses the rule-based parser, then Ollama if enabled. The commands are
    not executed here; POST each to /api/ai/command.
    """
    provider = LensLLMProvider(
        use_ollama=os.environ.get("OLLAMA_ENABLED", "").lower() in ("1", "true", "yes"),
        model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
    commands = provider.interpret(request.prompt, lens_context(request.lens))
    return AIInterpretResponse(
        commands=commands,
        message=f"Interpreted {len(commands)} command(s).",
    )


@app.post("/api/ai/command", response_model=AICommandResponse)
def ai_command(request: AICommandRequest):
    """
    Execute an AI assistant command on the lens.

    The AI never computes optics: it emits a command (set_parameter,
    vary, optimize, analyze, ...) that the engine validates and applies.
    Returns the resolved lens, its component system, whether the lens
    changed, warnings, any result and a message.
    """
    result = execute_lens_command(request.lens, request.command)
    return AICommandResponse(
        lens=result["lens"],
        system=result["system"],
        changed=result["changed"],
        warnings=result["warnings"],
        result=(_json_safe(result["result"]) if result["result"] is not None else None),
        message=result["message"],
    )


@app.delete("/api/systems/{system_id}")
async def delete_system(system_id: int):
    """
    Delete a saved optical system project by id.

    Args:
        system_id: The id of the saved system.

    Returns:
        A confirmation message.

    Raises:
        HTTPException: If the system id does not exist.
    """
    deleted = db_delete_system(system_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"System {system_id} not found.")
    return {"message": f"System {system_id} deleted."}


# ---------------------------------------------------------------------------
# Advanced Optimization Endpoints
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Throughput & Realism Endpoints (roadmap item 11)
# ---------------------------------------------------------------------------
# Unlike the endpoints above, which mostly work from paraxial quantities or
# reflectances, these drive the real-ray throughput and imaging analyses:
# measured vignetting and relative illumination, bidirectional ghost paths,
# and a full image simulation with a detector model.


class IlluminationRequest(BaseModel):
    """Request body for illumination and vignetting analysis."""

    system: OpticalSystem
    num_fields: int = 11
    num_rays: int = 21
    focus_points: int = 21


@app.post("/api/analyze/illumination")
def analyze_illumination(request: IlluminationRequest):
    """
    Vignetting, relative illumination and MTF across field and focus.

    The vignetting factor is measured by tracing real ray bundles through
    the actual apertures, then combined with the cos^4 obliquity law and
    normalised to 1.0 on axis. The MTF maps are the diffraction MTF (FFT of
    the real-ray pupil function) at the analysis wavelength; for the
    wavelength-weighted MTF over the field table, see /api/analyze/mtf,
    /api/analyze/through-focus-mtf and /api/analyze/mtf-vs-field.

    Args:
        request: Contains the system and the sampling parameters.

    Returns:
        Dict with vignetting, relative illumination and the MTF field and
        focus maps, plus a text summary.
    """
    from optics.illumination import illumination_summary

    try:
        result = illumination_summary(
            request.system,
            num_fields=request.num_fields,
            num_rays=request.num_rays,
            focus_points=request.focus_points,
        )
        return _make_serializable(result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class ImagingRequest(BaseModel):
    """Request body for image simulation."""

    system: OpticalSystem
    target_kind: str = "bars"
    resolution: int = 128
    pixel_pitch: float = 5.0e-6
    field_fraction: float = 0.0
    full_field: bool = False
    with_noise: bool = True
    seed: Optional[int] = None
    include_image: bool = False
    polychromatic: bool = False


@app.post("/api/analyze/imaging")
def analyze_imaging(request: ImagingRequest):
    """
    Simulate the image a test target forms through the real system.

    Applies the aberration and diffraction PSF, the illumination map, radial
    distortion, and the detector model (photon shot noise, dark current, read
    noise, full well and ADC quantisation). The exposure is set by
    normalising the brightest pixel to 80 percent of the full well.

    Args:
        request: Contains the system, the target and the sensor geometry.
            Set ``include_image`` to also return the rendered image.

    Returns:
        Dict with the simulation metadata, the MTF measured from the bar
        chart, image-quality metrics, and optionally ``png_base64``.
    """
    import base64
    from optics.imaging import SensorConfig, encode_png_gray
    from optics.imaging import image_quality_metrics, mtf_from_bar_target
    from optics.imaging import simulate_image as run_simulate

    sensor = SensorConfig(
        resolution=request.resolution, pixel_pitch=request.pixel_pitch
    )
    try:
        simulation = run_simulate(
            request.system,
            sensor=sensor,
            target_kind=request.target_kind,
            field_fraction=request.field_fraction,
            full_field=request.full_field,
            with_noise=request.with_noise,
            seed=request.seed,
            polychromatic=request.polychromatic,
        )
        result = {
            "metadata": simulation.metadata,
            "mtf": mtf_from_bar_target(simulation.ideal, simulation.image),
            "quality": image_quality_metrics(simulation.ideal, simulation.image),
        }
        if request.include_image:
            result["png_base64"] = base64.b64encode(
                encode_png_gray(simulation.image)
            ).decode("ascii")
        return _make_serializable(result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/radiometry/brdf")
async def list_brdf_surfaces():
    """
    List the reference BRDF surfaces available for stray-light work.

    Every entry is anchored to a target total integrated scatter, the
    fraction of incident power the surface removes from the specular beam,
    which is the physically meaningful specification for a surface finish.

    Returns:
        Dict with the surface list and their model parameters.
    """
    from optics.radiometry import BRDF_DATABASE, total_integrated_scatter

    surfaces = []
    for name in sorted(BRDF_DATABASE):
        params = BRDF_DATABASE[name]
        surfaces.append(
            {
                "name": name,
                "model": params.model,
                "source": params.source,
                "target_tis": params.target_tis,
                "total_integrated_scatter": total_integrated_scatter(params),
                "A": params.A,
                "B": params.B,
                "g": params.g,
                "diffuse_fraction": params.diffuse_fraction,
            }
        )
    return _make_serializable({"surfaces": surfaces, "count": len(surfaces)})


# ---------------------------------------------------------------------------
# Import/Export Endpoints
# ---------------------------------------------------------------------------


class ExportRequest(BaseModel):
    """Request body for export operations."""

    system: OpticalSystem
    format: str = "zmx"  # "zmx", "seq", "svg", "bom", "sag", "iso10110"


@app.post("/api/export")
def export_design(request: ExportRequest):
    """
    Export optical design to various formats.

    Supported formats:
    - zmx: Zemax lens data file
    - seq: Code V sequence file
    - svg: 2D lens drawing (SVG)
    - bom: Bill of Materials
    - sag: Sag table
    - iso10110: ISO 10110 optical drawing

    zmx and seq convert the system to its prescription and write it with
    the same writers as /api/lens/export (optics.io.lensfile), so one
    design gives one file whichever endpoint writes it.

    Args:
        request: Contains the system and desired format.

    Returns:
        Exported file content as string, with ``warnings`` for zmx and seq
        (what the format cannot carry).
    """
    if request.format in ("zmx", "seq"):
        from optics.io.lensfile import write_codev, write_zemax

        lens = _ld.from_system(request.system)
        write = write_codev if request.format == "seq" else write_zemax
        content, warnings = write(lens)
        return {
            "format": request.format,
            "content": content,
            "filename": f"design.{request.format}",
            "warnings": warnings,
        }

    from optics.io.drawings import (
        generate_lens_drawing,
        generate_iso10110_drawing,
        generate_sag_table,
    )
    from optics.io.bom import generate_bom

    import tempfile
    import os

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=f".{request.format}", delete=False
        ) as f:
            filepath = f.name

        if request.format == "svg":
            generate_lens_drawing(request.system, filepath, format="svg")
        elif request.format == "bom":
            generate_bom(request.system, filepath, format="text")
        elif request.format == "sag":
            generate_sag_table(request.system, filepath)
        elif request.format == "iso10110":
            generate_iso10110_drawing(request.system, filepath)
        else:
            raise HTTPException(
                status_code=400, detail=f"Unsupported format: {request.format}"
            )

        with open(filepath, "r") as f:
            content = f.read()

        os.unlink(filepath)

        return {
            "format": request.format,
            "content": content,
            "filename": f"design.{request.format}",
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------------
# CAD Import Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/cad/import")
def cad_import(file: UploadFile = File(...)):
    """
    Import a CAD file.

    Supports STL, OBJ, STEP, and IGES formats.

    Args:
        file: CAD file to upload

    Returns:
        Mesh data and statistics.
    """
    from optics.cad import import_cad_file
    from pathlib import Path
    import tempfile

    try:
        # Save the upload to a closed temp file (Windows cannot reopen an
        # open NamedTemporaryFile), import it, and always remove it.
        fd, tmp_path = tempfile.mkstemp(suffix=Path(file.filename or "").suffix)
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(file.file.read())
            mesh = import_cad_file(tmp_path)
        finally:
            os.unlink(tmp_path)

        return {
            "success": True,
            "filename": file.filename,
            "mesh": {
                "name": Path(file.filename or "mesh").stem,
                "num_triangles": mesh.num_triangles,
                "num_vertices": len(
                    {
                        (v.x, v.y, v.z)
                        for t in mesh.triangles
                        for v in (t.v0, t.v1, t.v2)
                    }
                ),
                "bbox_min": (
                    [mesh.bbox_min.x, mesh.bbox_min.y, mesh.bbox_min.z]
                    if mesh.bbox_min
                    else None
                ),
                "bbox_max": (
                    [mesh.bbox_max.x, mesh.bbox_max.y, mesh.bbox_max.z]
                    if mesh.bbox_max
                    else None
                ),
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/cad/formats")
async def cad_formats():
    """
    Get supported CAD formats.

    Returns:
        Dictionary of supported formats and their capabilities.
    """
    from optics.cad import get_supported_formats

    return get_supported_formats()


# ---------------------------------------------------------------------------
# CAD Export Endpoint
# ---------------------------------------------------------------------------


class CADExportRequest(BaseModel):
    """CAD export of a system's element geometry (millimetres)."""

    system: OpticalSystem
    format: str = "stl"  # stl, obj, ply (STEP/IGES are not implemented)
    binary: bool = True  # For STL format


@app.post("/api/cad/export")
def cad_export(request: CADExportRequest):
    """
    Export optical system to CAD format.

    Args:
        request: Export parameters

    Returns:
        Exported file content.
    """
    from optics.cad import export_mesh
    from optics.cad.lens_mesh import system_meshes, merge_meshes
    import tempfile

    try:
        meshes, skipped = system_meshes(request.system)
        if not meshes:
            raise ValueError(
                "No element has physical geometry to export "
                "(ideal thin lenses are skipped)"
            )
        mesh = merge_meshes(meshes)
        fd, path = tempfile.mkstemp(suffix=f".{request.format}")
        os.close(fd)
        try:
            export_mesh(mesh, path, format=request.format)
            with open(path, "rb") as f:
                content = f.read()
        finally:
            os.unlink(path)

        return {
            "success": True,
            "format": request.format,
            "units": "mm",
            "skipped": [{"id": c, "reason": r} for c, r in skipped],
            "content": content.hex(),  # Hex encode for JSON
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# The built web interface's other files (scripts, styles, icons). Mounted
# last, so every API route above takes precedence.
if FRONTEND_DIR is not None:
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
