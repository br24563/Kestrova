"""
The public Python API: the names ``optics`` and ``kestrova`` export.

ROADMAP.md, Decision 18: the component model (``OpticalSystem``) is not
public, so it can be retired after 1.0 without breaking anyone. These tests
hold that, and they fix the lists of public names. A name added or removed
here is a promise made or broken: change the list on purpose, and say so in
CHANGELOG.md.
"""

import dataclasses
import importlib
import inspect
import json
import math
import pickle
import pkgutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

import kestrova as ks
import optics
from kestrova.runner import _execute, api_reference
from optics import lens_data as ld
from optics import models
from optics.materials import refractive_index
from optics.systems import create_default_system

OPTICS_NAMES = """
    AABB AnalysisResult AnalysisSettings BRDFParameters BRDF_DATABASE BSPNode
    BenchmarkResult C_LINE D_LINE F_LINE FieldPoint InterferogramData LensData
    LensSurface Quantity Ray RayPath RayTraceResult RayVector
    SeidelCoefficients SensorConfig SimulationResult SpatialAccelerator
    TEST_TARGETS VignettingResult WavefrontAnalysisResult WavefrontMap
    ZernikeDecomposition airy_disk_radius airy_psf analyze_system apply_matrix
    ascii_preview astigmatism_and_field_curvature back_focal_length
    band_integrated_flux band_integrated_radiance bars_band_rows benchmark_all
    benchmark_ray_tracing blackbody_luminous_efficacy brdf_abg brdf_lambertian
    brdf_value build_system_matrix calculate_paraxial_image_height
    calculate_paraxial_image_position calculate_spot_diagram
    chief_ray_image_angle chromatic_aberration_analysis coma
    compute_seidel_from_wavefront compute_wavefront_map convert cos4_falloff
    diffraction_analysis diffraction_limited_check distortion distortion_curve
    effective_f_number effective_focal_length encircled_energy encode_png_gray
    etendue etendue_from_f_number f_number f_number_from_numerical_aperture
    field_curves field_of_view focal_length from_meters from_radians
    front_focal_length full_wavefront_analysis generate_rays get_brdf
    get_parameter half_angle_from_na illuminance_from_flux
    illumination_summary image_distance image_height_at_wavelength
    image_irradiance_from_object image_position_at_wavelength
    image_quality_metrics image_statistics irradiance_from_flux is_angle_unit
    is_length_unit lateral_chromatic_aberration list_brdf_names
    longitudinal_chromatic_aberration luminous_efficacy luminous_to_radiant
    magnification magnification_from_f mtf mtf_field_map mtf_focus_map
    mtf_from_bar_target numerical_aperture numerical_aperture_from_f_number
    object_distance object_pixel_pitch opd_map otf photon_energy photon_flux
    photopic_luminosity planck_spectral_exitance planck_spectral_radiance
    propagate propagation_matrix psf psf_for_system radiance_from_irradiance
    radiant_to_luminous ray_fan real_axis_crossing real_intercept_at_plane
    real_ray_crossing reflect_at_mirror refract_at_thin_lens refractive_index
    refractive_index_sellmeier relative_illumination relative_illumination_cos4
    relative_illumination_map relative_illumination_profile resolve
    rms_spot_radius save_png seidel_analysis sensor_response set_parameter
    simulate_image simulate_interferogram solid_angle_cone
    solid_angle_from_f_number spherical_aberration stefan_boltzmann_exitance
    system_f_number system_magnification system_matrix
    system_numerical_aperture test_target thin_lens_matrix through_focus_mtf
    to_meters to_radians total_integrated_scatter trace_ray trace_rays_batched
    trace_rays_parallel trace_real_ray trace_system two_lens_back_focal_length
    two_lens_effective_focal_length two_lens_front_focal_length
    two_lens_system_image vignetting_analysis vignetting_at_field
    wien_peak_wavelength working_distance working_f_number
    zernike_decompose zernike_from_rays
""".split()

KESTROVA_NAMES = """
    Lens approve_python_target from_dict open_lens sample samples
""".split()

LENS_NAMES = """
    beam bfl configuration copy default_tolerances distortion_grid drawings
    efl environment f_number fields first_order footprint get ghosts
    global_search huygens_mtf huygens_psf line_spread merit monte_carlo mtf name optimize polarization
    python_target report resolve save seidel set set_axis set_material spot_rms surfaces to_dict tolerance
    value variables vary wavefront_rms
""".split()

#: Everything Decision 18 took out of ``optics``.
REMOVED = """
    OpticalSystem OpticalComponent ThinLens ThickLens SphericalSurface
    ApertureStop Mirror Object ImagePlane AsphericSurface OddAsphericSurface
    QAsphericSurface ZernikeSurface DiffractiveOpticalElement ToricSurface
    CoordinateBreak create_default_system get_lenses get_first_lens
    get_last_lens get_component_by_id add_component remove_component
    update_component move_component sort_components validate_system
    RayTraceCache
""".split()

#: The same, from its subpackages.
REMOVED_BELOW = [
    ("optics.thermal", "ThermalAnalyzer"),
    ("optics.thermal", "thermal_defocus"),
    ("optics.thermal", "athermalization_check"),
    ("optics.thermal", "temperature_sweep"),
    ("optics.io", "generate_lens_drawing"),
    ("optics.io", "generate_iso10110_drawing"),
    ("optics.io", "generate_bom"),
]

#: What public signatures and results must not contain.
COMPONENT_MODEL = {"OpticalSystem", "OpticalComponent", "Object", "ImagePlane"} | {
    c.__name__
    for c in models.OpticalComponent.__origin__.__args__  # type: ignore[attr-defined]
}

WL = 587.5618e-9


def singlet(r1=0.05, r2=-0.08, t=0.004) -> ld.LensData:
    return optics.LensData(
        surfaces=[
            optics.LensSurface(
                radius=r1,
                thickness=t,
                material="N-BK7",
                semi_diameter=0.01,
                is_stop=True,
            ),
            optics.LensSurface(radius=r2, thickness=0.09, semi_diameter=0.01),
        ],
        field_angle=math.radians(2),
        wavelengths=[WL],
        analysis_settings=optics.AnalysisSettings(wavelength=WL),
    )


# -- the names ---------------------------------------------------------------


def test_the_public_names_of_optics():
    assert sorted(optics.__all__) == sorted(OPTICS_NAMES)
    for name in optics.__all__:
        assert getattr(optics, name) is not None


def test_the_public_names_of_the_scripting_api():
    assert sorted(ks.__all__) == KESTROVA_NAMES
    assert sorted(n for n in dir(ks.Lens) if not n.startswith("_")) == LENS_NAMES


# -- the component model is not among them -----------------------------------


def _type_names(annotation) -> set:
    """Names of the types an annotation is made of, through the fields of
    the models and dataclasses in it."""
    found, todo, seen = set(), [annotation], set()
    while todo:
        a = todo.pop()
        if isinstance(a, str):
            found |= {n for n in COMPONENT_MODEL if n in a.replace("[", " ").split()}
            continue
        if id(a) in seen:
            continue
        seen.add(id(a))
        todo += list(getattr(a, "__args__", ()))
        if inspect.isclass(a):
            found.add(a.__name__)
            if issubclass(a, BaseModel):
                todo += [f.annotation for f in a.model_fields.values()]
            elif dataclasses.is_dataclass(a):
                todo += [f.type for f in dataclasses.fields(a)]
    return found


def _callables():
    for name in optics.__all__:
        obj = getattr(optics, name)
        if inspect.isclass(obj):
            yield f"optics.{name}", obj
            for n, member in inspect.getmembers(obj, inspect.isfunction):
                if not n.startswith("_") and member.__module__.startswith("optics"):
                    yield f"optics.{name}.{n}", member
        elif callable(obj):
            yield f"optics.{name}", obj
    for _, sub, is_package in pkgutil.iter_modules(optics.__path__, "optics."):
        if is_package:
            package = importlib.import_module(sub)
            for name, obj in vars(package).items():
                if callable(obj) and not name.startswith("_"):
                    yield f"{sub}.{name}", obj
    for name in ks.__all__:
        yield f"kestrova.{name}", getattr(ks, name)
    for n, member in inspect.getmembers(ks.Lens):
        if not n.startswith("_"):
            yield f"Lens.{n}", getattr(member, "fget", member)


def test_no_public_call_takes_or_returns_the_component_model():
    bad = {}
    for name, obj in _callables():
        sig = inspect.signature(obj)
        used = [p.annotation for p in sig.parameters.values()]
        used.append(sig.return_annotation)
        if inspect.isclass(obj):
            used.append(obj)
        names = set().union(*(_type_names(a) for a in used)) & COMPONENT_MODEL
        if names or "system" in sig.parameters:
            bad[name] = names or "a parameter called system"
    assert bad == {}


def test_the_signature_check_sees_the_component_model():
    """The check above would notice each way the model could come back."""
    from typing import Optional

    from optics import seidel

    sig = inspect.signature(seidel.coma)
    assert "OpticalSystem" in _type_names(sig.parameters["system"].annotation)
    assert "OpticalSystem" in _type_names(Optional[models.OpticalSystem])
    assert "Mirror" in _type_names(list[models.OpticalSystem])
    assert "OpticalSystem" in _type_names("Optional[ OpticalSystem ]")


@pytest.mark.parametrize("name", REMOVED)
def test_a_removed_name_says_what_replaces_it(name):
    assert name not in optics.__all__ and name not in dir(optics)
    with pytest.raises(ImportError, match=f"optics.{name} is no longer public.*Use"):
        exec(f"from optics import {name}")
    with pytest.raises(ImportError, match="CHANGELOG"):
        getattr(optics, name)


@pytest.mark.parametrize("package,name", REMOVED_BELOW)
def test_a_name_removed_from_a_subpackage_says_what_replaces_it(package, name):
    module = importlib.import_module(package)
    assert name not in dir(module) and name not in getattr(module, "__all__", [])
    message = rf"{package}.{name} is no longer public.*Use.*lens.*CHANGELOG"
    with pytest.raises(ImportError, match=message):
        exec(f"from {package} import {name}")
    assert not hasattr(module, "no_such_name")


def test_the_message_for_optical_system_names_lens_data():
    with pytest.raises(ImportError, match="LensData"):
        from optics import OpticalSystem  # noqa: F401


def test_an_unknown_name_is_an_ordinary_attribute_error():
    assert not hasattr(optics, "no_such_name")


# -- the lens-data equivalents -----------------------------------------------


def test_focal_length_of_lens_data_matches_the_lensmaker_equation():
    r1, r2, t = 0.05, -0.08, 0.004
    n = refractive_index("N-BK7", WL)
    power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
    lens = singlet(r1, r2, t)
    assert optics.effective_focal_length(lens) == pytest.approx(1 / power, rel=1e-12)
    bfl = (1 - (n - 1) * t / (n * r1)) / power
    assert optics.back_focal_length(lens) == pytest.approx(bfl, rel=1e-12)
    # f-number = EFL / entrance pupil (the stop is the first surface)
    assert optics.system_f_number(lens) == pytest.approx(1 / power / 0.02, rel=1e-9)


def test_two_thin_lenses_as_lens_data_match_the_thin_lens_formulas():
    """The old default system, written as the two rows that replace it."""
    f, d = 0.050, 0.050
    row = dict(surface_type="paraxial", focal_length=f, semi_diameter=0.0125)
    lens = optics.LensData(
        surfaces=[
            optics.LensSurface(**row, thickness=d, is_stop=True),
            optics.LensSurface(**row, thickness=0.025),
        ],
        object_distance=0.100,
        object_height=0.010,
        wavelengths=[550e-9],
    )
    efl = optics.two_lens_effective_focal_length(f, f, d)
    assert optics.effective_focal_length(lens) == pytest.approx(efl, rel=1e-12)
    # 100 mm in front of f = 50: image 100 mm behind, 50 mm past the second
    # lens, which images it at 1/s' = 1/50 + 1/50, s' = 25 mm
    first = optics.calculate_paraxial_image_position(lens) - 0.050
    assert first == pytest.approx(0.025, rel=1e-12)
    assert optics.system_magnification(lens) == pytest.approx(-0.5, rel=1e-12)
    # and it is the same lens as before
    old = ld.from_system(create_default_system())
    for call in (optics.effective_focal_length, optics.system_magnification):
        assert call(lens) == pytest.approx(call(old), rel=1e-12)


SAME = [
    ("analysis", "analyze_system", {}),
    ("rays", "trace_system", {}),
    ("aberration", "chromatic_aberration_analysis", {}),
    ("seidel", "seidel_analysis", {}),
    ("diffraction", "diffraction_analysis", {}),
    ("high_order", "ray_fan", {"num_rays": 9}),
    ("high_order", "opd_map", {"num_rays": 9}),
    ("wavefront", "zernike_decompose", {"num_rays": 15}),
    ("illumination", "relative_illumination", {"num_fields": 3}),
    ("imaging", "distortion_curve", {"num_fields": 3}),
]


def _plain(v):
    if isinstance(v, BaseModel):
        return v.model_dump()
    return dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v


def _text(v):
    return v.tolist() if isinstance(v, np.ndarray) and v.dtype != complex else repr(v)


@pytest.mark.parametrize("sample", ["geiser-triplet", "hubble-ota"])
@pytest.mark.parametrize("module,name,options", SAME, ids=[s[1] for s in SAME])
def test_the_public_call_gives_the_engines_values(module, name, options, sample):
    lens = ks.sample(sample).data
    internal = getattr(importlib.import_module(f"optics.{module}"), name)
    np.testing.assert_equal(
        _plain(getattr(optics, name)(lens, **options)),
        _plain(internal(ld.to_system(lens), **options)),
    )


def test_the_public_calls_see_every_surface_of_a_lens():
    """Lens data becomes single surfaces, not whole lens components, so a
    calculation that looks for ThickLens would find nothing (that is why
    ``validate_system`` and ``optics.thermal`` have no public form). Every
    public call must change when the surface in front of the stop, its
    clear aperture and the distance to the image do."""
    lens = singlet()
    lens.surfaces[0].is_stop, lens.surfaces[1].is_stop = False, True
    lens.object_distance, lens.object_height = 0.2, 0.004
    lens.surfaces[1].semi_diameter = 0.005
    changed = optics.set_parameter(lens, 0, "radius", 0.04)
    changed = optics.set_parameter(changed, 1, "thickness", 0.08)
    changed.surfaces[0].semi_diameter = 0.0045
    ray = optics.Ray(y=2e-3, theta=0.0, z=-0.01, wavelength=WL)
    sensor = optics.SensorConfig(resolution=16, pixel_pitch=20e-6)
    needed = {
        "trace_ray": [ray],
        "trace_real_ray": [ray],
        "trace_rays_parallel": [[ray]],
        "trace_rays_batched": [[ray]],
        "image_position_at_wavelength": [WL],
        "image_height_at_wavelength": [WL],
        "chief_ray_image_angle": [1.0],
        "object_pixel_pitch": [sensor],
        "field_of_view": [sensor],
        "psf_for_system": [0.0, sensor],
        "relative_illumination_map": [sensor],
        "simulate_image": [None, sensor],
    }
    unchanged = []
    for name in sorted(optics._ON_LENS):
        if name.startswith("benchmark"):  # their result is a time
            continue
        call, args = getattr(optics, name), needed.get(name, [])
        # as text, because assert_equal takes a minute over the maps
        before, after = (
            json.dumps(_plain(call(x, *args)), default=_text) for x in (lens, changed)
        )
        if before == after:
            unchanged.append(name)
    assert unchanged == []


def test_calls_that_need_no_lens_still_work_without_one():
    # Airy radius 1.22 λ N
    r = optics.airy_disk_radius(f_number=4.0, wavelength=500e-9)
    assert r == pytest.approx(1.2197 * 500e-9 * 4, rel=1e-3)
    by_keyword = optics.airy_disk_radius(lens=singlet())
    assert by_keyword == optics.airy_disk_radius(singlet())


@pytest.mark.parametrize("name", ["coma", "airy_disk_radius"])
def test_a_component_system_is_refused_with_the_reason(name):
    system = create_default_system()
    call = getattr(optics, name)
    with pytest.raises(TypeError, match=f"{name}.*LensData.*OpticalSystem"):
        call(system)
    with pytest.raises(TypeError, match=f"{name}.*'lens'.*'system'"):
        call(system=system)


def test_a_script_lens_is_pointed_to_its_lens_data():
    with pytest.raises(TypeError, match=r"lens\.data"):
        optics.coma(ks.sample("geiser-triplet"))
    with pytest.raises(TypeError, match="takes lens data"):
        optics.coma()


def test_public_calls_describe_themselves_and_pickle():
    sig = inspect.signature(optics.ray_fan)
    assert list(sig.parameters) == ["lens", "num_rays", "field_fraction"]
    assert sig.parameters["lens"].annotation is ld.LensData
    doc = inspect.getdoc(optics.trace_real_ray)
    assert "lens: The lens" in doc and "system: " not in doc
    assert pickle.loads(pickle.dumps(optics.ray_fan)) is optics.ray_fan


def test_the_package_still_loads_only_what_is_used():
    """Importing one module must not pull in the lens-data engine."""
    code = (
        "import sys; import optics; from optics import units; optics.f_number; "
        "print([m for m in sys.modules if m in "
        "('optics.lens_data', 'optics.raytrace', 'optics._public')])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(optics.__file__).parents[1],
    )
    assert out.stdout.strip() == "[]", out.stderr


# -- the scripting API -------------------------------------------------------


def test_lens_system_is_gone_and_says_what_to_do():
    lens = ks.sample("geiser-triplet")
    with pytest.raises(AttributeError, match=r"lens\.data"):
        lens.system()
    assert "lens.system" not in {r["name"] for r in api_reference()}
    assert not hasattr(lens, "no_such_name")
    # in the Script tab
    out = _execute("lens.system()", lens.to_dict())
    assert "lens.data" in out["error"]
    assert "Did you mean" not in out["error"]
    out = _execute("import optics\nprint(optics.coma(lens.data))", lens.to_dict())
    assert out["error"] is None
    assert float(out["output"]) == optics.coma(lens.data)


def test_a_lens_still_copies_and_pickles():
    import copy

    lens = ks.sample("geiser-triplet")
    for other in (copy.deepcopy(lens), pickle.loads(pickle.dumps(lens))):
        assert other.efl == lens.efl


def test_optimize_does_not_hand_the_component_model_to_a_script():
    lens = ks.Lens(singlet()).vary(1, "radius")
    with pytest.raises(TypeError, match="merit"):
        lens.optimize(merit=lambda system: np.zeros(1))
