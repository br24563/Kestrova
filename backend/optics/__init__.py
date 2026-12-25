"""
Kestrova - Core Optics Engine

A local-first, open-source optical design and ray-tracing engine.

This package contains the core optical calculations, independent of any
user interface. It can be used directly from Python or through the
FastAPI backend.

The public API is the names in ``__all__``, together with the ``kestrova``
scripting package. Lenses are given as lens data: ``LensData``, one
``LensSurface`` per surface::

    import kestrova as ks
    import optics

    lens = ks.sample("geiser-triplet").data
    optics.effective_focal_length(lens)

The modules below hold the calculations. Inside them the analyses work on a
component model, ``OpticalSystem``, which is internal and may change or go
(ROADMAP.md, Decision 18).

Modules:
    lens_data - Lens data: the surface-by-surface prescription with its
                variables, solves, pickups, constraints and merit function
    raytrace  - Sequential engine all analyses are built on: surface
                sequence, paraxial first-order properties, exact 3D real-ray
                tracing with ray aiming, OPD and Seidel sums
    pupil     - Pupil wavefront grids, FFT PSF/MTF and Strehl ratio
    zernike   - Zernike polynomials (Noll, Fringe, annular) and fitting
    units     - Centralized unit handling and conversions
    models    - The internal component model, rays and results
    lenses    - Thin lens calculations
    rays      - Ray tracing engine
    systems   - Component model assembly and checks (internal)
    materials - Refractive index data
    analysis  - Optical analysis (focal length, NA, F-number, etc.)
    aberration - Chromatic aberration analysis
    real_rays  - Exact (Snell's law) ray tracing for aberration analysis
    seidel     - Seidel (third-order) monochromatic aberration analysis
    diffraction - PSF, MTF, OTF, Airy disk, encircled energy
    base      - Dependency-free base model for optical components
    high_order - Ray fans, OPD maps, field curves, through-focus MTF
    advanced_surfaces - Aspheres (even/odd/Q-type), Zernike, DOE,
                toric, and coordinate-break surfaces
    wavefront - Wavefront maps, Zernike decomposition, interferograms
    performance - Parallel tracing, ray caching, BSP acceleration
    illumination - Vignetting, relative illumination (cos^4), MTF field
                and focus maps
    radiometry - Radiometric and photometric quantities (flux, radiance,
                illuminance, luminous efficacy), Planck blackbody, and
                BRDF models with a reference surface database
    imaging   - Image simulation: test targets, PSF, illumination,
                distortion, and a full sensor model (noise, full well, ADC)
"""

__version__ = "0.7.1"

# The convenience names below load their module on first use (PEP 562),
# so importing one part of the engine does not import all of it.
_EXPORTS: dict[str, tuple[str, ...]] = {
    "units": (
        "Quantity",
        "to_meters",
        "from_meters",
        "to_radians",
        "from_radians",
        "convert",
        "is_length_unit",
        "is_angle_unit",
    ),
    "lens_data": (
        "LensData",
        "LensSurface",
        "resolve",
        "get_parameter",
        "set_parameter",
    ),
    "models": (
        "AnalysisSettings",
        "FieldPoint",
        "Ray",
        "RayPath",
        "RayTraceResult",
        "AnalysisResult",
    ),
    "lenses": (
        "image_distance",
        "object_distance",
        "focal_length",
        "magnification",
        "magnification_from_f",
        "two_lens_effective_focal_length",
        "two_lens_back_focal_length",
        "two_lens_front_focal_length",
        "two_lens_system_image",
        "RayVector",
        "propagation_matrix",
        "thin_lens_matrix",
        "apply_matrix",
        "system_matrix",
        "f_number",
        "numerical_aperture",
        "half_angle_from_na",
    ),
    "rays": (
        "propagate",
        "reflect_at_mirror",
        "refract_at_thin_lens",
        "generate_rays",
        "trace_ray",
        "trace_system",
        "calculate_paraxial_image_position",
        "calculate_paraxial_image_height",
        "calculate_spot_diagram",
    ),
    "analysis": (
        "build_system_matrix",
        "effective_focal_length",
        "back_focal_length",
        "front_focal_length",
        "system_magnification",
        "working_distance",
        "system_f_number",
        "system_numerical_aperture",
        "analyze_system",
    ),
    "materials": (
        "refractive_index",
        "refractive_index_sellmeier",
    ),
    "aberration": (
        "F_LINE",
        "D_LINE",
        "C_LINE",
        "image_position_at_wavelength",
        "image_height_at_wavelength",
        "longitudinal_chromatic_aberration",
        "lateral_chromatic_aberration",
        "chromatic_aberration_analysis",
    ),
    "real_rays": (
        "trace_real_ray",
        "real_intercept_at_plane",
        "real_axis_crossing",
        "real_ray_crossing",
    ),
    "seidel": (
        "spherical_aberration",
        "coma",
        "astigmatism_and_field_curvature",
        "distortion",
        "seidel_analysis",
    ),
    "diffraction": (
        "airy_disk_radius",
        "psf",
        "encircled_energy",
        "mtf",
        "otf",
        "diffraction_limited_check",
        "diffraction_analysis",
    ),
    "high_order": (
        "ray_fan",
        "opd_map",
        "field_curves",
        "through_focus_mtf",
        "zernike_from_rays",
    ),
    "wavefront": (
        "WavefrontMap",
        "ZernikeDecomposition",
        "InterferogramData",
        "SeidelCoefficients",
        "WavefrontAnalysisResult",
        "compute_wavefront_map",
        "zernike_decompose",
        "simulate_interferogram",
        "compute_seidel_from_wavefront",
        "full_wavefront_analysis",
    ),
    "performance": (
        "trace_rays_parallel",
        "trace_rays_batched",
        "AABB",
        "BSPNode",
        "SpatialAccelerator",
        "BenchmarkResult",
        "benchmark_ray_tracing",
        "benchmark_all",
    ),
    "illumination": (
        "VignettingResult",
        "cos4_falloff",
        "chief_ray_image_angle",
        "vignetting_at_field",
        "vignetting_analysis",
        "relative_illumination",
        "mtf_field_map",
        "mtf_focus_map",
        "illumination_summary",
    ),
    "radiometry": (
        "photopic_luminosity",
        "luminous_efficacy",
        "radiant_to_luminous",
        "luminous_to_radiant",
        "photon_energy",
        "photon_flux",
        "solid_angle_cone",
        "solid_angle_from_f_number",
        "f_number_from_numerical_aperture",
        "numerical_aperture_from_f_number",
        "etendue",
        "etendue_from_f_number",
        "irradiance_from_flux",
        "illuminance_from_flux",
        "radiance_from_irradiance",
        "image_irradiance_from_object",
        "relative_illumination_cos4",
        "wien_peak_wavelength",
        "planck_spectral_radiance",
        "planck_spectral_exitance",
        "stefan_boltzmann_exitance",
        "band_integrated_radiance",
        "band_integrated_flux",
        "blackbody_luminous_efficacy",
        "BRDFParameters",
        "brdf_lambertian",
        "brdf_abg",
        "brdf_value",
        "total_integrated_scatter",
        "BRDF_DATABASE",
        "get_brdf",
        "list_brdf_names",
    ),
    "imaging": (
        "SensorConfig",
        "SimulationResult",
        "TEST_TARGETS",
        "effective_f_number",
        "working_f_number",
        "object_pixel_pitch",
        "field_of_view",
        "airy_psf",
        "psf_for_system",
        "rms_spot_radius",
        "test_target",
        "sensor_response",
        "simulate_image",
        "distortion_curve",
        "relative_illumination_profile",
        "relative_illumination_map",
        "mtf_from_bar_target",
        "image_quality_metrics",
        "image_statistics",
        "bars_band_rows",
        "encode_png_gray",
        "save_png",
        "ascii_preview",
    ),
}
_LAZY = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_LAZY)

# Exports whose module computes on the internal component model: the package's
# form of them takes lens data instead (see _public.on_lens).
_ON_LENS = frozenset("""
    generate_rays trace_ray trace_system calculate_paraxial_image_position
    calculate_paraxial_image_height build_system_matrix
    effective_focal_length back_focal_length front_focal_length
    system_magnification working_distance system_f_number
    system_numerical_aperture analyze_system image_position_at_wavelength
    image_height_at_wavelength longitudinal_chromatic_aberration
    lateral_chromatic_aberration chromatic_aberration_analysis trace_real_ray
    spherical_aberration coma astigmatism_and_field_curvature distortion
    seidel_analysis airy_disk_radius psf encircled_energy mtf otf
    diffraction_limited_check diffraction_analysis ray_fan opd_map
    field_curves through_focus_mtf zernike_from_rays compute_wavefront_map
    zernike_decompose simulate_interferogram compute_seidel_from_wavefront
    full_wavefront_analysis trace_rays_parallel trace_rays_batched
    benchmark_ray_tracing benchmark_all chief_ray_image_angle
    vignetting_at_field vignetting_analysis relative_illumination
    mtf_field_map mtf_focus_map illumination_summary effective_f_number
    working_f_number object_pixel_pitch field_of_view psf_for_system
    rms_spot_radius simulate_image distortion_curve
    relative_illumination_profile relative_illumination_map
    """.split())


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        if name.startswith("_"):  # _removed itself, among others
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        from ._removed import missing

        raise missing(__name__, name)
    import importlib

    value = getattr(importlib.import_module(f".{module}", __name__), name)
    if name in _ON_LENS:
        from ._public import on_lens

        value = on_lens(value)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
