"""
Tests for thick lens ray tracing, checked against the lensmaker's equation.
"""

import pytest
from optics.materials import refractive_index
from optics.models import (
    OpticalSystem, ThickLens, Object, ImagePlane, AnalysisSettings,
)
from optics.rays import (
    generate_rays, trace_ray,
    calculate_paraxial_image_position,
)
from optics.analysis import effective_focal_length, analyze_system


def make_thick_lens_system() -> OpticalSystem:
    """Create a single thick lens system for testing."""
    return OpticalSystem(
        components=[
            ThickLens(
                id="lens_1",
                position=0.100,
                radius1=0.100,
                radius2=-0.100,
                thickness=0.010,
                aperture_diameter=0.025,
                material="N-BK7",
            ),
        ],
        object=Object(position=0.0, height=0.010),
        image_plane=ImagePlane(position=0.250),
        analysis_settings=AnalysisSettings(num_rays=11),
    )


class TestThickLensTracing:
    """Tests for tracing rays through a thick lens."""

    def test_trace_ray_thick_lens(self):
        """A ray should refract at both surfaces of a thick lens."""
        system = make_thick_lens_system()
        ray = generate_rays(system, num_rays=1)[0]
        path = trace_ray(system, ray)

        assert len(path.points) >= 4
        assert path.points[0][0] == pytest.approx(0.0)
        assert path.points[-1][0] == pytest.approx(0.250)

    def test_thick_lens_effective_focal_length(self):
        """The EFL of a thick lens should match the lensmaker's equation."""
        system = make_thick_lens_system()
        f_eff = effective_focal_length(system)
        n = refractive_index("N-BK7", system.analysis_settings.wavelength)
        r1, r2, t = 0.1, -0.1, 0.01
        # the lensmaker's equation for a thick lens in air
        expected = 1 / (
            (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
        )
        assert f_eff == pytest.approx(expected, rel=1e-6)

    def test_thick_lens_paraxial_image_position(self):
        """The paraxial image position should be computable."""
        system = make_thick_lens_system()
        img_pos = calculate_paraxial_image_position(system)
        assert img_pos > 0.100

    def test_thick_lens_analysis(self):
        """Full analysis should work with a thick lens."""
        system = make_thick_lens_system()
        result = analyze_system(system)
        assert result.effective_focal_length > 0
        assert result.magnification != 0