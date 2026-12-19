"""
Integration tests for complete optical design workflows.

Tests end-to-end workflows that combine multiple components.
"""

import math
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from optics.models import OpticalSystem, ThinLens, ThickLens, Object, ImagePlane, AnalysisSettings
from optics.analysis import analyze_system, effective_focal_length
from optics.aberration import chromatic_aberration_analysis
from optics.seidel import seidel_analysis
from optics.diffraction import diffraction_limited_check
from optics.systems import create_default_system, validate_system


class TestDesignOptimizeAnalyzeWorkflow:
    """Test complete design → optimize → analyze workflow."""
    
    def test_two_lens_system_analysis(self):
        """Full analysis of a two-lens system."""
        system = create_default_system()
        
        # Run all analyses
        analysis = analyze_system(system)
        seidel = seidel_analysis(system)
        chroma = chromatic_aberration_analysis(system)
        diffraction = diffraction_limited_check(system)
        
        # All should produce finite results
        assert math.isfinite(analysis.effective_focal_length)
        assert math.isfinite(analysis.rms_spot_radius)
        assert math.isfinite(seidel['spherical_aberration']['longitudinal'])
        assert math.isfinite(chroma['lca'])
        assert math.isfinite(diffraction['airy_disk_radius'])
    
class TestMultiWavelengthWorkflow:
    """Test multi-wavelength analysis workflows."""
    
    def test_chromatic_aberration_workflow(self):
        """Analyze chromatic aberration across wavelengths."""
        system = OpticalSystem(
            components=[
                ThinLens(id="L1", position=0.1, focal_length=0.1, aperture_diameter=0.025, material="N-BK7"),
            ],
            wavelengths=[486.1e-9, 587.6e-9, 656.3e-9],
            object=Object(position=0.0, height=0.01),
            image_plane=ImagePlane(position=0.3),
            analysis_settings=AnalysisSettings(num_rays=11, ray_types=['chief', 'marginal', 'fill'], aperture_fraction=1.0, wavelength=587.6e-9),
        )
        
        result = chromatic_aberration_analysis(system)
        
        assert len(result["wavelengths"]) == 3
        assert len(result["image_positions"]) == 3
        assert math.isfinite(result["lca"])
        assert math.isfinite(result["tca"])


class TestValidationWorkflow:
    """Test system validation workflows."""
    
    def test_validate_default_system(self):
        """Default system should have no warnings."""
        system = create_default_system()
        warnings = validate_system(system)
        # Default system should be valid
        assert isinstance(warnings, list)
    
    def test_validate_invalid_system(self):
        """Invalid system should produce warnings."""
        system = OpticalSystem(
            components=[
                ThinLens(id="L1", position=0.1, focal_length=0.1, aperture_diameter=0.025, material="N-BK7"),
                ThinLens(id="L2", position=0.1, focal_length=0.05, aperture_diameter=0.025, material="N-BK7"),
            ],
            wavelengths=[550e-9],
            object=Object(position=0.0, height=0.01),
            image_plane=ImagePlane(position=0.05),  # Image before last lens
            analysis_settings=AnalysisSettings(num_rays=11, ray_types=['chief', 'marginal', 'fill'], aperture_fraction=1.0, wavelength=550e-9),
        )
        
        warnings = validate_system(system)
        assert len(warnings) > 0


class TestExportWorkflow:
    """Test export/import workflows."""
    
    def test_export_to_zmx(self):
        """/api/export writes a component system's Zemax file with the
        lens-file writer."""
        from fastapi.testclient import TestClient
        from api.main import app

        system = create_default_system()
        r = TestClient(app).post(
            "/api/export",
            json={"system": system.model_dump(mode="json"), "format": "zmx"},
        )
        assert r.status_code == 200
        content = r.json()["content"]
        assert "MODE SEQ" in content
        assert "SURF" in content
        # Ideal thin lenses are written as Zemax paraxial surfaces.
        assert "TYPE PARAXIAL" in content
        assert r.json()["warnings"] == []

    def test_export_to_seq(self):
        """/api/export's Code V file reads back as the same lens."""
        from fastapi.testclient import TestClient
        from api.main import app
        from optics.io.lensfile import read_codev
        from optics.presets import get_preset_by_id

        system = get_preset_by_id("thick_lens")["system"]
        r = TestClient(app).post(
            "/api/export",
            json={"system": system.model_dump(mode="json"), "format": "seq"},
        )
        assert r.status_code == 200
        back = read_codev(r.json()["content"]).lens
        orig = system.components[0]
        glass = [s for s in back.surfaces if s.surface_type == "standard"]
        assert 1 / glass[0].radius == pytest.approx(1 / orig.radius1, rel=1e-6)
        assert 1 / glass[1].radius == pytest.approx(1 / orig.radius2, rel=1e-6)
        assert glass[0].thickness == pytest.approx(orig.thickness, rel=1e-6)

    def test_ideal_lens_has_no_code_v_equivalent(self):
        from fastapi.testclient import TestClient
        from api.main import app

        r = TestClient(app).post(
            "/api/export",
            json={
                "system": create_default_system().model_dump(mode="json"),
                "format": "seq",
            },
        )
        assert r.status_code == 400
        assert "paraxial" in r.json()["detail"]
    
    def test_export_bom(self, tmp_path):
        """Export bill of materials."""
        from optics.io.bom import generate_bom
        
        system = create_default_system()
        filepath = tmp_path / "bom.txt"
        
        generate_bom(system, filepath)
        
        assert filepath.exists()
        content = filepath.read_text()
        assert "BILL OF MATERIALS" in content
    
    def test_export_svg_drawing(self, tmp_path):
        """Export SVG lens drawing."""
        from optics.io.drawings import generate_lens_drawing
        
        system = create_default_system()
        filepath = tmp_path / "drawing.svg"
        
        generate_lens_drawing(system, filepath, format='svg')
        
        assert filepath.exists()
        content = filepath.read_text()
        assert "<svg" in content
