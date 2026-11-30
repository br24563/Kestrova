"""Tests for the ray-fan, OPD-fan, field-curve and constraint endpoints."""
import math
import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from api.main import app

client = TestClient(app)


def _preset(pid):
    return client.get(f"/api/presets/{pid}").json()["system"]


def test_ray_fan_thick_lens_has_spherical_aberration():
    data = client.post("/api/analyze/ray-fan",
                       json={"system": _preset("thick_lens"), "field_fraction": 0.0}).json()
    t = data["transverse_t"]
    assert len(t) == len(data["pupil_x"]) == 21
    # on axis the tangential fan is odd in py and non-zero at the pupil edge
    assert abs(t[0] + t[-1]) < 1e-9
    assert abs(t[-1]) > 1e-5
    assert data["field_unit"] in ("deg", "m")


def test_opd_fan_reports_wavefront_statistics():
    data = client.post("/api/analyze/opd-fan",
                       json={"system": _preset("thick_lens"), "field_fraction": 1.0}).json()
    assert data["opd_rms"] > 0
    assert data["opd_peak_to_valley"] >= data["opd_rms"]
    assert 0 <= data["strehl_ratio"] <= 1
    assert math.isclose(data["wavelength"], 550e-9)


def test_field_curves_start_at_paraxial_focus_on_axis():
    data = client.post("/api/analyze/field-curves",
                       json={"system": _preset("thick_lens"), "num_fields": 5}).json()
    assert data["field_fractions"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert data["distortion"][0] == 0.0
    # on axis tangential and sagittal foci coincide
    assert abs(data["tangential_focus"][0] - data["sagittal_focus"][0]) < 1e-9


def test_image_plane_plots_reject_afocal_systems():
    system = _preset("keplerian_telescope")
    for ep in ("ray-fan", "opd-fan", "field-curves"):
        r = client.post(f"/api/analyze/{ep}", json={"system": system})
        assert r.status_code == 400
        assert "infinity" in r.json()["detail"]

