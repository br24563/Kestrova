"""
Invalid input that only the engine can detect answers 400 with the engine's
message, on every endpoint (one exception handler in api/main.py).
"""

import pytest
from fastapi.testclient import TestClient

from api.main import app
from tests.corpus import all_lenses
from tests.test_mtf_analysis import parabola

client = TestClient(app)


@pytest.fixture(scope="module")
def system():
    return parabola().model_dump(mode="json")


@pytest.mark.parametrize("path, extra", [
    ("mtf", {"field": 9}), ("field-mtf", {"field": 9}),
    ("psf", {"field": 9}), ("through-focus-mtf", {"field": 9, "frequency_mm": 10}),
])
def test_a_field_that_does_not_exist(system, path, extra):
    r = client.post(f"/api/analyze/{path}", json={"system": system, **extra})
    assert r.status_code == 400
    assert "Field 9 does not exist" in r.json()["detail"]


@pytest.mark.parametrize("surface", [99, -1])
def test_substituting_the_glass_of_a_surface_that_does_not_exist(surface):
    lens = dict(all_lenses())["geiser-triplet"].model_dump(mode="json")
    r = client.post("/api/lens/substitute-glasses",
                    json={"lens": lens, "surfaces": [surface]})
    assert r.status_code == 400
    assert f"Surface {surface} does not exist" in r.json()["detail"]


def test_malformed_input_is_still_422(system):
    r = client.post("/api/analyze/mtf", json={"system": system, "field": -1})
    assert r.status_code == 422 and r.json()["detail"] == "Validation error"
