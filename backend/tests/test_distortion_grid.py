"""
The distortion grid (optics.image_quality.distortion_grid).

- A perfect lens images f tan(theta) without distortion; against f theta the
  displacement at the field angle theta is (tan theta - theta) / theta.
- A centred lens has the distortion of the field plots at every point of the
  same radius.
- Third-order theory: the distortion grows as the square of the field.
"""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from optics import image_quality as IQ
from optics import lens_data as ld
from optics.lens_data import LensData, LensSurface
from optics.presets import get_preset_by_id
from tests.corpus import all_lenses
from tests.test_image_quality import ideal_lens

WL = 587.56e-9


def points(out):
    real = np.array([p if p is not None else [np.nan] * 2 for p in out["real_mm"]])
    return np.array(out["ideal_mm"]), real


def test_perfect_lens_is_undistorted():
    out = IQ.distortion_grid(ideal_lens(20.0), 7)
    ideal, real = points(out)
    assert ideal.shape == (49, 2)
    np.testing.assert_allclose(real, ideal, atol=1e-9)
    assert abs(out["max_distortion"]) < 1e-9
    assert out["reference"] == "paraxial"
    # a regular square whose corners are the full field
    corner = 100 * math.tan(math.radians(20.0))
    assert np.hypot(*ideal.T).max() == pytest.approx(corner, rel=1e-9)
    rows = ideal.reshape(7, 7, 2)
    np.testing.assert_allclose(np.diff(rows[:, :, 0], axis=1), 2 * corner / math.sqrt(2) / 6)
    np.testing.assert_allclose(np.diff(rows[:, :, 1], axis=0), 2 * corner / math.sqrt(2) / 6)


def test_perfect_lens_against_f_theta():
    out = IQ.distortion_grid(ideal_lens(20.0), 5, reference="f_theta")
    ideal, real = points(out)
    theta = np.hypot(*ideal.T) / 100
    assert theta.max() == pytest.approx(math.radians(20.0))
    off = theta > 0
    np.testing.assert_allclose(
        real[off], ideal[off] * (np.tan(theta[off]) / theta[off])[:, None], rtol=1e-9,
        atol=1e-9)
    t = math.radians(20.0)
    assert out["max_distortion"] == pytest.approx((math.tan(t) - t) / t, rel=1e-9)
    assert np.hypot(*out["max_distortion_at_mm"]) == pytest.approx(100 * t)


@pytest.mark.parametrize("lens_id", ["us7280289-ex1", "phone-camera-us7535658", "thick"])
@pytest.mark.parametrize("reference", ["paraxial", "f_theta"])
def test_it_agrees_with_the_field_plots(lens_id, reference):
    """At each radius, the distortion the field plots give there."""
    system = (get_preset_by_id("thick_lens")["system"] if lens_id == "thick"
              else ld.to_system(dict(all_lenses())[lens_id]))
    if reference == "f_theta" and IQ.field_plots(system, 2)["ftheta_distortion"] is None:
        with pytest.raises(ValueError, match="infinity"):
            IQ.distortion_grid(system, 5, reference="f_theta")
        return
    out = IQ.distortion_grid(system, 5, reference=reference)
    ideal, _ = points(out)
    share = np.hypot(*ideal.T) / np.hypot(*ideal.T).max()
    curves = IQ.field_plots(system, 5)
    if reference == "paraxial":  # the axis, corners and the point halfway out
        at = {0.5: curves["distortion"][2], 1.0: curves["distortion"][4]}
    else:
        at = {1.0: curves["ftheta_distortion"][4]}
    found = 0
    for s, d in zip(share, out["distortion"]):
        for level, expected in at.items():
            if abs(s - level) < 1e-9:
                assert d == pytest.approx(expected, rel=1e-6, abs=1e-10)
                found += 1
    assert found == 4 * len(at)
    assert out["distortion"][12] is None  # no direction at the centre


def test_barrel_distortion_grows_as_the_square_of_the_field():
    system = get_preset_by_id("thick_lens")["system"]
    out = IQ.distortion_grid(system, 41)
    ideal, _ = points(out)
    r = np.hypot(*ideal.T)
    d = np.array([np.nan if v is None else v for v in out["distortion"]])
    near = (r > 0) & (r < 0.15 * r.max())
    ratio = d[near] / r[near] ** 2
    assert np.ptp(ratio) < 0.1 * abs(ratio.mean())


def test_largest_values_and_where():
    system = ld.to_system(dict(all_lenses())["us7280289-ex1"])
    out = IQ.distortion_grid(system, 11)
    ideal, real = points(out)
    move = np.hypot(*(real - ideal).T)
    d = np.array([0.0 if v is None else v for v in out["distortion"]])
    k = int(np.argmax(np.abs(d)))
    assert out["max_distortion"] == d[k]
    assert out["max_displacement_mm"] == pytest.approx(move.max())
    r = np.hypot(*ideal.T)
    share = move[r > 0] / r[r > 0]
    assert out["max_relative_displacement"] == pytest.approx(share.max())
    # a centred lens moves its image points along the radius only
    assert abs(out["max_distortion"]) == pytest.approx(out["max_relative_displacement"], rel=1e-6)


def test_a_tilted_plate_moves_points_across_the_radius():
    """Not every displacement is radial: distortion alone would miss it."""
    lens = LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=0.1, is_stop=True,
                        semi_diameter=2e-3, thickness=0.04),
            LensSurface(surface_type="coordinate_break", tilt_x=math.radians(30)),
            LensSurface(material="N-BK7", thickness=0.01),
            LensSurface(surface_type="coordinate_break", tilt_x=-math.radians(30)),
            LensSurface(thickness=0.05),
        ],
        object_distance=None, field_angle=math.radians(10.0),
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )
    out = IQ.distortion_grid(ld.to_system(lens), 5)
    ideal, real = points(out)
    assert out["max_displacement_mm"] > 1.0  # the plate shifts the whole image
    # at the ends of the x axis the shift, along y, is across the radius
    k = 2 * 5
    move = np.hypot(*(real[k] - ideal[k]))
    assert move > 1.0
    assert abs(out["distortion"][k]) * np.hypot(*ideal[k]) < 0.2 * move
    assert np.hypot(*(real[12] - ideal[12])) > 1.0


def test_chief_rays_that_fail_or_are_blocked_are_counted():
    # rays beyond the lens's edge are blocked: shown, and counted
    lens = LensData(
        surfaces=[
            LensSurface(is_stop=True, semi_diameter=1e-3, thickness=0.05),
            LensSurface(surface_type="paraxial", focal_length=0.1,
                        semi_diameter=0.012, thickness=0.1),
        ],
        object_distance=None, field_angle=math.radians(20.0),
        wavelengths=[WL], analysis_settings={"wavelength": WL},
    )
    out = IQ.distortion_grid(ld.to_system(lens), 5)
    ideal, _ = points(out)
    height = np.hypot(*ideal.T) / 100 * 50  # mm at the lens, tan(theta) x 50
    np.testing.assert_array_equal(np.array(out["blocked"]), height > 12)
    assert out["blocked_count"] == int((height > 12).sum()) > 0
    assert out["failed_count"] == 0
    # rays that miss a small ball are not
    lens.surfaces[1] = LensSurface(radius=0.013, material="N-BK7", thickness=0.026)
    lens.surfaces.append(LensSurface(radius=-0.013, thickness=0.02))
    out = IQ.distortion_grid(ld.to_system(lens), 5)
    failed = [p is None for p in out["real_mm"]]
    assert out["failed_count"] == sum(failed) > 0
    assert all(d is None for d, f in zip(out["distortion"], failed) if f)


def test_errors_and_endpoint():
    from api.main import app

    with pytest.raises(ValueError, match="field"):
        IQ.distortion_grid(ideal_lens(0.0))
    client = TestClient(app)
    body = {"system": ideal_lens(10.0).model_dump(), "points": 5}
    r = client.post("/api/analyze/distortion-grid", json=body)
    assert r.status_code == 200 and len(r.json()["real_mm"]) == 25
    r = client.post("/api/analyze/distortion-grid", json={**body, "reference": "other"})
    assert r.status_code == 422
