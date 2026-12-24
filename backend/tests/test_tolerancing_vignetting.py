"""
Tolerancing lenses that cannot pass the full pupil at every field.

A photographic lens passes only part of the pupil at the edge of its field:
the outer rays miss a surface or reflect totally, whatever the clear
apertures. Tolerancing then uses the part of the pupil (an ellipse, as Code
V's vignetting factors describe) that the lens passes as given and at every
tolerance limit, and says so.
"""

import math

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics import tolerancing as tl
from tests.corpus import all_lenses

LENSES = dict(all_lenses())

# Lenses whose starting tolerance set can be analysed. The others:
CANNOT = {
    # the chief ray of the outer fields misses a surface as transcribed
    "us4286844-tab1": "chief ray of field 2",
}


def analyse(lens, tolerances=None, **kw):
    kw = {"rings": 3, "trials": 200, **kw}
    return tl.analyze(lens, tolerances or tl.default_tolerances(lens), **kw)


def scaled_tolerances(lens):
    """The starting set in proportion to the lens: its lengths are meant for
    focal lengths of 50 mm or so, and some patents are listed at 1 mm."""
    size = min(1.0, abs(rt.first_order(ld.to_system(lens)).efl) / 0.05)
    return tl.default_tolerances(
        lens, thickness=0.05e-3 * size, element_decenter=0.025e-3 * size
    )


@pytest.mark.parametrize("lens_id", sorted(set(LENSES) - set(CANNOT)))
def test_every_corpus_lens_can_be_toleranced(lens_id):
    lens = LENSES[lens_id]
    middle = lens.wavelengths[len(lens.wavelengths) // 2]  # one, for speed
    lens = lens.model_copy(update={"wavelengths": [middle], "wavelength_weights": None})
    tolerances = scaled_tolerances(lens)
    if not tolerances:  # the Hubble telescope has no glass
        pytest.skip("no elements")
    a = analyse(lens, tolerances)
    assert np.isfinite([a.nominal_rms, a.rss_increase, a.predicted["mean"]]).all()
    assert len(a.vignetting) == len(a.nominal_field_rms)


@pytest.mark.parametrize("lens_id", sorted(CANNOT))
def test_a_lens_that_cannot_be_toleranced_says_why(lens_id):
    with pytest.raises(ValueError, match=CANNOT[lens_id]):
        analyse(LENSES[lens_id], scaled_tolerances(LENSES[lens_id]))


def test_a_lens_that_passes_the_pupil_keeps_all_of_it():
    a = analyse(LENSES["geiser-triplet"])
    assert a.vignetting == [(0.0, 0.0, 0.0, 0.0)] * 3
    assert a.reduced_fields == []


def test_the_reduced_pupil_is_the_part_the_lens_passes():
    # US 7,239,455 loses the lower edge of the pupil at the edge of its field
    # (ray-optics and Optiland trace no ray there either)
    lens = LENSES["us7239455-ex1"]
    a = analyse(lens)
    assert a.reduced_fields == [3]
    vux, vlx, vuy, vly = a.vignetting[2]
    assert vly > 0.2 and vuy < 0.1
    assert vux == pytest.approx(vlx, abs=1e-6)  # the field is along y
    # just inside the reported edge a ray passes; well outside, none does
    system = ld._merit_system(lens)
    b, _, _ = rt.trace_field_rays(
        system, 0.0, 1.0, np.zeros(2), np.array([-(1 - vly), -(1 - vly) - 0.1]),
        clip=False)
    assert b.valid.tolist() == [True, False]
    assert a.to_dict()["reduced_fields"] == [3]


def test_prediction_agrees_with_exact_monte_carlo_on_a_reduced_pupil():
    lens = LENSES["us7239455-ex1"]
    tolerances = tl.default_tolerances(lens)
    a = analyse(lens, tolerances, trials=5000)
    mc = tl.monte_carlo(lens, tolerances, trials=25, rings=3, seed=2)
    assert a.reduced_fields and mc["reduced_fields"] == a.reduced_fields
    assert mc["failed_trials"] == 0
    error = 3 * a.predicted["std"] / math.sqrt(25)
    assert abs(mc["mean"] - a.predicted["mean"]) < error


def test_a_limit_the_lens_cannot_take_is_named():
    # US 4,213,674 is listed at a focal length of 1 mm: 100 um off its air
    # space costs it much of the light at the edge of the field
    lens = LENSES["us4213674-ex1"]
    t = tl.Tolerance(kind="DLT", surface=2, limit=0.1e-3)
    with pytest.raises(ValueError, match=r"DLT S2 at -0\.0001"):
        analyse(lens, [t])


def test_fringes_over_an_aperture_larger_than_the_sphere():
    # US 7,239,455 S3 is listed with a clear aperture beyond its radius: the
    # fringes are then counted over the beam's footprint
    lens = LENSES["us7239455-ex1"]
    s = lens.surfaces[3]
    assert s.semi_diameter > abs(s.radius)
    a = analyse(lens, [tl.Tolerance(kind="DLF", surface=3, limit=3.0)])
    assert a.sensitivities[0]["change_plus"] != 0
    too_large = tl.Tolerance(kind="DLF", surface=3, limit=3.0,
                             test_diameter=2 * s.semi_diameter)
    with pytest.raises(ValueError, match="test diameter"):
        analyse(lens, [too_large])


def test_a_stop_touching_an_element_does_not_block_its_tilt():
    # US 4,217,034 lists the stop in contact with S7. Tilting the element
    # puts its vertex nanometres past the stop: rays run back that far
    lens = LENSES["us4217034-ex1"]
    assert lens.surfaces[7].thickness == 0 and lens.stop_index == 8
    t = tl.Tolerance(kind="BTX", surface=6, last_surface=7, limit=math.radians(1 / 60))
    touching = analyse(lens, [t]).sensitivities[0]["change_plus"]
    assert touching > 0

    # with a gap of a micrometre, taken from the stop's own air space, none
    # of the element passes the stop: the tilt does the same
    apart = lens.model_copy(deep=True)
    apart.surfaces[7].thickness += 1e-6
    apart.surfaces[8].thickness -= 1e-6
    assert analyse(apart, [t]).sensitivities[0]["change_plus"] == pytest.approx(
        touching, rel=1e-3)


def test_mangin_mirrors_get_only_tolerances_that_apply():
    lens = LENSES["us8767318-ex1"]
    mirrors = [i for i, s in enumerate(lens.surfaces) if s.material == "MIRROR"]
    for t in tl.default_tolerances(lens):
        tl._check(lens, t)
        assert not (t.kind in ("DLN", "DLV") and t.surface in mirrors)
