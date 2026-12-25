"""
The aperture given as an F-number or NA (lens_data.APERTURE_KINDS).

The pupils are checked against closed forms of an ideal lens and of a single
refracting surface. The tests that an aperture is held, or gives the same
results as the pupil diameter it amounts to, are consistency checks.
"""

import math

import pytest

from optics import raytrace as rt
from optics.environment import environment_table
from optics.io import lensfile as LF
from optics.lens_data import (
    APERTURE_KINDS,
    LensData,
    LensSurface,
    ZoomRow,
    aperture_of,
    configuration_system,
    resolve,
    set_aperture,
    to_system,
    with_pupil_diameter,
)
from optics.lens_optimize import optimize
from optics.materials import D_LINE, model_glass_name
from optics.tolerancing import Tolerance, analyze

F = 0.05
S = 0.2  # object distance


def ideal(**kw) -> LensData:
    """An ideal lens of focal length F, its own stop."""
    distance = kw.get("object_distance")
    image = F if distance is None else F * distance / (distance - F)
    return LensData(
        surfaces=[
            LensSurface(
                surface_type="paraxial", focal_length=F, thickness=image, is_stop=True
            )
        ],
        **kw,
    )


def singlet(**kw) -> LensData:
    """A thick lens with the stop behind it, focused by a solve."""
    return LensData(
        surfaces=[
            LensSurface(radius=0.04, thickness=0.006, material="N-BK7"),
            LensSurface(radius=-0.06, thickness=0.004),
            LensSurface(
                radius=0,
                thickness=0.05,
                is_stop=True,
                solves={"thickness": {"kind": "marginal_height", "target": 0}},
            ),
        ],
        **kw,
    )


def pupil(lens: LensData) -> float:
    return 2 * rt.first_order(to_system(lens)).entrance_pupil_semi_diameter


IMAGE = F * S / (S - F)  # image distance for the object at S


@pytest.mark.parametrize(
    "aperture, diameter",
    [
        ({"image_f_number": 4}, F / 4),
        ({"working_f_number": 4}, F / 4),
        ({"image_na": 0.3}, 2 * F * math.tan(math.asin(0.3))),
        ({"image_f_number": 4, "object_distance": S}, F / 4),
        ({"working_f_number": 4, "object_distance": S}, IMAGE / 4),
        (
            {"image_na": 0.3, "object_distance": S},
            2 * IMAGE * math.tan(math.asin(0.3)),
        ),
        ({"object_na": 0.1, "object_distance": S}, 2 * S * math.tan(math.asin(0.1))),
    ],
)
def test_ideal_lens(aperture, diameter):
    assert pupil(ideal(**aperture)) == pytest.approx(diameter, rel=1e-12)


def test_image_in_glass():
    """One surface of radius R into an index n focuses at n R / (n - 1), so
    tan U' = y (n - 1) / (n R)."""
    radius, n = 0.03, 1.5
    surface = LensSurface(
        radius=radius,
        thickness=n * radius / (n - 1),
        material=model_glass_name(n, 60.0),
        is_stop=True,
    )
    at_d = dict(wavelengths=[D_LINE], analysis_settings={"wavelength": D_LINE})
    lens = LensData(surfaces=[surface], image_na=0.6, **at_d)
    height = n * radius / (n - 1) * math.tan(math.asin(0.6 / n))
    assert pupil(lens) == pytest.approx(2 * height, rel=1e-12)
    # and the F-number of that cone includes the index
    lens = LensData(surfaces=[surface], working_f_number=2, **at_d)
    # 1 / (2 n tan U) = 2 with n tan U = y (n - 1) / R
    assert pupil(lens) == pytest.approx(2 * radius / (n - 1) / (2 * 2), rel=1e-12)


def test_real_object_ray_has_the_object_na():
    """With the stop in front of the lens nothing bends the ray to its edge,
    so the real ray leaves at sin U = NA too. (Behind a lens the real ray to
    the stop's edge leaves at a slightly different angle, as with any
    aperture given paraxially.)"""
    from optics.analysis import _real_marginal_sin

    lens = singlet(object_na=0.08, object_distance=S)
    stop = LensSurface(radius=0, thickness=0.005, is_stop=True)
    lens.surfaces[2].is_stop = False
    lens = lens.model_copy(update={"surfaces": [stop, *lens.surfaces]})
    system = to_system(LensData.model_validate(lens.model_dump()))
    assert _real_marginal_sin(system, image_side=False) == pytest.approx(
        0.08, rel=1e-9
    )


def test_telecentric_object_space():
    """With the stop at the rear focus the entrance pupil is at infinity; the
    object NA still sets the stop: height F tan U there."""
    lens = LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=F, thickness=F),
            LensSurface(radius=0, thickness=0.1, is_stop=True),
        ],
        object_distance=F,
        object_na=0.1,
    )
    slope = math.tan(math.asin(0.1))
    assert resolve(lens).surfaces[1].semi_diameter == pytest.approx(
        F * slope, rel=1e-12
    )
    frozen = with_pupil_diameter(lens)
    assert aperture_of(frozen) is None
    assert frozen.surfaces[1].semi_diameter == pytest.approx(F * slope, rel=1e-12)


@pytest.mark.parametrize(
    "aperture, message",
    [
        ({"object_na": 0.1}, "no object-space NA"),
        ({"image_na": 1.0}, "must be below the index"),
        ({"object_na": 1.2, "object_distance": S}, "must be below the index"),
        ({"working_f_number": 4, "object_distance": F}, "image is at infinity"),
    ],
)
def test_apertures_that_do_not_exist(aperture, message):
    lens = singlet(**aperture)
    if aperture.get("object_distance") == F:
        lens = ideal(object_distance=S, working_f_number=4)
        lens.object_distance = F
    with pytest.raises(ValueError, match=message):
        to_system(lens)


def test_afocal_lens_has_no_f_number():
    lens = LensData(
        surfaces=[
            LensSurface(surface_type="paraxial", focal_length=F, thickness=2 * F),
            LensSurface(
                surface_type="paraxial", focal_length=F, thickness=F, is_stop=True
            ),
        ],
        image_f_number=4,
    )
    with pytest.raises(ValueError, match="afocal"):
        to_system(lens)


def test_one_aperture_only():
    with pytest.raises(ValueError, match="one way only"):
        singlet(image_f_number=4, entrance_pupil_diameter=0.01)
    with pytest.raises(ValueError, match="image F-number must be positive"):
        singlet(image_f_number=0)
    lens = singlet(image_f_number=4)
    set_aperture(lens, "image_na", 0.1)
    assert aperture_of(lens) == ("image_na", 0.1)
    set_aperture(lens, None, None)
    assert aperture_of(lens) is None


def test_a_solve_for_the_same_angle_is_explained():
    lens = singlet(image_f_number=4)
    lens.surfaces[1].solves = {"radius": {"kind": "f_number", "target": 5}}
    with pytest.raises(ValueError, match="already fixes the marginal"):
        resolve(LensData.model_validate(lens.model_dump()))


def test_held_while_optimizing():
    lens = singlet(image_f_number=5, field_angle=0.02)
    lens.surfaces[0].variables = ["radius"]
    lens.surfaces[1].variables = ["radius"]
    before = pupil(lens)
    lens.constraints = [{"kind": "efl", "target": 0.06}]
    out = optimize(LensData.model_validate(lens.model_dump()), max_iterations=15)["lens"]
    fo = rt.first_order(to_system(out))
    assert fo.efl == pytest.approx(0.06, rel=1e-6)
    assert fo.f_number == pytest.approx(5, rel=1e-12)
    assert abs(pupil(out) - before) > 1e-3  # the pupil followed the focal length


def zoomed(**kw) -> LensData:
    return singlet(
        configuration_names=["far", "near"],
        zoom=[ZoomRow(parameter="object_distance", values=[0.4, 0.2])],
        **kw,
    )


def test_held_in_every_configuration():
    lens = zoomed(working_f_number=6)
    for k in range(2):
        fo = rt.first_order(configuration_system(lens, k))
        assert fo.working_f_number == pytest.approx(6, rel=1e-12)
    lens = singlet(
        configuration_names=["fast", "slow"],
        zoom=[ZoomRow(parameter="image_f_number", values=[4, 8])],
    )
    got = [rt.first_order(configuration_system(lens, k)).f_number for k in range(2)]
    assert got == pytest.approx([4, 8], rel=1e-12)


def test_pupil_diameter_of_every_configuration():
    lens = zoomed(working_f_number=6)
    fixed = with_pupil_diameter(lens)
    assert aperture_of(fixed)[0] == "entrance_pupil_diameter"
    for k in range(2):
        a = rt.first_order(configuration_system(lens, k))
        b = rt.first_order(configuration_system(fixed, k))
        assert b.entrance_pupil_semi_diameter == pytest.approx(
            a.entrance_pupil_semi_diameter, rel=1e-12
        )


def test_errors_and_temperature_do_not_resize_the_pupil():
    """A lens at F/5 is made with one stop: tolerances and temperature give
    what they give for the pupil diameter it has when perfect."""
    lens = singlet(image_f_number=5, field_angle=0.02)
    same = singlet(entrance_pupil_diameter=pupil(lens), field_angle=0.02)
    tolerances = [Tolerance(kind="DLT", surface=0, limit=1e-4)]
    a, b = (analyze(x, tolerances).to_dict() for x in (lens, same))
    assert a["nominal_rms"] == pytest.approx(b["nominal_rms"], rel=1e-9)
    assert a["rss_increase"] == pytest.approx(b["rss_increase"], rel=1e-9)
    ta, tb = (environment_table(x, [20.0, 60.0]) for x in (lens, same))
    assert ta[1]["rms_wavefront"] == pytest.approx(tb[1]["rms_wavefront"], rel=1e-9)


FILES = [(LF.write_codev, LF.read_codev), (LF.write_zemax, LF.read_zemax)]


@pytest.mark.parametrize("write, read", FILES, ids=["seq", "zmx"])
@pytest.mark.parametrize("distance", [None, S])
@pytest.mark.parametrize("kind", APERTURE_KINDS)
def test_files_keep_the_aperture(kind, distance, write, read):
    if kind == "object_na" and distance is None:
        pytest.skip("an object at infinity has no object NA")
    value = {"entrance_pupil_diameter": 0.01, "image_na": 0.1, "object_na": 0.05}
    lens = singlet(**{kind: value.get(kind, 5.0)}, object_distance=distance)
    text, warnings = write(lens)
    again = read(text).lens
    assert pupil(again) == pytest.approx(pupil(lens), rel=1e-12)
    changed = {
        # FNO is the working F-number, the same number only at infinity
        (LF.write_codev, "image_f_number", None): "working_f_number",
        (LF.write_codev, "image_f_number", S): "entrance_pupil_diameter",
        (LF.write_zemax, "image_na", None): "working_f_number",
        (LF.write_zemax, "image_na", S): "working_f_number",
    }.get((write, kind, distance), kind)
    assert aperture_of(again)[0] == changed
    told = any("aperture" in w for w in warnings)
    assert told == (changed != kind and not (kind == "image_f_number" and distance is None))


def test_codev_zoomed_aperture():
    lens = singlet(
        configuration_names=["fast", "slow"],
        zoom=[ZoomRow(parameter="image_na", values=[0.12, 0.06])],
    )
    text, _ = LF.write_codev(lens)
    assert "ZOO NA 0.12 0.06" in text
    row = LF.read_codev(text).lens.zoom[0]
    assert (row.parameter, row.values) == ("image_na", [0.12, 0.06])


def test_codev_aperture_that_varies_is_written_per_position():
    """An image F-number at two finite distances: the pupil that gives it,
    in each position where the focal length differs."""
    lens = singlet(
        image_f_number=5,
        object_distance=S,
        configuration_names=["a", "b"],
        zoom=[ZoomRow(surface=0, parameter="radius", values=[0.04, 0.05])],
    )
    text, warnings = LF.write_codev(lens)
    assert any("entrance pupil diameter" in w for w in warnings)
    again = LF.read_codev(text).lens
    for k in range(2):
        fo = rt.first_order(configuration_system(again, k))
        assert fo.f_number == pytest.approx(5, rel=1e-12)
