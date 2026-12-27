"""
Rays that travel backwards between two surfaces of a lens.

Where two surfaces cross inside the beam, the next surface lies behind the
last one for the rays outside the crossing: they reach it at a negative
distance, and that part of the glass (or air) counts negatively in the
optical path. Such a lens cannot be made with the full aperture, but it is
what the prescription says, and patents print a few: ray-optics and Optiland
trace these rays too (test_reference_programs, test_reference_wavefront).
"""

import math

import numpy as np
import pytest

from optics import _fasttrace as ft
from optics import raytrace as rt
from optics.lens_data import LensData, LensSurface, to_system

needs_numba = pytest.mark.skipif(not ft.AVAILABLE, reason="Numba is not installed")
TRACES = [
    pytest.param(rt.trace_bundle, marks=needs_numba, id="compiled"),
    pytest.param(rt._trace_bundle, id="numpy"),
]

#: A plano-convex lens 1 mm thick whose 50 mm sphere falls 1 mm at a height
#: of 9.95 mm: above that its back surface lies in front of the flat one.
N, T, R = 1.5, 1e-3, 0.05
CROSSING = math.sqrt(R**2 - (R - T) ** 2)


def crossing_lens(**back) -> rt.Sequence:
    lens = LensData(
        surfaces=[
            LensSurface(
                thickness=T, material=f"MODEL:{N}:60", semi_diameter=0.02, is_stop=True
            ),
            LensSurface(**{"radius": -R, "thickness": 0.1, "semi_diameter": 0.02, **back}),
        ],
        wavelengths=[587.5618e-9],
    )
    return rt.build_sequence(to_system(lens))


@pytest.mark.parametrize("trace", TRACES)
@pytest.mark.parametrize("y", [0.5 * CROSSING, 1.2 * CROSSING, 1.8 * CROSSING])
def test_a_ray_reaches_a_surface_behind_the_last_one(trace, y):
    seq = crossing_lens()
    index = seq.surfaces[0].n_after
    start = -0.01
    with np.errstate(all="ignore"):
        b = trace(seq, np.array([[0.0, y, start]]), np.array([[0.0, 0.0, 1.0]]), False)
    assert b.valid.all()

    # parallel to the axis, the ray meets the sphere at its own height
    sag = -(R - math.sqrt(R**2 - y**2))
    assert b.points[0, 2] == pytest.approx([0.0, y, T + sag], abs=1e-15)
    assert (T + sag < 0) == (y > CROSSING)
    # Snell's law at the sphere, whose normal is at asin(y / R) to the axis
    normal = math.asin(y / R)
    bend = math.asin(index * y / R) - normal
    assert b.directions[0] == pytest.approx([0.0, -math.sin(bend), math.cos(bend)], abs=1e-14)
    # the path in the glass is negative beyond the crossing
    image = seq.image_z
    path = -start + index * (T + sag) + (image - T - sag) / math.cos(bend)
    assert b.opl[0] == pytest.approx(path, abs=1e-14)


@pytest.mark.parametrize("trace", TRACES)
def test_a_ray_reaches_an_asphere_behind_the_last_surface(trace):
    a4 = -20.0
    seq = crossing_lens(surface_type="even_asphere", aspheric_coefficients=[a4])
    y = 1.2 * CROSSING
    with np.errstate(all="ignore"):
        b = trace(seq, np.array([[0.0, y, -0.01]]), np.array([[0.0, 0.0, 1.0]]), False)
    assert b.valid.all()
    z = T - (R - math.sqrt(R**2 - y**2)) + a4 * y**4
    assert z < 0
    assert b.points[0, 2] == pytest.approx([0.0, y, z], abs=1e-12)


def test_bracketing_searches_backwards_only_when_nothing_lies_ahead():
    def roots(*at):
        return lambda t: math.prod(t - r for r in at)

    assert rt._bracket_root(roots(-0.4), 1.0, 3.0) == pytest.approx(-0.4, abs=1e-12)
    assert rt._bracket_root(roots(-0.4, 0.7), 1.0, 3.0) == pytest.approx(0.7, abs=1e-12)
    # behind, the nearest crossing is the one the ray meets
    assert rt._bracket_root(roots(-0.4, -1.3), 1.0, 3.0) == pytest.approx(-0.4, abs=1e-12)
    # the whole search range lies behind
    assert rt._bracket_root(roots(-2.2), -2.0, 0.5) == pytest.approx(-2.2, abs=1e-12)
    assert math.isnan(rt._bracket_root(lambda t: 1.0, 1.0, 3.0))


@pytest.mark.parametrize("name", [
    pytest.param("_bracket_root", marks=needs_numba), "_bracket_root_impl",
])
@pytest.mark.parametrize("figure", [None, (0.3, 0.2, -0.5, 40.0)], ids=["", "figured"])
def test_the_compiled_bracketing_does_the_same(name, figure, monkeypatch):
    if name.endswith("_impl"):
        monkeypatch.setattr(ft, "_sag_grad", ft._sag_grad_impl)
        monkeypatch.setattr(ft, "_first_root", ft._first_root_impl)
    seq = crossing_lens(surface_type="even_asphere", aspheric_coefficients=[-20.0])
    if figure:  # an error of the surface, as tolerancing gives it
        seq.surfaces[1].shape = rt.FiguredShape(seq.surfaces[1].shape, figure)
    y = 1.2 * CROSSING
    sag = float(seq.surfaces[1].shape.sag(np.zeros(1), np.array([y]))[0])
    c, k = ft._pack(seq)[1:3]
    skind, cnt, even, odd, xyij, xya, rn = ft._pack(seq)[10:17]
    errors = ft._pack(seq)[-1]
    with np.errstate(all="ignore"):
        t = getattr(ft, name)(
            skind[1], c[1], k[1], 0.0, y, -T, 0.0, 0.0, 1.0, T,
            even, odd, xyij, xya, rn[1], cnt, errors, 1,
        )  # fmt: skip
    assert t == pytest.approx(T + sag, abs=1e-12)
    assert t < 0


def test_an_automatic_aperture_does_not_take_the_place_of_the_stop():
    # The back of this thin meniscus lies in front of its front off axis, so
    # the marginal ray meets it lower than its paraxial height. The engine
    # takes the surface that limits the paraxial beam for the stop: the
    # automatic aperture must let that beam through too, or the stop is
    # replaced by a plane away from the surface the lens has it on.
    lens = LensData(
        surfaces=[
            LensSurface(radius=-0.2, thickness=1e-7, material=f"MODEL:{N}:60", is_stop=True),
            LensSurface(radius=-0.04, thickness=0.1),
        ],
        wavelengths=[587.5618e-9],
        entrance_pupil_diameter=0.01,
    )
    system = to_system(lens)
    seq = rt.build_sequence(system)
    assert [s.kind for s in seq.surfaces] == ["refract", "refract"]
    assert seq.stop_index == 0
    marginal = rt.first_order(system, seq=seq).marginal
    assert seq.surfaces[1].semi_aperture >= abs(marginal.y[1])
