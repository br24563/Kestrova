"""
Huygens PSF and MTF against Optiland's.

tools/reference_huygens.py runs Optiland on CASES (slow and fast, on and off the
axis, three wavelengths, tilted and curved image surfaces, a three-mirror
anastigmat) and commits what it computes (tests/references/huygens). See that
file for what "own" and "weighted" are.

Optiland's own Huygens PSF gives every ray the same strength. That is right for
a slow lens only: the paraboloids, whose focus is known in closed form, show it.
So its PSF is compared with Kestrova's sum with equal strengths, and Kestrova's
own with the "weighted" sum, by Optiland's kernel over Optiland's rays.
"""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from optics import huygens as H
from optics.fields import resolve_fields
from optics.lens_data import LensSurface, to_system
from tests.corpus import all_lenses
from tests.test_huygens import WL, focal_field, paraboloid, spectrum_mtf
from tools.compact_json import input_digest
from tools.reference_huygens import CASES, OUT
from tools.reference_inputs import OUT as INPUTS
from tools.reference_inputs import design_lenses

RESULTS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json")}
DESIGNS = dict(design_lenses())

#: Largest differences allowed, as shares of a perfect image's peak. Optiland's
#: square grid of rays has a ragged edge, 301 across.
SAME = 4e-4
#: Kestrova starts every wavelet the same distance before the image, Optiland on
#: a sphere about the chief ray's point. The two differ where the blur is not
#: small beside that distance, 0.93 mm for this lens of 1 mm focal length; with
#: the sphere put into Kestrova's sum 1.4e-4 is left.
NEAR_PUPIL = {"microscope-edge": 1.2e-3}


def lens_system(name):
    case = CASES[name]
    if "paraboloid" in case:
        return paraboloid(case["paraboloid"], stop=0.15)
    if "tilts" in case:
        return to_system(dict(all_lenses())[case["tilts"]])
    lens = DESIGNS[case["lens"]].model_copy(deep=True)
    if case.get("tilt"):
        tilt = math.radians(case["tilt"])
        lens.surfaces.append(LensSurface(surface_type="coordinate_break", tilt_x=tilt))
    return to_system(lens)


def field_of(name, system):
    tracing, fields = resolve_fields(system)
    place = CASES[name].get("field", 0.0)
    if "tilts" in CASES[name]:
        return tracing, fields[place]
    return tracing, replace(fields[-1], hx=0.0, hy=place)


def compare(name: str) -> dict:
    """
    The largest differences from Optiland's PSFs over the grid and the
    wavelengths, as shares of a perfect image's peak: "weighted" and "own" as
    above, with the exit pupil at Optiland's distance (its own PSF puts one that
    lies beyond the image as far before it); "as_is", Optiland's own
    from what huygens_psf gives; and "pupil", how much of that is the distance of
    the exit pupil. "peak" is the lowest peak of the wavelengths, "chief_mm" the
    largest distance between the chief rays' points.
    """
    case, theirs = CASES[name], RESULTS[name]
    system = lens_system(name)
    tracing, field = field_of(name, system)
    radius = case.get("radius")
    reference = H.Beam(tracing, field, system.analysis_settings.wavelength)
    patch = H._patch(reference.seq, *reference.chief(), radius and radius * 1e-3)
    axis = np.linspace(-1, 1, theirs["points"]) * theirs["half_mm"] * 1e-3
    seq = reference.seq

    def values(v):
        if not radius:
            return v.intensity(patch, axis, axis) / v.ideal_peak
        # Optiland's points are even in the surface's own axes, not in the
        # touching plane: one by one
        at = np.array(theirs["centre"]) * 1e-3
        X, Y = np.meshgrid(at[0] + axis, at[1] + axis)
        c = 1e3 / radius
        Z = c * (X**2 + Y**2) / (1 + np.sqrt(1 - c * c * (X**2 + Y**2)))
        world = seq.image_origin + np.stack([X, Y, Z], -1) @ seq.image_rotation.T
        local = (world - patch.origin) @ patch.axes
        rows = [[v.intensity(patch, p[:1], p[1:2])[0, 0] for p in row] for row in local]
        return np.array(rows) / v.ideal_peak

    out: dict = dict.fromkeys(("weighted", "own", "as_is", "pupil", "chief_mm"), 0.0)
    out["peak"] = 1.0
    for w in theirs["waves"]:
        beam = H.Beam(tracing, field, w["wavelength_um"] * 1e-6)
        as_is = beam.wavelets(patch, 90)
        assert as_is.passed == pytest.approx(1, abs=1e-9)

        def with_pupil(distance_mm):
            other = H.Beam(tracing, field, beam.wavelength)
            other._curvature = 1e3 / distance_mm
            return other.wavelets(patch, 90)

        R = w["exit_pupil_mm"]
        same = with_pupil(R)
        if not radius:
            point = (beam.chief()[0] - seq.image_origin) @ seq.image_rotation
            off = float(np.abs(point[:2] * 1e3 - w["chief"]).max())
            out["chief_mm"] = max(out["chief_mm"], off)
        mine, moved = values(as_is), values(same)
        pairs = {"weighted": (moved, w["weighted"]), "pupil": (moved, mine)}
        if w["own"] is not None:
            # Optiland's 1 is the axis's perfect peak, at the axis's distance
            height = math.hypot(*w["chief"])
            axial = math.sqrt(R * R - height**2)
            if radius:  # the chief ray ends on the curved surface
                axial -= radius - math.copysign(math.sqrt(radius**2 - height**2), radius)
            own = np.array(w["own"]) * R * R / axial**2
            equal = replace(with_pupil(abs(R)), weight=beam.nodes(90)[2])
            pairs |= {"own": (values(equal), own), "as_is": (mine, own)}
        for key, (a, b) in pairs.items():
            out[key] = max(out[key], float(np.abs(np.subtract(a, b)).max()))
        out["peak"] = min(out["peak"], float(mine.max()))
    if theirs["waves"][0]["own"] is None:
        out["own"] = out["as_is"] = None
    return out


def test_every_case_has_results():
    assert set(RESULTS) == set(CASES)
    designs = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    for name, case in CASES.items():
        same = json.loads(json.dumps(case)) == RESULTS[name]["case"]
        assert same, f"{name} changed: rerun tools/reference_huygens.py"
        if "lens" in case:
            text = (INPUTS / "design" / f"{case['lens']}.zmx").read_text(encoding="utf-8")
            assert RESULTS[name]["input_sha256"] == input_digest(text, designs[case["lens"]])


@pytest.mark.parametrize("name", CASES)
def test_psf(name):
    r = compare(name)
    assert r["chief_mm"] < 1e-9
    allowed = NEAR_PUPIL.get(name, SAME)
    assert r["weighted"] < allowed
    if name == "anastigmat":  # Optiland's class cannot be used on it
        assert r["own"] is None
        assert r["pupil"] < 1e-6  # both measure the distance from chief rays
    else:
        assert r["own"] < allowed


@pytest.mark.parametrize("name", ["paraboloid-slow", "paraboloid-fast"])
def test_who_is_right_at_a_large_aperture(name):
    """The closed form of the focus of a paraboloid: Kestrova agrees with it,
    and Optiland's equal strengths do not at NA 0.93."""
    angle, theirs = CASES[name]["paraboloid"], RESULTS[name]
    axis = np.linspace(-1, 1, theirs["points"]) * theirs["half_mm"] * 1e-3
    exact = np.abs(focal_field(angle, np.hypot(*np.meshgrid(axis, axis)), 0.0)) ** 2
    own = np.abs(np.array(theirs["waves"][0]["own"]) - exact).max()
    weighted = np.abs(np.array(theirs["waves"][0]["weighted"]) - exact).max()
    mine = H.huygens_psf(paraboloid(angle, stop=0.15), 0, len(axis), theirs["half_mm"])
    mine = np.abs(np.array(mine["psf"]) * mine["peak_strehl"] - exact).max()
    assert mine < 1e-6 and weighted < 2e-3
    assert own < 2e-3 if name == "paraboloid-slow" else own > 0.02


def mtf_comparison(name: str) -> list[dict]:
    """By number of image points: the largest difference of Optiland's Huygens
    MTF from Kestrova's at the reference wavelength and, for a paraboloid, of
    both from the exact one."""
    system = lens_system(name)
    lam = system.analysis_settings.wavelength
    system = system.model_copy(update={"wavelengths": [lam], "wavelength_weights": None})
    place = CASES[name].get("field", 0.0)
    fields = resolve_fields(system)[1]
    k = min(range(len(fields)), key=lambda i: abs(fields[i].hy - place))
    out = []
    for m in RESULTS[name]["mtf"]:
        mine = H.huygens_mtf(system, k, m["frequency"], compare=False)
        row = {"image_size": m["image_size"], "error": mine["error"]}
        row["difference"] = max(
            float(np.abs(np.subtract(mine[d], m[d])).max()) for d in ("tangential", "sagittal")
        )
        if "paraboloid" in CASES[name]:
            angle = CASES[name]["paraboloid"]
            u = np.array(m["frequency"]) * 1e3 * WL / (2 * math.sin(angle))
            keep = u < 0.98
            exact = spectrum_mtf(angle, u[keep], lambda t: 2 / (1 + np.cos(t)))
            for key, curve in (("kestrova", mine), ("optiland", m)):
                off = np.abs(np.array(curve["tangential"])[keep] - exact)
                row[key] = float(off.max())
        out.append(row)
    return out


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if c.get("mtf")])
def test_mtf(name):
    """Optiland leaves out the light beyond its image area, so its MTF is too
    high; the error falls as the area grows and is not reported."""
    rows = mtf_comparison(name)
    assert [r["image_size"] for r in rows] == [128, 256, 512]
    differences = [r["difference"] for r in rows]
    if name != "paraboloid-fast":  # there the strengths differ as well
        assert differences[0] > differences[1] > differences[2]
        assert differences[2] < 0.01
    if "paraboloid" in CASES[name]:
        assert all(r["kestrova"] < 1e-3 for r in rows)
        assert rows[0]["optiland"] > 0.01
