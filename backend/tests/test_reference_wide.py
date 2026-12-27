"""
Light from 90 degrees off axis and more, against ray-optics and Optiland.

Neither program takes such a field, but both can trace its rays:
tools/reference_wide.py gives them the corpus fisheye (US 7,046,458, 92.5
degrees) and a meniscus of two aspheres by their own Python API, with rays
stated by a point and a direction, and commits where they meet every surface
(tests/references/wide).
"""

import json
import math

import numpy as np
import pytest

from optics import _fasttrace as ft
from optics import lens_data as ld
from optics import raytrace as rt
from optics.lens_data import LensData, LensSurface
from optics.materials import model_glass_name
from optics.models import AnalysisSettings
from tests.corpus import build_lens, corpus_entries
from tools.reference_wide import D_LINE_NM, OUT, rays, systems

MM = 1e-3
SYSTEMS = systems()
RESULTS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json")}
PROGRAMS = ("rayoptics", "optiland")
#: What a double leaves of lengths of a few hundred millimetres.
NEAR_MM = 1e-11
NEAR_DIRECTION = 1e-12


def lens_of(system: dict) -> LensData:
    """The system in Kestrova's lens data."""
    rows = [
        LensSurface(
            radius=row["r"] * MM,
            conic=row.get("k", 0.0),
            thickness=row["t"] * MM,
            material=model_glass_name(row["n"], 50.0) if "n" in row else None,
            **(
                {
                    "surface_type": "even_asphere",
                    "aspheric_coefficients": [row["a"][0] * 1e9, row["a"][1] * 1e15],
                }
                if "a" in row
                else {}
            ),
        )
        for row in system["rows"]
    ]
    rows[0].is_stop = True
    wl = D_LINE_NM * 1e-9
    return LensData(
        surfaces=rows,
        entrance_pupil_diameter=1.0 * MM,
        wavelengths=[wl],
        analysis_settings=AnalysisSettings(wavelength=wl),
    )


def kestrova(system: dict, trace=rt.trace_bundle) -> dict:
    """The rays' points on every surface that bends them and on the image
    plane, each in its own frame (mm), directions there and paths (mm)."""
    seq = rt.build_sequence(ld.to_system(lens_of(system)))
    p0, d0 = rays(system)
    b = trace(seq, p0 * MM, d0, False)
    assert b.valid.all()
    points = b.points[:, 1:].copy()
    vertices = [s.origin[2] for s in seq.surfaces] + [seq.image_origin[2]]
    points[:, :, 2] -= vertices
    return {"points": points / MM, "directions": b.directions, "paths": b.opl / MM}


def kept(system: dict) -> list[int]:
    """The rows Kestrova traces: planes in air are left out."""
    rows = system["rows"]
    before = [1.0, *[row.get("n", 1.0) for row in rows]]
    bends = [i for i, row in enumerate(rows) if row["r"] or before[i] != before[i + 1]]
    return [*bends, len(rows)]


def test_every_system_has_results():
    assert set(RESULTS) == set(SYSTEMS)
    for name, system in SYSTEMS.items():
        same = json.loads(json.dumps(system)) == RESULTS[name]["system"]
        assert same, f"{name} changed: rerun tools/reference_wide.py"


def test_which_rays_a_program_has_no_value_for():
    """Only ray-optics, on the aspheres from 89 degrees: its search starts at
    the ray's nearest point to the vertex, where such a ray runs along the
    surface, and ends in 'missed surface'."""
    missing = {
        (name, p): RESULTS[name]["programs"][p].get("not_traced", [])
        for name in RESULTS
        for p in PROGRAMS
    }
    angles = np.repeat([f[0] for f in SYSTEMS["aspheric-front"]["fields"]], 17)
    assert missing.pop(("aspheric-front", "rayoptics")) == np.flatnonzero(angles >= 89).tolist()
    assert not any(missing.values())


def compare(name: str, trace=rt.trace_bundle) -> dict[str, list[dict]]:
    """For each program and field the number of rays and the largest
    differences from Kestrova: points (on every surface) and paths in mm."""
    system = SYSTEMS[name]
    mine = kestrova(system, trace)
    use = kept(system)
    assert mine["points"].shape[1] == len(use)
    out: dict[str, list[dict]] = {}
    for program, theirs in RESULTS[name]["programs"].items():
        out[program] = []
        for k, field in enumerate(system["fields"]):
            have = [i for i in range(17 * k, 17 * k + 17) if theirs["paths"][i] is not None]
            row = {"angle": field[0], "azimuth": field[1], "rays": len(have)}
            if have:
                points = np.array([theirs["points"][i] for i in have])[:, use]
                row["points"] = float(np.abs(points - mine["points"][have]).max())
                for key in ("directions", "paths"):
                    other = np.array([theirs[key][i] for i in have])
                    row[key] = float(np.abs(other - mine[key][have]).max())
            out[program].append(row)
    return out


@pytest.mark.parametrize(
    "trace",
    [
        pytest.param(
            rt.trace_bundle,
            marks=pytest.mark.skipif(not ft.AVAILABLE, reason="Numba is not installed"),
            id="compiled",
        ),
        pytest.param(rt._trace_bundle, id="numpy"),
    ],
)
@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_kestrova_agrees(name, trace):
    compared = 0
    for program, rows in compare(name, trace).items():
        for r in rows:
            compared += r["rays"]
            if r["rays"]:
                assert r["points"] <= NEAR_MM and r["paths"] <= NEAR_MM, (program, r)
                assert r["directions"] <= NEAR_DIRECTION, (program, r)
    assert compared == {"us7046458-ex1": 204, "aspheric-front": 102}[name]


def test_the_corpus_lens_sends_its_fields_where_the_programs_do():
    """The lens file's own rays: aimed at 92.5 degrees, the chief ray passes
    the first surface where the compared beams were aimed, and the beams' own
    rays, traced through the lens as it is built, are the compared ones."""
    entry = next(e for e in corpus_entries() if e["id"] == "us7046458-ex1")
    lens = build_lens(entry).model_copy(update={"fields": None, "field_type": None})
    lens = lens.model_copy(update={"field_angle": math.radians(92.5)})
    system = ld.to_system(lens)
    with np.errstate(all="ignore"):
        b, seq, _ = rt.trace_field_rays(system, 0.0, 1.0, [0.0], [0.0])
    assert b.points[0, 1] / MM == pytest.approx([0.0, -13.577, 3.405], abs=1e-3)
    p0, d0 = rays(SYSTEMS["us7046458-ex1"])
    c = rt.trace_bundle(seq, p0 * MM, d0, clip=False)
    # the lens file has its stop, a plane in air, as a surface of its own
    stop = seq.stop_index
    use = kept(SYSTEMS["us7046458-ex1"])[:-1]
    theirs = RESULTS["us7046458-ex1"]["programs"]["optiland"]["points"]
    points = np.array(theirs)[:, use, :2]
    mine = np.delete(c.points[:, 1:-1, :2], stop, axis=1) / MM
    np.testing.assert_allclose(mine, points, rtol=0, atol=NEAR_MM)
