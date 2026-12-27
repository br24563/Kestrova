"""
Surfaces tilted by themselves and mirrors that bend the axis, against
ray-optics and Optiland (OPTICS.md, "Tilted and decentered surfaces").

tools/reference_tilts.py gives both programs the same systems by their own
Python API, traces the same rays with their tracers, and commits what they
compute (tests/references/tilts). It also settles, with Kestrova's trace, how
the columns of US 4,265,510's garbled table belong together.
"""

import itertools
import json
import math

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.lens_data import LensData, LensSurface
from optics.materials import model_glass_name
from optics.models import AnalysisSettings, FieldPoint
from tests.corpus import build_lens, corpus_entries
from tools.reference_tilts import D_LINE_NM, OUT, rays, systems

MM = 1e-3
SYSTEMS = systems()
RESULTS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json")}
PROGRAMS = ("rayoptics", "optiland")
#: Thresholds: what a double leaves of paths of a few hundred millimetres.
NEAR_MM = 1e-10
NEAR_DIRECTION = 1e-12


def lens_of(system: dict) -> LensData:
    """The system in Kestrova's lens data."""

    def moved(row: dict) -> dict:
        d, a = row.get("d", (0, 0, 0)), row.get("a", (0, 0, 0))
        names = zip("xyz", d, a)
        out = {}
        for axis, shift, tilt in names:
            out[f"decenter_{axis}"] = shift * MM
            out[f"tilt_{axis}"] = math.radians(tilt)
        first = row.get("first") == "tilt"
        out["break_order"] = "tilt_then_decenter" if first else "decenter_then_tilt"
        return out

    rows = []
    for row in system["rows"]:
        n = row.get("n")
        glass = None if n is None else "MIRROR" if n == "mirror" else model_glass_name(n, 50.0)
        rows.append(
            LensSurface(
                radius=row.get("r", 0.0) * MM,
                conic=row.get("k", 0.0),
                thickness=row["t"] * MM,
                material=glass,
                axis_after="bend" if row.get("bend") else "return",
                **moved(row),
            )
        )
    if system.get("image"):
        rows.append(LensSurface(surface_type="coordinate_break", **moved(system["image"])))
    rows[0].is_stop = True
    wl = D_LINE_NM * 1e-9
    return LensData(
        surfaces=rows,
        entrance_pupil_diameter=2 * system["semi"] * MM,
        fields=[FieldPoint()],
        field_type="angle",
        wavelengths=[wl],
        analysis_settings=AnalysisSettings(wavelength=wl),
    )


def kestrova(system: dict) -> dict:
    seq = rt.build_sequence(ld.to_system(lens_of(system)))
    p0, d0 = rays(system)
    b = rt.trace_bundle(seq, p0 * MM, d0, clip=False)
    assert b.valid.all()
    points, directions = rt._to_local(
        seq.image_origin, seq.image_rotation, b.image, b.directions
    )
    return {"points": points[:, :2] / MM, "directions": directions, "paths": b.opl / MM}


def test_every_system_has_results():
    assert set(RESULTS) == set(SYSTEMS)
    for name, system in SYSTEMS.items():
        same = json.loads(json.dumps(system)) == RESULTS[name]["system"]
        assert same, f"{name} changed: rerun tools/reference_tilts.py"
    left_out = [
        (name, p) for name in RESULTS for p in PROGRAMS if "error" in RESULTS[name]["programs"][p]
    ]
    assert left_out == [("two-tilts", "rayoptics")]


def compare(name: str) -> dict[str, dict]:
    """For each program its error, or the largest differences from Kestrova
    in where the rays land (mm), their directions and their paths (mm)."""
    mine = kestrova(SYSTEMS[name])
    out: dict[str, dict] = {}
    for program, theirs in RESULTS[name]["programs"].items():
        if "error" in theirs:
            out[program] = {"error": theirs["error"]}
            continue
        out[program] = {"rays": len(theirs["points"])}
        for key in ("points", "directions", "paths"):
            a, b = np.asarray(mine[key]), np.asarray(theirs[key])
            assert a.shape == b.shape
            out[program][key] = float(np.abs(a - b).max())
    return out


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_kestrova_agrees(name):
    compared = [r for r in compare(name).values() if "error" not in r]
    assert compared
    for r in compared:
        assert r["rays"] == 17 * len(SYSTEMS[name]["fields"])
        assert r["points"] <= NEAR_MM and r["paths"] <= NEAR_MM, r
        assert r["directions"] <= NEAR_DIRECTION, r


ENTRY = next(e for e in corpus_entries() if e["id"] == "us4265510-sys10")


def test_the_corpus_lens_is_the_compared_system():
    """The lens file's stop, breaks and fields give the same rays."""
    lens = build_lens(ENTRY)
    system = ld.to_system(lens)
    seq = rt.build_sequence(system)
    p0, d0 = rays(SYSTEMS["us4265510-sys10"])
    b = rt.trace_bundle(seq, p0 * MM, d0, clip=False)
    points, _ = rt._to_local(seq.image_origin, seq.image_rotation, b.image, b.directions)
    theirs = RESULTS["us4265510-sys10"]["programs"]["optiland"]["points"]
    np.testing.assert_allclose(points[:, :2] / MM, theirs, rtol=0, atol=NEAR_MM)


def blur(tilts, decenters, sign_tilt=1, sign_decenter=1, sign_field=1) -> float:
    """Mean over the field of the rms spot radius, in units of 1e-6 of the
    design's length, with the columns of tilts and decenters so assigned."""
    system = json.loads(json.dumps(SYSTEMS["us4265510-sys10"]))
    moved = [*system["rows"][1:], system["image"]]
    for row, a, d in zip(moved, tilts, decenters):
        row["a"], row["d"] = (sign_tilt * a, 0, 0), (0, sign_decenter * d, 0)
    system["fields"] = [(x, sign_field * y) for x, y in system["fields"]]
    seq = rt.build_sequence(ld.to_system(lens_of(system)))
    p0, d0 = rays(system)
    b = rt.trace_bundle(seq, p0 * MM, d0, clip=False)
    if not b.valid.all():
        return math.inf
    points, _ = rt._to_local(seq.image_origin, seq.image_rotation, b.image, b.directions)
    each = points[:, :2].reshape(len(system["fields"]), -1, 2)
    spread = each - each.mean(axis=1, keepdims=True)
    return float(np.sqrt((spread**2).sum(axis=2).mean(axis=1)).mean() / 0.1 * 1e6)


def test_the_printed_columns_of_the_patent_give_the_sharpest_image():
    """Its table lost its columns. Of the 36 ways to give the three tilts and
    the three decenters to the three surfaces, with either sign of each and
    of the field, the one read is clearly the best."""
    rows = [*SYSTEMS["us4265510-sys10"]["rows"][1:], SYSTEMS["us4265510-sys10"]["image"]]
    tilts, decenters = [r["a"][0] for r in rows], [r["d"][1] for r in rows]
    signs = list(itertools.product((1, -1), repeat=3))
    found = {
        (a, d, s): blur([tilts[i] for i in a], [decenters[i] for i in d], *s)
        for a in itertools.permutations(range(3))
        for d in itertools.permutations(range(3))
        for s in signs
    }
    read = found.pop(((0, 1, 2), (0, 1, 2), (1, 1, 1)))
    assert len(found) == 287
    assert read < 220 and min(found.values()) > 1.3 * read, (read, min(found.values()))
