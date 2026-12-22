"""
Kestrova against ray-optics and Optiland (ROADMAP.md, Phase A, A8).

tools/reference_inputs.py writes every corpus lens and reference sample at
the d line as a Code V and a Zemax file (tests/references/programs/inputs);
tools/reference_programs.py runs ray-optics (BSD-3-Clause) on the first and
Optiland (MIT) on the second, in their own environment, and commits what
they compute (tests/references/programs/<id>.json). These are independent
programs: their numbers were not computed by Kestrova.

Kestrova must agree with each, on the same lens, to the thresholds of
ROADMAP.md, Phase A:

- first order (effective focal length, distance from the last surface to
  the paraxial image, paraxial image height of the full field): 1e-8
  relative;
- real rays: where the ray crossing the real stop at (px, py) times its
  paraxial semi-diameter meets the image surface, 1e-6 mm.

A program that could not read or trace a lens, or a ray, is skipped here
and listed in VALIDATION.md. Comparisons that fail for a known reason are
listed in KNOWN, with the reason, and marked as expected failures.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.fields import _image_local, resolve_fields
from tools.reference_inputs import (
    OUT as INPUTS,
    codev_text,
    reference_lenses,
)
from optics.io.lensfile import write_zemax

HERE = Path(__file__).resolve().parent / "references" / "programs"
LENSES = dict(reference_lenses())
RESULTS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in HERE.glob("*.json")}
PROGRAMS = ("rayoptics", "optiland")
FIRST_ORDER_REL = 1e-8
RAY_MM = 1e-6


def kestrova(lens_id: str, pupil_points) -> dict:
    lens = LENSES[lens_id]
    system = ld.to_system(lens)
    fo = rt.first_order(system)
    last_z = lens.first_surface_position + sum(s.thickness for s in lens.surfaces[:-1])
    tracing, fields = resolve_fields(system)
    seq = rt.build_sequence(tracing)
    fot = rt.first_order(tracing, seq=seq)
    px = np.array([p[0] for p in pupil_points])
    py = np.array([p[1] for p in pupil_points])
    rays = []
    for f in fields:
        b, _, _ = rt.trace_field_rays(tracing, f.hx, f.hy, px, py, seq=seq, fo=fot, clip=False)
        local = _image_local(seq, b) * 1e3
        rays.append([list(local[i, :2]) if b.valid[i] else None for i in range(len(px))])
    return {
        "first_order": {
            "efl": fo.efl * 1e3,
            "image_distance": (fo.image_z - last_z) * 1e3,
            "paraxial_image_height": abs(fo.image_height) * 1e3,
        },
        "rays": rays,
    }


#: Lines holding clear apertures: set from real rays (the corpus's automatic
#: apertures with a margin), so they vary more between platforms. They do
#: not enter any compared result: rays are compared unclipped, and the
#: margin keeps them clear of the apertures the Zemax file sets.
APERTURE_KEYS = ("CIR", "DIAM", "CLAP")


def same_numbers(a: str, b: str) -> bool:
    """The same lens file up to the last digits of its numbers, which differ
    between platforms (round-off in solves and unit conversions; a 12-digit
    Code V glass code moves by a unit when an index solved to its printed
    value differs by 1e-12): 1e-10 relative, which moves no compared result
    by more than about 1e-9 mm, and 1e-6 on clear-aperture lines."""
    la, lb = a.splitlines(), b.splitlines()
    if len(la) != len(lb):
        return False
    for line_a, line_b in zip(la, lb):
        ta, tb = line_a.split(), line_b.split()
        if len(ta) != len(tb):
            return False
        rel = 1e-6 if ta and ta[0] in APERTURE_KEYS else 1e-10
        for x, y in zip(ta, tb):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                return False
            if abs(fx - fy) > rel * max(abs(fx), abs(fy)) + 1e-15:
                return False
    return True


def first_difference(a: str, b: str) -> str:
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines()), start=1):
        if not same_numbers(x, y):
            return f"line {i}: committed {x.strip()!r}, now {y.strip()!r}"
    return "a different number of lines"


def test_every_lens_has_reference_results():
    assert set(LENSES) == set(RESULTS), (
        "Run python -m tools.reference_inputs and tools/reference_programs.py "
        "(see tools/reference_programs.py)"
    )


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_results_were_computed_from_the_current_lens(lens_id):
    """The input files are what Kestrova writes for the lens now, and the
    reference results were computed from exactly those files."""
    lens = LENSES[lens_id]
    seq = (INPUTS / f"{lens_id}.seq").read_text(encoding="utf-8")
    zmx = (INPUTS / f"{lens_id}.zmx").read_text(encoding="utf-8")
    for committed, now in ((seq, codev_text(lens)), (zmx, write_zemax(lens)[0])):
        assert same_numbers(committed, now), (
            f"{lens_id}: the lens or the writers changed "
            f"({first_difference(committed, now)}); rerun "
            "python -m tools.reference_inputs and tools/reference_programs.py"
        )
    recorded = RESULTS[lens_id]["inputs_sha256"]
    for ext in ("seq", "zmx"):
        # line endings normalised, as tools/reference_programs.py hashes
        text = (INPUTS / f"{lens_id}.{ext}").read_bytes().decode("utf-8").replace("\r\n", "\n")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert digest == recorded[ext], f"{lens_id}: rerun tools/reference_programs.py"


BACKWARDS = (
    "Kestrova does not trace a ray that would have to travel backwards to "
    "reach the next surface (along the ray, that surface lies behind the "
    "last one: the two cross there), while ray-optics and Optiland trace "
    "it. On these lenses every ray all three trace agrees to within "
    "1e-6 mm. Open: "
    "ROADMAP.md, Finishing Phase A."
)
ODD_ASPHERE = (
    "Zemax odd asphere: Kestrova writes PARM n as the coefficient of r^n "
    "(not checked against an OpticStudio file, ROADMAP.md A6) and Optiland "
    "reads it otherwise; ray-optics cannot read Code V's odd polynomial, so "
    "no second program decides."
)
OPTILAND_ONLY = (
    "Optiland alone differs, by up to 1.6e-6 mm on a few rays, while "
    "ray-optics and Kestrova agree to 3e-10 mm or better on the same rays."
)

#: Comparisons that fail for a known reason. Strict: when one starts to
#: pass, the test fails until its entry is removed.
KNOWN = {
    **{
        (lens_id, program): BACKWARDS
        for lens_id in (
            "us4213674-ex1",
            "us4217034-ex1",
            "us4787724-ex1",
            "us6212016-ex1a",
            "us6212016-ex1b",
            "us6519097-ex1",
            "us7239455-ex1",
            "us8154801-ex1-wide",
        )
        for program in PROGRAMS
    },
    ("us6181484-ex1-wide", "optiland"): BACKWARDS,
    ("phone-camera-us7535658", "optiland"): ODD_ASPHERE,
    ("us7280289-ex1", "optiland"): ODD_ASPHERE,
    ("us5808804-ex1", "optiland"): OPTILAND_ONLY,
    # rays Optiland traces since 0.7.0 (US 10,330,892, 19 aspheric surfaces)
    ("us10330892-ex1", "optiland"): OPTILAND_ONLY,
}

CASES = [
    pytest.param(
        lens_id,
        program,
        marks=(
            [pytest.mark.xfail(strict=True, reason=KNOWN[(lens_id, program)])]
            if (lens_id, program) in KNOWN
            else []
        ),
    )
    for lens_id in sorted(LENSES)
    for program in PROGRAMS
]


@pytest.mark.parametrize("lens_id, program", CASES)
def test_kestrova_agrees(lens_id, program):
    ref = RESULTS[lens_id]["programs"][program]
    if "error" in ref:
        pytest.skip(f"{program} cannot read or trace this lens: {ref['error']}")
    mine = kestrova(lens_id, RESULTS[lens_id]["pupil_points"])

    for key, theirs in ref["first_order"].items():
        if theirs is None:
            continue
        assert mine["first_order"][key] == pytest.approx(theirs, rel=FIRST_ORDER_REL), key

    compared = 0
    for f, (row_mine, row_theirs) in enumerate(zip(mine["rays"], ref["rays"])):
        for i, (a, b) in enumerate(zip(row_mine, row_theirs)):
            if b is None:
                continue  # the program could not trace this ray
            assert a is not None, f"field {f}, ray {i}: {program} traces it, Kestrova does not"
            assert abs(a[0] - b[0]) <= RAY_MM and abs(a[1] - b[1]) <= RAY_MM, (
                f"field {f}, ray {i}: Kestrova {a}, {program} {b} (mm)"
            )
            compared += 1
    assert compared > 0
