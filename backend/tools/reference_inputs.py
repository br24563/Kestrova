"""
Write the lens files the reference programs read (ROADMAP.md, Phase A, A8).

Every corpus lens (each zoom position on its own) and every reference
sample is written, at the d line only, as a Code V file for ray-optics and
a Zemax file for Optiland, into tests/references/programs/inputs. Run from
backend/ with Kestrova's own environment:

    python -m tools.reference_inputs

then run tools/reference_programs.py in the reference programs' environment
(see that file). tests/test_reference_programs.py compares Kestrova with
what the programs computed.

The three programs must model exactly the same lens. Each models
dispersion from nd and V its own way, so only the d line is compared, and
every glass becomes a model glass holding Kestrova's index at the d line.
index.json lists those indices per surface, and tools/reference_programs.py
sets each program's media from it: a Code V fictitious glass code can hold
only indices below 2, and ray-optics reads a short one as a catalog code.
The Code V files still carry a fictitious code for every glass (12 digits,
so no catalog code matches; 999999999999.5 for an index of 2 or more), so
that they read; the Zemax files carry the index itself.

For the comparison of colour, wavefront and MTF (tools/reference_wavefront.py)
each lens is also written as it was designed, solved at its own reference
wavelength, as a Zemax file in inputs/design. inputs/design.json holds what
those files cannot: the lens's wavelengths with Kestrova's index of every
medium at each, and every coefficient of its odd aspheres, whose terms
beyond r^8 a Zemax file has no room for.
"""

from __future__ import annotations

import re
from pathlib import Path

from optics import lens_data as ld
from optics import raytrace as rt
from optics.io.lensfile import write_codev, write_zemax
from optics.lens_data import LensData
from optics.materials import model_glass_name, refractive_index
from tools.compact_json import dumps

D_LINE = 587.5618e-9
OUT = (
    Path(__file__).resolve().parents[1] / "tests" / "references" / "programs" / "inputs"
)

#: Normalised stop coordinates (px, py) of the compared rays: each crosses
#: the real stop at (px, py) times its paraxial semi-diameter.
PUPIL_POINTS = [
    (0.0, 0.0),
    (0.0, 0.7),
    (0.0, -0.7),
    (0.7, 0.0),
    (0.0, 0.98),
    (0.0, -0.98),
]


def reference_lens(lens: LensData) -> LensData:
    """The lens at the d line alone, with every glass a model glass of its
    d-line index (the mirror and air unchanged), and its aperture as an
    entrance pupil diameter."""
    out = ld.resolve(ld.with_pupil_diameter(lens)).model_copy(deep=True)
    if out.entrance_pupil_diameter is None:
        # the aperture is the stop's size: written as the entrance pupil it
        # gives, so that every program has the aperture in the same form
        fo = rt.first_order(ld.to_system(out))
        out.entrance_pupil_diameter = 2.0 * fo.entrance_pupil_semi_diameter
    for s in out.surfaces:
        if s.material and s.material != "MIRROR":
            s.material = model_glass_name(refractive_index(s.material, D_LINE), 50.0)
    out.wavelengths = [D_LINE]
    out.wavelength_weights = None
    out.analysis_settings = out.analysis_settings.model_copy(
        update={"wavelength": D_LINE}
    )
    return out


#: Half fields (degrees) for the lenses whose own field the other programs
#: cannot take: both state an angle by its tangent, which ends at 90 degrees.
#: US 7,046,458 covers 92.5; tools/reference_wide.py compares its rays there.
WITHIN_90 = {"us7046458-ex1": 89.0}


def compared_lenses() -> list[tuple[str, LensData]]:
    """(id, lens) for every corpus lens position and sample, with a field that
    the other programs can take."""
    from tests.corpus import all_lenses, build_lens, corpus_entries

    entries = {e["id"]: e for e in corpus_entries()}
    lenses = dict(all_lenses())
    for lens_id, half in WITHIN_90.items():
        lenses[lens_id] = build_lens({**entries[lens_id], "field_deg": half})
    return list(lenses.items())


def reference_lenses() -> list[tuple[str, LensData]]:
    """(id, reference lens) for every corpus lens position and sample."""
    return [(lens_id, reference_lens(lens)) for lens_id, lens in compared_lenses()]


_MODEL = re.compile(r"(?<=\s)(\d)\.(\d+):(\d+(?:\.\d+)?)(?=\s|$)")


def codev_text(lens: LensData) -> str:
    text, _ = write_codev(lens)

    def code(m: re.Match) -> str:
        if m.group(1) != "1":
            return "999999999999.5"
        return f"{m.group(2)[:12].ljust(12, '0')}.5"

    return _MODEL.sub(code, text)


def d_line_indices(lens: LensData) -> list:
    """The d-line index of the medium after each surface (None for air;
    "MIRROR" where the surface reflects)."""
    out = []
    for s in lens.surfaces:
        if s.material == "MIRROR":
            out.append("MIRROR")
        elif s.material:
            out.append(refractive_index(s.material, D_LINE))
        else:
            out.append(None)
    return out


def odd_asphere_terms(lens: LensData) -> dict:
    """{surface number: [coefficient of r^1, r^2, ...]} in mm units, for the
    odd aspheres (surface 1 is the first after the object)."""
    out = {}
    for i, s in enumerate(lens.surfaces, start=1):
        if not any(s.odd_coefficients or []):
            continue
        terms = dict(zip(range(4, 22, 2), s.aspheric_coefficients or []))
        terms.update(zip(range(3, 21, 2), s.odd_coefficients))
        last = max(k for k, a in terms.items() if a)
        out[str(i)] = [
            terms.get(k, 0.0) * 1e-3 ** (k - 1) for k in range(1, last + 1)
        ]
    return out


def design_lens(lens: LensData) -> LensData:
    """The lens with its own glasses and wavelengths, solved, and its
    aperture as an entrance pupil diameter at its reference wavelength."""
    out = ld.resolve(ld.with_pupil_diameter(lens)).model_copy(deep=True)
    if out.entrance_pupil_diameter is None:
        fo = rt.first_order(ld.to_system(out))
        out.entrance_pupil_diameter = 2.0 * fo.entrance_pupil_semi_diameter
    return out


def design_text(lens: LensData) -> str:
    """The Zemax file of a :func:`design_lens`: its solved geometry with a
    placeholder for every glass, whose indices design.json gives."""
    out = lens.model_copy(deep=True)
    for s in out.surfaces:
        s.solves, s.pickups = {}, {}  # solved already
        if s.material and s.material != "MIRROR":
            s.material = model_glass_name(1.5, 50.0)
    return write_zemax(out)[0]


def design_data(lens: LensData) -> dict:
    """What design.json holds for one lens (a :func:`design_lens`)."""
    return {
        "primary_um": lens.analysis_settings.wavelength * 1e6,
        "wavelengths_um": [w * 1e6 for w in lens.wavelengths],
        # per wavelength, the medium after each surface (None: air)
        "indices": [
            [
                (
                    None
                    if not s.material
                    else (
                        "MIRROR"
                        if s.material == "MIRROR"
                        else refractive_index(s.material, w)
                    )
                )
                for s in lens.surfaces
            ]
            for w in [lens.analysis_settings.wavelength, *lens.wavelengths]
        ],
        "odd_terms": odd_asphere_terms(lens),
    }


#: Lenses whose curved surfaces are tilted or decentered. Optiland has no
#: paraxial data for them (UnsupportedParaxialGeometryError), which its pupils,
#: reference spheres and distortion need, so they are left out of the
#: comparisons made from the design lenses. tools/reference_tilts.py compares
#: their rays and optical paths instead.
OFF_AXIS = ("us4265510-sys10",)


def design_lenses() -> list[tuple[str, LensData]]:
    """(id, design lens) for every corpus lens position and sample but the
    OFF_AXIS ones."""
    return [
        (lens_id, design_lens(lens))
        for lens_id, lens in compared_lenses()
        if lens_id not in OFF_AXIS
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "design").mkdir(exist_ok=True)
    design = {}
    for lens_id, lens in design_lenses():
        design[lens_id] = design_data(lens)
        (OUT / "design" / f"{lens_id}.zmx").write_text(
            design_text(lens), encoding="utf-8", newline="\n"
        )
    (OUT / "design.json").write_text(
        dumps(design, 1) + "\n", encoding="utf-8", newline="\n"
    )
    index = {}
    for lens_id, lens in reference_lenses():
        (OUT / f"{lens_id}.seq").write_text(codev_text(lens), encoding="utf-8")
        (OUT / f"{lens_id}.zmx").write_text(write_zemax(lens)[0], encoding="utf-8")
        index[lens_id] = {
            "fields": len(lens.fields or []),
            "indices": d_line_indices(lens),
        }
    (OUT / "index.json").write_text(
        dumps({"pupil_points": PUPIL_POINTS, "lenses": index}, 1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {len(index)} lenses to {OUT}")


if __name__ == "__main__":
    main()
