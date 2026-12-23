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
    out = ld.resolve(lens).model_copy(deep=True)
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


def reference_lenses() -> list[tuple[str, LensData]]:
    """(id, reference lens) for every corpus lens position and sample."""
    from tests.corpus import all_lenses

    return [(lens_id, reference_lens(lens)) for lens_id, lens in all_lenses()]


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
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
