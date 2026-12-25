"""
Colour, wavefront and MTF against Optiland (ROADMAP.md, Phase A,
Finishing Phase A, steps 6 and 8).

tools/reference_inputs.py writes every corpus lens and reference sample as
it was designed (tests/references/programs/inputs/design) with Kestrova's
index of every medium at every wavelength the design uses;
tools/reference_wavefront.py traces it with Optiland (MIT), which aims its
own rays, and commits what it computes (tests/references/wavefront). How
the two programs' definitions are matched is written there.

At every wavelength and field Kestrova must agree with it to the
thresholds of ROADMAP.md, Phase A: where rays meet the image surface to
1e-6 mm, their optical path difference to 1e-4 waves, and the diffraction
MTF, by FFT at the same sampling, to 0.005.

Indices are Kestrova's in both programs, so this checks how a lens is
traced in each colour and not the glass catalog.

Rays that travel backwards between two surfaces of the lens, which cross
there, are compared like the others: both programs follow a ray back to the
surface and count its path negatively. Kestrova must trace every ray
Optiland does.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from optics import lens_data as ld
from optics import pupil as pp
from optics import raytrace as rt
from optics.fields import _image_local, resolve_fields
from tests.test_reference_programs import RAY_MM, first_difference, same_numbers
from tools.compact_json import input_digest
from tools.reference_inputs import OUT as INPUTS
from tools.reference_inputs import design_data, design_lenses, design_text

HERE = Path(__file__).resolve().parent / "references" / "wavefront"
LENSES = dict(design_lenses())
RESULTS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in HERE.glob("*.json")}
OPD_WAVES = 1e-4
MTF_ABS = 0.005


def full_pupil_mtf(system, field, n, wavelength, seq, fo, frequencies_mm) -> list:
    """(tangential, sagittal) FFT MTF of the pupil no surface but the stop
    clips, each at its own frequencies."""
    px, py = np.meshgrid(np.linspace(-1.0, 1.0, n), np.linspace(-1.0, 1.0, n))
    inside = px**2 + py**2 <= 1.0 + 1e-12
    w, ok, _ = rt.opd(
        system, field.hx, field.hy, px[inside], py[inside], seq=seq, fo=fo, clip=False
    )
    W = np.full(px.shape, np.nan)
    W[inside] = np.where(ok, w, np.nan)
    na = pp.image_space_na(system, seq=seq, fo=fo)
    pupil_map = pp.pupil_matrix(system, field.hx, field.hy, seq, fo, na)
    grid = pp.WavefrontGrid(
        px, py, W, np.isfinite(W), wavelength, na, field.hy, fo, pupil_map
    )
    return [
        np.abs(pp.otf(grid, np.array(nu) * 1e3)[i]) for i, nu in enumerate(frequencies_mm)
    ]


@lru_cache(maxsize=None)
def compare(lens_id: str) -> list[dict]:
    """The largest differences from Optiland, one row per wavelength and
    field: "ray" (mm), "opd" (waves) and "mtf", None where not compared, and
    how many "rays" and how many of them travel "backwards"; "missing" lists
    what kept something from being compared; "rejected" counts the rays
    Optiland traces and Kestrova does not."""
    data = RESULTS[lens_id]
    system, fields = resolve_fields(ld.to_system(LENSES[lens_id]))
    px, py = np.array(data["pupil_points"]).T
    rows = []
    for result in data["results"]:
        w = result["wavelength_um"] * 1e-6
        seq = rt.build_sequence(system, w)
        fo = rt.first_order(system, seq=seq)
        assert len(fields) == len(result["fields"])
        for k, (f, ref) in enumerate(zip(fields, result["fields"])):
            row = {
                "wavelength_um": result["wavelength_um"], "field": k,
                "ray": None, "opd": None, "mtf": None, "rays": 0, "missing": [],
                "rejected": 0, "backwards": 0,
            }
            rows.append(row)
            if "error" in ref:
                row["missing"].append(f"field: {ref['error']}")
                continue
            W, ok, bundle = rt.opd(system, f.hx, f.hy, px, py, seq=seq, fo=fo, clip=False)
            xy = _image_local(seq, bundle)[1:, :2] * 1e3
            traced = np.array([r is not None for r in ref["rays"]])
            row["rejected"] = int((traced & ~ok).sum())
            both = np.flatnonzero(traced & ok)
            row["backwards"] = int(np.array(ref["backwards"])[both].sum())
            row["rays"] = both.size
            row["ray"] = max(math.dist(xy[i], ref["rays"][i]) for i in both)
            row["opd"] = max(abs(W[i] / w - ref["opd"][i]) for i in both)
            if "error" in ref["mtf"]:
                row["missing"].append(f"MTF: {ref['mtf']['error']}")
            else:
                theirs = [np.array(ref["mtf"][d]) for d in ("tangential", "sagittal")]
                mine = full_pupil_mtf(
                    system, f, data["mtf_grid"], w, seq, fo, [t[:, 0] for t in theirs]
                )
                row["mtf"] = max(
                    float(np.abs(a - t[:, 1]).max()) for a, t in zip(mine, theirs)
                )
    return rows


def test_every_lens_has_reference_results():
    assert set(LENSES) == set(RESULTS), (
        "Run python -m tools.reference_inputs and tools/reference_wavefront.py"
    )
    assert not [i for i, r in RESULTS.items() if "error" in r]


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_results_were_computed_from_the_current_lens(lens_id):
    rerun = (
        "rerun python -m tools.reference_inputs and tools/reference_wavefront.py"
    )
    zmx = (INPUTS / "design" / f"{lens_id}.zmx").read_text(encoding="utf-8")
    design = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))[lens_id]
    now = design_text(LENSES[lens_id])
    assert same_numbers(zmx, now), f"{first_difference(zmx, now)}; {rerun}"

    data = design_data(LENSES[lens_id])
    assert data["wavelengths_um"] == pytest.approx(design["wavelengths_um"], rel=1e-12)
    assert data["primary_um"] == pytest.approx(design["primary_um"], rel=1e-12)
    for mine, committed in zip(data["indices"], design["indices"], strict=True):
        for a, b in zip(mine, committed, strict=True):
            assert a == (pytest.approx(b, rel=1e-10) if isinstance(b, float) else b), rerun
    assert input_digest(zmx, design) == RESULTS[lens_id]["input_sha256"], rerun


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_kestrova_agrees_with_optiland(lens_id):
    rows = compare(lens_id)
    assert any(r["ray"] is not None for r in rows)
    for r in rows:
        where = f"{r['wavelength_um']} um, field {r['field']}"
        assert r["rejected"] == 0, f"{where}: a ray Kestrova does not trace"
        assert r["ray"] is None or r["ray"] <= RAY_MM, where
        assert r["opd"] is None or r["opd"] <= OPD_WAVES, where
        assert r["mtf"] is None or r["mtf"] <= MTF_ABS, where


def test_enough_is_compared():
    """Fields drop out where Optiland cannot aim or trace a ray; most must
    stay, every lens has at least its axis, and rays that travel backwards
    are among those compared."""
    rows = [r for i in LENSES for r in compare(i)]
    assert sum(r["ray"] is not None for r in rows) >= 0.95 * len(rows)
    assert sum(r["mtf"] is not None for r in rows) >= 0.7 * len(rows)
    assert sum(r["backwards"] for r in rows) > 50
    for lens_id in LENSES:
        assert any(r["mtf"] is not None for r in compare(lens_id)), lens_id


def test_reference_sphere_through_an_exit_pupil_beyond_the_image():
    """Closed form for the case in which Optiland's sphere had to be changed.
    A perfect lens with its stop more than a focal length in front has its
    exit pupil beyond the image. All rays have the same path to the focus F;
    from there to the sphere of radius D centred a defocus dz beyond F the
    path is dz cos(u) + sqrt(D^2 - dz^2 sin^2(u))."""
    f, stop, a, dz = 0.1, 0.4, 0.01, 1e-3
    lens = ld.LensData(
        surfaces=[
            ld.LensSurface(is_stop=True, semi_diameter=a, thickness=stop),
            ld.LensSurface(surface_type="paraxial", focal_length=f, thickness=f + dz),
        ],
        entrance_pupil_diameter=2 * a,
    )
    system = ld.to_system(lens)
    fo = rt.first_order(system)
    seq = rt.build_sequence(system)
    D = fo.exit_pupil_z - seq.image_z
    assert D == pytest.approx(1 / (1 / f - 1 / stop) - f - dz, rel=1e-9)
    assert D > 0
    py = np.array([0.3, 0.7, 1.0])
    W, ok, _ = rt.opd(system, 0.0, 0.0, 0 * py, py)
    u = np.arctan(py * a / f)
    path = dz * np.cos(u) + np.sqrt(D**2 - (dz * np.sin(u)) ** 2)
    assert ok.all()
    np.testing.assert_allclose(W, (dz + D) - path, atol=1e-14)
    # the near side of the same sphere is a different wavefront
    near = dz * np.cos(u) - np.sqrt(D**2 - (dz * np.sin(u)) ** 2)
    assert np.abs(W - ((dz - D) - near)).max() > 1e-10


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_lateral_colour_agrees_with_optiland(lens_id):
    """The chief-ray offsets between wavelengths that enter the polychromatic
    MTF, from the chief rays Optiland aimed and traced."""
    from optics.mtf_analysis import _lateral_colour

    system, fields = resolve_fields(ld.to_system(LENSES[lens_id]))
    results = RESULTS[lens_id]["results"]
    traced = {r["wavelength_um"]: r["fields"] for r in results}
    compared = 0
    for k, f in enumerate(fields):
        theirs = [traced[r["wavelength_um"]][k].get("chief") for r in results]
        if any(c is None for c in theirs):
            continue
        waves = [r["wavelength_um"] * 1e-6 for r in results]
        one = system.model_copy(
            update={"wavelengths": waves, "wavelength_weights": None}
        )
        mine = np.array(_lateral_colour(one, f.hx, f.hy)) * 1e3
        np.testing.assert_allclose(
            mine - mine[0], np.subtract(theirs, theirs[0]), atol=RAY_MM
        )
        compared += 1
    assert compared
