"""
Merit targets against Optiland (ROADMAP.md, B2).

tools/reference_targets.py computes with Optiland (MIT), from the same lens
files and indices as tests/test_reference_wavefront.py, what the targets of
optics/targets.py measure: rays at every surface, Noll's Zernike
coefficients of the wavefront and the complex OTF of every wavelength.
Here the targets themselves are evaluated, one Operand at a time, as the
optimizer does.

Every value Optiland gives must be matched, and Kestrova must refuse none.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from optics import lens_data as ld
from optics.lens_data import Operand
from optics.targets import LensState
from tests.test_reference_wavefront import LENSES, MTF_ABS, OPD_WAVES
from tests.test_reference_wavefront import RESULTS as WAVEFRONT
from tools.compact_json import input_digest
from tools.reference_inputs import OUT as INPUTS

HERE = Path(__file__).resolve().parent / "references" / "targets"
RESULTS = {
    p.stem: json.loads(p.read_text(encoding="utf-8")) for p in HERE.glob("*.json")
}
RAY_MM = 1e-6
RAY_ANGLE = 1e-8  # direction cosines, and angles in rad
#: Positions of a target are in metres, the reference in mm.
TO_MM = np.array([1e3] * 3 + [1.0] * 5)
RAY_KINDS = (
    "ray_x", "ray_y", "ray_z", "ray_dir_x", "ray_dir_y", "ray_dir_z",
    "ray_incidence", "ray_refraction",
)  # fmt: skip


def value(state, kind, case, **settings) -> float:
    return state.value(
        Operand(kind=kind, field=case[0], wavelength=case[1], **settings)
    )


@lru_cache(maxsize=None)
def compare(lens_id: str) -> dict:
    """The largest differences from Optiland: "position" (mm), "direction"
    (cosines), "angle" (rad), "zernike" (waves), "mono" and "poly" (MTF),
    how many "rays" x surfaces, "terms" and "mtfs" were compared, and what
    is "missing" in Optiland's results."""
    lens = LENSES[lens_id]
    state = LensState(lens)
    data = RESULTS[lens_id]
    out = dict.fromkeys(
        ("position", "direction", "angle", "zernike", "mono", "poly"), 0.0
    )
    out |= {"rays": 0, "terms": 0, "mtfs": 0, "missing": []}

    def worse(name, difference):
        out[name] = max(out[name], float(difference))

    for case, rays in zip(data["ray_cases"], data["rays"], strict=True):
        if isinstance(rays, dict):
            out["missing"].append(f"field {case[0]}: rays, {rays['error']}")
            continue
        for (px, py), ray in zip(data["ray_points"], rays, strict=True):
            if ray is None:
                out["missing"].append(f"field {case[0]}: ray ({px:g}, {py:g})")
                continue
            assert len(ray) == len(lens.surfaces) + 1
            for i, theirs in enumerate(ray):
                surface = i if i < len(lens.surfaces) else None
                mine = [
                    value(state, k, case, surface=surface, pupil_x=px, pupil_y=py)
                    for k in RAY_KINDS
                ]
                d = np.abs(np.array(mine) * TO_MM - np.array(theirs))
                worse("position", d[:3].max())
                worse("direction", d[3:6].max())
                worse("angle", d[6:].max())
                out["rays"] += 1
    for case, terms in zip(data["zernike_cases"], data["zernike"], strict=True):
        if isinstance(terms, dict):
            out["missing"].append(f"field {case[0]}: Zernike terms, {terms['error']}")
            continue
        for j, theirs in enumerate(terms, start=1):
            worse("zernike", abs(value(state, "zernike", case, term=j) - theirs))
            out["terms"] += 1

    weights = np.array(lens.wavelength_weights or [1.0] * len(lens.wavelengths))
    weights = weights / weights.sum()
    for k, table in zip(data["otf_fields"], data["otf"], strict=True):
        if "error" in table:
            out["missing"].append(f"field {k}: MTF, {table['error']}")
            continue
        for i, nu in enumerate(data["frequencies"]):
            both = []
            for name in ("tangential", "sagittal"):
                if table[name][i] is None:
                    out["missing"].append(f"field {k}: {name} MTF, not converged")
                    continue
                otf = np.array([complex(*v) for v in table[name][i]])
                for case, theirs in (
                    ((k, None), abs(weights @ otf)),
                    *(((k, j), abs(v)) for j, v in enumerate(otf)),
                ):
                    mine = value(state, f"mtf_{name}", case, frequency=nu)
                    worse("mono" if case[1] is not None else "poly", abs(mine - theirs))
                    out["mtfs"] += 1
                both.append(abs(weights @ otf))
            if len(both) < 2:
                continue
            mine = value(state, "mtf_average", (k, None), frequency=nu)
            worse("poly", abs(mine - sum(both) / 2))
    return out


def test_every_lens_has_reference_results():
    assert set(LENSES) == set(RESULTS), "Run tools/reference_targets.py"


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_results_were_computed_from_the_current_files(lens_id):
    """tests/test_reference_wavefront.py checks the files against the lens."""
    design = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    zmx = (INPUTS / "design" / f"{lens_id}.zmx").read_text(encoding="utf-8")
    assert RESULTS[lens_id]["input_sha256"] == input_digest(zmx, design[lens_id])


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_targets_agree(lens_id):
    worst = compare(lens_id)
    print(lens_id, worst)
    assert worst["position"] <= RAY_MM
    assert worst["direction"] <= RAY_ANGLE
    assert worst["angle"] <= RAY_ANGLE
    assert worst["zernike"] <= OPD_WAVES
    assert worst["mono"] <= MTF_ABS
    assert worst["poly"] <= MTF_ABS
