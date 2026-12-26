"""
The MTF of lenses with manufacturing errors against Optiland (ROADMAP.md, B3).

tools/reference_tolerances.py changes, shifts and turns Optiland's own
surfaces and integrates the MTF over rays Optiland (MIT) traces. Here the
same errors are tolerances, and the MTF is what tolerancing reports at their
limits; with all errors at once and the focus free it is one build of the
exact Monte Carlo.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from optics import tolerancing as tl
from optics.tolerance_metric import ToleranceMetric
from tests.corpus import all_lenses
from tools.compact_json import input_digest
from tools.reference_inputs import OUT as INPUTS

HERE = Path(__file__).resolve().parent / "references" / "tolerances"
RESULTS = {
    p.stem: json.loads(p.read_text(encoding="utf-8")) for p in HERE.glob("*.json")
}
LENSES = {k: v for k, v in all_lenses() if k in RESULTS}
KINDS = ("mtf_tangential", "mtf_sagittal")

#: Of an MTF, and of its change by an error.
MTF_ABS = 1e-4
#: Of where the image is refocused (mm).
FOCUS_MM = 1e-5


def tolerance(error) -> tl.Tolerance:
    kind, first, last, value = error
    span = {"last_surface": last} if kind in tl.ELEMENT_KINDS else {}
    return tl.Tolerance(kind=kind, surface=first, limit=abs(value), **span)


@lru_cache(maxsize=None)
def compare(lens_id: str) -> dict:
    """The largest differences from Optiland: "mtf", the "change" of the MTF
    by one error, "all" errors with the focus free, and "focus" (mm); and the
    largest "effect" of one error, for scale."""
    data, lens = RESULTS[lens_id], LENSES[lens_id]
    nominal, *single, together = data["cases"]
    errors = [case["errors"][0] for case in single]
    tolerances = [tolerance(e) for e in errors]
    out = dict.fromkeys(("mtf", "change", "all", "focus", "effect"), 0.0)

    def worse(name, difference):
        out[name] = max(out[name], abs(float(difference)))

    for i, (field, *_) in enumerate(nominal["mtf"]):
        for j, kind in enumerate(KINDS, start=1):
            metric = ToleranceMetric(
                kind=kind, field=field, frequency=data["frequency"]
            )
            a = tl.analyze(lens, tolerances, [], trials=100, metric=metric, check=0)
            zero = nominal["mtf"][i][j]
            worse("mtf", a.nominal - zero)
            for error, row, case in zip(errors, a.sensitivities, single, strict=True):
                side = "plus" if error[3] > 0 else "minus"
                theirs = case["mtf"][i][j]
                worse("mtf", row[side] - theirs)
                worse("change", row[f"change_{side}"] - (theirs - zero))
                worse("effect", theirs - zero)
            values = {t.label: e[3] for t, e in zip(tolerances, errors)}
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    tl, "_draw", lambda t, rng, n: np.full(n, values[t.label])
                )
                build = tl.monte_carlo(lens, tolerances, trials=1, metric=metric)
            worse("all", build["values"][0] - together["mtf"][i][j])
            worse("focus", build["compensation"][0][0] * 1e3 - together["image_mm"])
    return out


def test_the_lenses_have_results():
    assert set(RESULTS) == {"geiser-triplet", "petzval-kidger"} == set(LENSES)


@pytest.mark.parametrize("lens_id", sorted(RESULTS))
def test_results_were_computed_from_the_current_files(lens_id):
    design = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    zmx = (INPUTS / "design" / f"{lens_id}.zmx").read_text(encoding="utf-8")
    assert RESULTS[lens_id]["input_sha256"] == input_digest(zmx, design[lens_id])


@pytest.mark.parametrize("lens_id", sorted(RESULTS))
def test_perturbed_lenses_agree(lens_id):
    worst = compare(lens_id)
    print(lens_id, worst)
    assert worst["effect"] > 0.05  # the errors matter
    assert worst["mtf"] <= MTF_ABS and worst["change"] <= MTF_ABS
    assert worst["all"] <= MTF_ABS and worst["focus"] <= FOCUS_MM
